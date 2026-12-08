"""Client, listener and local result server for the multimodal oracle."""

import argparse
from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

from .chain import ChainError, Cmc, MODALITIES
from .publish import PUBLIC_PATH, Publisher
from .replay import InvalidRequest, Replay


DEFAULT_CONFIG = Path(__file__).with_name("config.json")


class ResultHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        if not PUBLIC_PATH.fullmatch(urlsplit(self.path).path):
            self.send_error(404)
            return None
        return super().send_head()


class Listener:
    def __init__(self, chain, replay, publisher):
        self.chain = chain
        self.replay = replay
        self.publisher = publisher
        self.prepared = None

    def step(self):
        request = self.chain.next_request()
        if request is None:
            self.prepared = None
            return False
        if self.prepared is None or self.prepared[0] != request:
            try:
                selections = self.replay.run(request)
                uri, digest = self.publisher.batch(request, selections)
                self.prepared = request, uri, digest, None
            except InvalidRequest as exc:
                print(f"Request {request.request_id}: {exc}", file=sys.stderr, flush=True)
                self.prepared = request, None, None, exc.code
        _, uri, digest, reason = self.prepared
        confirmed = self.chain.get(request.request_id)
        if confirmed is None or confirmed.request_id != request.request_id:
            raise ChainError(f"Request {request.request_id}: could not confirm the current state before submitting.")
        if confirmed.status != "pending":
            return self.finish(confirmed)

        try:
            if reason:
                result = self.chain.fail(request.request_id, reason)
                valid = result and result.status == "failed" and result.failure == reason
            else:
                result = self.chain.complete(request.request_id, uri, digest)
                valid = (
                    result and result.status == "completed"
                    and (result.result_uri, result.result_sha256) == (uri, digest)
                )
            if not valid or result.request_id != request.request_id:
                raise ChainError(f"Request {request.request_id}: the contract did not return the expected final state.")
        except ChainError:
            # A failed write attempt can coincide with a final state already committed on chain.
            try:
                result = self.chain.get(request.request_id)
            except ChainError:
                result = None
            if result is None or result.request_id != request.request_id or result.status == "pending":
                raise
        return self.finish(result)

    def finish(self, result):
        print_json(asdict(result))
        self.prepared = None
        return True

    def run(self, poll_seconds):
        while True:
            try:
                if self.step():
                    continue
            except (ChainError, RuntimeError, ValueError, OSError) as exc:
                print(f"Listener will retry: {exc}", file=sys.stderr, flush=True)
            time.sleep(poll_seconds)


def print_json(value):
    print(json.dumps(value, ensure_ascii=True, indent=2), flush=True)


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, description in (
        ("inspect", "check a local batch and its requested modality"),
        ("submit", "submit an oracle request to ChainMaker"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("dataset_id")
        command.add_argument("batch_index", type=int)
        command.add_argument("modality", choices=MODALITIES)
    status = commands.add_parser("status", help="query one ChainMaker request")
    status.add_argument("request_id", type=int)
    listener = commands.add_parser("listen", help="process pending ChainMaker requests")
    listener.add_argument("--once", action="store_true", help="poll and process at most one request")
    commands.add_parser("serve", help="serve published result JSON and media files over HTTP")
    return parser


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if args.action in ("inspect", "listen"):
            replay = Replay(config["datasets"], config.get("replay"))
        if args.action == "inspect":
            sources, _, candidates = replay.inspect(args.dataset_id, args.batch_index, args.modality)
            missing = [report for report in candidates if not report.path.is_file()]
            print_json({
                "dataset_id": args.dataset_id, "batch_index": args.batch_index, "modality": args.modality,
                "agents": len(sources), "candidates": len(candidates),
                "objects": len({report.object_id for report in candidates}), "missing_files": len(missing),
                "example_missing": [str(report.path) for report in missing[:5]],
            })
            return int(bool(missing))
        if args.action in ("submit", "status", "listen"):
            chain = Cmc(config["chain"])
        if args.action == "submit":
            request_id = chain.submit(args.dataset_id, args.batch_index, args.modality)
            print_json({"request_id": request_id})
        elif args.action == "status":
            request = chain.get(args.request_id)
            print_json(asdict(request) if request else {"status": "missing"})
        else:
            publication = config["publication"]
            folder = args.config.resolve().parent / publication["directory"]
            publisher = Publisher(folder, publication["public_base_url"])
            if args.action == "serve":
                handler = partial(ResultHandler, directory=str(publisher.directory))
                address = publication.get("host", "127.0.0.1"), publication.get("port", 8091)
                with ThreadingHTTPServer(address, handler) as server:
                    print(f"Serving published results at {publisher.base_url}", flush=True)
                    server.serve_forever()
            else:
                listener = Listener(chain, replay, publisher)
                if args.once:
                    if not listener.step():
                        print("No pending request.")
                else:
                    interval = config.get("poll_seconds", 3)
                    if not isinstance(interval, (float, int)) or not 0 < interval <= 300:
                        raise ValueError("poll_seconds must be between 0 and 300.")
                    listener.run(interval)
        return 0
    except KeyboardInterrupt:
        return 0
    except (ChainError, KeyError, OSError, RuntimeError, ValueError) as exc:
        print(f"Oracle: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
