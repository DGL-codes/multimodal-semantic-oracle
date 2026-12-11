"""Client, listener and local result server for the multimodal oracle."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from threading import Thread
import time
from urllib.parse import urlsplit

from .chain import ChainError, Cmc, MODALITIES
from .collection import collect_reports
from .distributed import DistributedReplay, OracleNode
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
                if selections is None:
                    return False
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
    listener = commands.add_parser("listen", help="run the three-process ChainMaker workflow")
    listener.add_argument("--once", action="store_true", help="poll and process at most one request")
    listener.add_argument("--distributed", action="store_true", help="run the legacy independent-node collector")
    node = commands.add_parser("node", help="run one oracle agent that independently reads ChainMaker requests")
    node.add_argument("agent_id", help="source identifier in the dataset, e.g. agent-1")
    node.add_argument("--once", action="store_true", help="read the current request once and upload missing bundles")
    commands.add_parser("serve", help="serve published result JSON and media files over HTTP")
    return parser


def poll_interval(config):
    interval = config.get("poll_seconds", 3)
    if not isinstance(interval, (float, int)) or not 0 < interval <= 300:
        raise ValueError("poll_seconds must be between 0 and 300.")
    return interval


def run_listener(listener, config, args):
    if args.once:
        if not listener.step():
            print("No request completed in this poll." if args.distributed else "No pending request.")
    else:
        interval = poll_interval(config)
        while True:
            try:
                if listener.step():
                    continue
            except (ChainError, RuntimeError, ValueError, OSError) as exc:
                print(f"Listener will retry: {exc}", file=sys.stderr, flush=True)
            time.sleep(interval)


def result_server(publication, publisher):
    handler = partial(ResultHandler, directory=str(publisher.directory))
    address = publication.get("host", "127.0.0.1"), publication.get("port", 8091)
    return ThreadingHTTPServer(address, handler)


@contextmanager
def publish_in_background(publication, publisher):
    with result_server(publication, publisher) as server:
        thread = Thread(target=server.serve_forever, name="oracle-result-files", daemon=True)
        thread.start()
        try:
            print(f"Serving published results at {publisher.base_url}", flush=True)
            yield
        finally:
            server.shutdown()
            thread.join()


def run_three_process_listener(chain, replay, publisher, config, args):
    from .journal import ReputationJournal, locked_directory
    from .three_process import ThreeProcessListener

    directory = args.config.resolve().parent / config.get("workflow", {}).get("state_directory", "state")
    identity = {key: config["chain"][key] for key in ("command", "sdk_config", "contract_name")}
    with locked_directory(directory), ExitStack() as stack:
        journal = ReputationJournal(directory, identity)
        listener = stack.enter_context(closing(ThreeProcessListener.from_replay(chain, replay, publisher, journal)))
        if not args.once:
            stack.enter_context(publish_in_background(config["publication"], publisher))
            listener.start_runtime()
        run_listener(listener, config, args)


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if args.action in ("inspect", "listen", "node"):
            replay = Replay(config["datasets"], config.get("replay"))
        if args.action == "inspect":
            sources, _, candidates = replay.inspect_target(args.dataset_id, args.batch_index, args.modality)
            missing = [report for report in candidates if not report.path.is_file()]
            print_json({
                "dataset_id": args.dataset_id, "batch_index": args.batch_index, "modality": args.modality,
                "agents": len(sources), "candidates": len(candidates),
                "objects": len({report.object_id for report in candidates}), "missing_files": len(missing),
                "example_missing": [str(report.path) for report in missing[:5]],
            })
            return int(bool(missing))
        if args.action in ("submit", "status", "listen", "node"):
            chain = Cmc(config["chain"])
        if args.action == "submit":
            request_id = chain.submit(args.dataset_id, args.batch_index, args.modality)
            print_json({"request_id": request_id})
        elif args.action == "status":
            request = chain.get(args.request_id)
            print_json(asdict(request) if request else {"status": "missing"})
        elif args.action == "node":
            node = OracleNode(args.agent_id, os.getenv("ORACLE_NODE_TOKEN"), chain, replay, config.get("collection", {}))
            if args.once:
                node.step()
            else:
                node.run(poll_interval(config))
        else:
            publication = config["publication"]
            folder = args.config.resolve().parent / publication["directory"]
            publisher = Publisher(folder, publication["public_base_url"])
            if args.action == "serve":
                with result_server(publication, publisher) as server:
                    print(f"Serving published results at {publisher.base_url}", flush=True)
                    server.serve_forever()
            elif args.distributed:
                collection_config = config.get("collection", {})
                token_path = args.config.resolve().parent / collection_config.get("tokens_file", "node_tokens.json")
                tokens = json.loads(token_path.read_text(encoding="utf-8-sig"))
                with collect_reports(collection_config, tokens) as (collection, port):
                    print(f"Oracle collector listening on {collection_config.get('host', '127.0.0.1')}:{port}", flush=True)
                    run_listener(Listener(chain, DistributedReplay(replay, collection), publisher), config, args)
            else:
                run_three_process_listener(chain, replay, publisher, config, args)
        return 0
    except KeyboardInterrupt:
        return 0
    except (ChainError, KeyError, OSError, RuntimeError, ValueError) as exc:
        print(f"Oracle: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
