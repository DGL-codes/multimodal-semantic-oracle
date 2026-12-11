"""Authenticated collection of one evidence bundle per oracle source and batch."""

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from urllib.parse import unquote, urlsplit
from zipfile import BadZipFile, ZIP_STORED, ZipFile


DEFAULT_PORT = 8092
DEFAULT_MAX_ARCHIVE_BYTES = 1024 ** 3
MAX_METADATA_BYTES = 2 * 1024 ** 2
ROUTE = re.compile(r"/v1/reports/([1-9][0-9]{0,17})/([^/]+)(?:/(0|[1-9][0-9]{0,17}))?")
BUFFER_BYTES = 1024 ** 2


def report_identity(request, batch_index, agent_id):
    return {
        "request_id": request.request_id, "dataset_id": request.dataset_id,
        "target_batch": request.batch_index, "modality": request.modality,
        "batch_index": batch_index, "agent_id": agent_id,
    }


def media_name(report):
    return f"{report.id}{report.path.suffix.lower()}"


def candidate_inventory(reports):
    return [[report.id, report.object_id, report.path.suffix.lower()] for report in reports]


class CollectionError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass
class Plan:
    request: object
    sources: tuple
    batches: dict
    directory: Path
    expected: dict
    received: dict = field(default_factory=dict)


class Collection:
    def __init__(self, directory, tokens, max_archive_bytes):
        if not isinstance(tokens, dict) or not tokens or any(
            not isinstance(token, str) or not token.isascii() or not re.fullmatch(r"[a-zA-Z0-9_-]+", token)
            for token in tokens.values()
        ) or len(set(tokens.values())) != len(tokens):
            raise ValueError("Collection requires one distinct URL-safe token per agent ID.")
        if not isinstance(max_archive_bytes, int) or max_archive_bytes <= 0:
            raise ValueError("collection.max_archive_bytes must be a positive integer.")
        self.directory = Path(directory)
        self.tokens = tokens
        self.max_archive_bytes = max_archive_bytes
        self.plan = None
        self.lock = Lock()

    def activate(self, request, sources, batches):
        missing_tokens = set(sources).difference(self.tokens)
        if missing_tokens:
            raise ValueError(f"No collection token for agents: {', '.join(sorted(missing_tokens))}")
        expected = {}
        for index, reports in batches.items():
            groups = {source: [] for source in sources}
            for report in reports:
                groups[report.source].append(report)
            expected.update({(index, source): tuple(items) for source, items in groups.items()})

        with self.lock:
            directory = self.directory / str(request.request_id)
            directory.mkdir()
            previous = self.plan
            self.plan = Plan(request, tuple(sources), batches, directory, expected)
        if previous is not None:
            shutil.rmtree(previous.directory)

    def authenticate(self, agent_id, authorization):
        token = self.tokens.get(agent_id)
        if token is None or not compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise CollectionError(401, "Unknown agent or invalid token.")

    def active_plan(self, request_id, agent_id):
        plan = self.plan
        if plan is None or plan.request.request_id != request_id:
            raise CollectionError(409, "The collector is waiting for a different request.")
        if agent_id not in plan.sources:
            raise CollectionError(403, "The agent is outside the request roster.")
        return plan

    def receipts(self, request_id, agent_id):
        with self.lock:
            plan = self.active_plan(request_id, agent_id)
            return sorted(index for index, source in plan.received if source == agent_id)

    def accept(self, request_id, batch_index, agent_id, stream, length):
        key = (batch_index, agent_id)
        with self.lock:
            plan = self.active_plan(request_id, agent_id)
            if key not in plan.expected:
                raise CollectionError(400, "The batch is outside the request replay range.")
            if key in plan.received:
                return
            reports = plan.expected[key]
        if not 0 < length <= self.max_archive_bytes:
            raise CollectionError(413, "Bundle exceeds the configured size limit.")

        with TemporaryDirectory(prefix="upload-", dir=self.directory) as temp:
            archive_path = Path(temp) / "bundle.zip"
            with archive_path.open("wb") as target:
                remaining = length
                while remaining:
                    chunk = stream.read(min(BUFFER_BYTES, remaining))
                    if not chunk:
                        raise CollectionError(400, "Incomplete bundle upload.")
                    target.write(chunk)
                    remaining -= len(chunk)
            staged = Path(temp) / "media"
            staged.mkdir()
            routing = self.read_bundle(archive_path, staged, plan.request, key, reports)
            with self.lock:
                if self.active_plan(request_id, agent_id) is not plan:
                    raise CollectionError(409, "The collection plan changed during upload.")
                if key not in plan.received:
                    final_path = plan.directory / f"{batch_index}-{plan.sources.index(agent_id)}"
                    staged.rename(final_path)
                    plan.received[key] = (final_path, routing)

    def read_bundle(self, archive_path, staged, request, key, reports):
        from decentralized_truth_discovery.examples.deepseek_agents import route_candidates

        expected = {media_name(report): report.id for report in reports}
        try:
            with ZipFile(archive_path) as archive:
                members = archive.infolist()
                names = {member.filename for member in members}
                if len(names) != len(members) or "report.json" not in names or not (
                    names - {"report.json"} <= expected.keys()
                ):
                    raise ValueError("Unexpected or duplicate archive entries.")
                if any(member.compress_type != ZIP_STORED for member in members) or (
                    sum(member.file_size for member in members) > self.max_archive_bytes
                ):
                    raise ValueError("Bundle must contain bounded, uncompressed entries.")
                if archive.getinfo("report.json").file_size > MAX_METADATA_BYTES:
                    raise ValueError("Report metadata is too large.")
                metadata = json.loads(archive.read("report.json"))
                identity = report_identity(request, *key)
                if not isinstance(metadata, dict) or any(metadata.get(k) != v for k, v in identity.items()):
                    raise ValueError("Report identity does not match the request.")
                if metadata.get("candidates") != candidate_inventory(reports):
                    raise ValueError("The node's candidate inventory differs from the collector's manifest.")
                routing = metadata.get("routing")
                if not isinstance(routing, dict):
                    raise ValueError("Missing candidate routing.")
                route_candidates(reports, routing)
                missing = metadata.get("missing")
                if not isinstance(missing, list) or any(type(item) is not int for item in missing) or (
                    sorted(missing) != sorted(expected[name] for name in expected.keys() - names)
                ):
                    raise ValueError("Media inventory does not match the report.")
                for name in names - {"report.json"}:
                    with archive.open(name) as media, (staged / name).open("wb") as output:
                        shutil.copyfileobj(media, output, BUFFER_BYTES)
                return routing
        except (BadZipFile, EOFError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            raise CollectionError(400, f"Invalid oracle bundle: {exc}") from exc

    def snapshot(self):
        with self.lock:
            plan = self.plan
            if len(plan.received) < len(plan.expected):
                return None
            received = plan.received.copy()

        batches = {
            index: [
                replace(report, path=received[index, report.source][0] / media_name(report))
                for report in reports
            ]
            for index, reports in plan.batches.items()
        }
        routes = {key: routing for key, (_, routing) in received.items()}
        return plan.sources, batches, routes

    def progress(self):
        with self.lock:
            return len(self.plan.received), len(self.plan.expected)


class CollectionHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, collection, socket_timeout, **kwargs):
        self.collection = collection
        self.timeout = socket_timeout
        super().__init__(*args, **kwargs)

    def log_message(self, _format, *_args):
        pass

    def send_json(self, status, result):
        payload = json.dumps(result, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def dispatch(self, upload):
        try:
            match = ROUTE.fullmatch(urlsplit(self.path).path)
            if match is None or (match[3] is not None) != upload:
                raise CollectionError(404, "Unknown collection endpoint.")
            request_id, agent_id = int(match[1]), unquote(match[2])
            self.collection.authenticate(agent_id, self.headers.get("Authorization", ""))
            if upload:
                raw_length = self.headers.get("Content-Length", "")
                if not raw_length.isascii() or not raw_length.isdecimal() or len(raw_length) > 18:
                    raise CollectionError(411, "A valid Content-Length is required.")
                self.collection.accept(request_id, int(match[3]), agent_id, self.rfile, int(raw_length))
                result = {"accepted": True}
            else:
                result = {"received_batches": self.collection.receipts(request_id, agent_id)}
            self.send_json(200, result)
        except CollectionError as exc:
            self.send_json(exc.status, {"error": str(exc)})

    def do_GET(self):
        self.dispatch(upload=False)

    def do_PUT(self):
        self.dispatch(upload=True)


class CollectionServer(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 128


@contextmanager
def collect_reports(config, tokens):
    with TemporaryDirectory(prefix="truthfinder-oracle-") as directory:
        collection = Collection(directory, tokens, config.get("max_archive_bytes", DEFAULT_MAX_ARCHIVE_BYTES))
        timeout = config.get("timeout_seconds", 120)
        address = (config.get("host", "127.0.0.1"), config.get("port", DEFAULT_PORT))
        handler = partial(CollectionHandler, collection=collection, socket_timeout=timeout)
        with CollectionServer(address, handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield collection, server.server_port
            finally:
                server.shutdown()
                thread.join()
