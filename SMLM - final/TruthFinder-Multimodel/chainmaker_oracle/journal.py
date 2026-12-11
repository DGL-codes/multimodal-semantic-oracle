"""Private checkpoints for the on-chain write and the following reputation commit."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

from .chain import Request


@contextmanager
def locked_directory(path):
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (path / "listener.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {path}. A listener may already be using this state directory.") from exc
        yield


def atomic_write(path, write):
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class PendingBatch:
    request: Request
    uri: str
    digest: str


class ReputationJournal:
    def __init__(self, path, chain_identity):
        self.path = path
        self.metadata = path / "reputation.json"
        self.comparisons = path / "pending-tool3.pkl"
        self.identity = chain_identity
        if self.metadata.exists():
            saved = json.loads(self.metadata.read_text(encoding="utf-8"))
            if saved.get("version") != 1 or saved.get("chain") != chain_identity:
                raise ValueError(f"{path} belongs to a different chain configuration or state version.")
            self.reputations = saved["reputations"]
            self.last_request = saved["last_request"]
            pending = saved["pending"]
            self.pending = PendingBatch(Request(**pending["request"]), pending["uri"], pending["digest"]) if pending else None
        else:
            self.reputations = {}
            self.last_request = 0
            self.pending = None

    def save(self, reputations, last_request, pending):
        document = {
            "version": 1, "chain": self.identity, "reputations": reputations,
            "last_request": last_request, "pending": asdict(pending) if pending else None,
        }
        content = json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8")
        atomic_write(self.metadata, lambda handle: handle.write(content))
        self.reputations, self.last_request, self.pending = reputations, last_request, pending

    def prepare(self, pending, arguments):
        if self.pending is not None or pending.request.request_id <= self.last_request:
            raise ValueError("A request is already prepared or has already committed reputations.")
        # SourceRuntime already transports these same Python/NumPy objects. The
        # checkpoint stays in the listener's private, locally managed directory.
        atomic_write(self.comparisons, lambda handle: pickle.dump(arguments, handle, protocol=5))
        self.save(self.reputations, self.last_request, pending)

    def load_arguments(self):
        if self.pending is None:
            raise ValueError("There is no prepared batch.")
        try:
            with self.comparisons.open("rb") as handle:
                return pickle.load(handle)
        except (pickle.UnpicklingError, EOFError) as exc:
            raise ValueError(f"Tool 3 checkpoint is unreadable: {self.comparisons}") from exc

    def commit(self, request_id, updated):
        if self.pending is None or self.pending.request.request_id != request_id:
            raise ValueError("The reputation commit does not match the prepared request.")
        states = self.reputations | {source: state for source, state in updated.items() if state is not None}
        self.save(states, request_id, None)
        self.comparisons.unlink(missing_ok=True)
