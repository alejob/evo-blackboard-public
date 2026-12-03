"""Shared durable call/episode checkpoints for finite batch allocations.

Only successfully persisted responses may be replayed. A request without a
durable response is deliberately ambiguous: a remote service may have processed
and billed it. Seeds do not make a second remote request an exact recovery.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import socket
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.genomes.checkpoint import CheckpointConfig


class CheckpointError(RuntimeError):
    pass


class PauseRequested(CheckpointError):
    """Cooperative stop, safe to resume in another allocation."""


class UnknownCallOutcome(CheckpointError):
    """No durable response exists; never issue an unaccounted duplicate request."""


def content_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_directory(path: Path) -> None:
    if path.is_dir():
        return
    durable_directory(path.parent)
    path.mkdir(exist_ok=True)
    fsync_directory(path.parent)


def atomic_bytes(path: Path, payload: bytes, *, replace: bool = False) -> None:
    """Publish old-or-new complete bytes, including a durable directory entry."""
    durable_directory(path.parent)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pending", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            os.unlink(temporary)
        fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, payload: Any, *, replace: bool = False) -> None:
    encoded = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    atomic_bytes(path, encoded.encode(), replace=replace)


def write_checkpoint(path: Path, payload: Any, *, replace: bool = False) -> None:
    atomic_json(path, {"format": "durable_v1", "checksum": content_hash(payload), "payload": payload}, replace=replace)


def read_checkpoint(path: Path) -> Any:
    try:
        envelope = json.loads(path.read_text())
        if (set(envelope) != {"format", "checksum", "payload"}
                or envelope["format"] != "durable_v1"
                or envelope["checksum"] != content_hash(envelope["payload"])):
            raise ValueError("checkpoint checksum/format mismatch")
        return envelope["payload"]
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise CheckpointError(f"invalid checkpoint: {path}") from exc


@dataclass(frozen=True)
class SavedCall:
    response: CompletionResponse
    seconds: float
    replayed: bool


class AllocationControl:
    def __init__(self, config: CheckpointConfig, *, clock: Callable[[], float] | None = None,
                 wall_clock: Callable[[], float] | None = None):
        self.config = config
        self.clock = clock or time.monotonic
        self.started = self.clock()
        self.scheduler_deadline_unix: int | None = None
        self.deadline = (self.started + config.wall_time_seconds
                         if config.wall_time_seconds is not None else float("inf"))
        if os.environ.get("SLURM_JOB_END_TIME"):
            try:
                self.scheduler_deadline_unix = int(os.environ["SLURM_JOB_END_TIME"])
                if self.scheduler_deadline_unix <= 0:
                    raise ValueError("nonpositive scheduler deadline")
            except ValueError as exc:
                raise CheckpointError("invalid SLURM_JOB_END_TIME") from exc
            remaining = self.scheduler_deadline_unix - (wall_clock or time.time)()
            self.deadline = min(self.deadline, self.started + remaining)
        self.stop_reason: str | None = None
        self._handlers: dict[int, Any] = {}

    def request_stop(self, reason: str = "requested") -> None:
        self.stop_reason = reason

    def check(self, *, required_seconds: float = 0.0) -> None:
        if required_seconds < 0:
            raise ValueError("negative admission duration")
        if self.stop_reason is None and self.clock() + required_seconds >= (
                self.deadline - self.config.safety_margin_seconds):
            self.stop_reason = "allocation_deadline"
        if self.stop_reason is not None:
            raise PauseRequested(self.stop_reason)

    def _signal(self, signum: int, frame: Any) -> None:
        # No exceptions, locks, file I/O, or provider cancellation in a handler.
        self.stop_reason = f"signal_{signal.Signals(signum).name}"

    def install_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise CheckpointError("install allocation signal handlers from the main thread")
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            self._handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, self._signal)

    def restore_handlers(self) -> None:
        for signum, handler in self._handlers.items():
            signal.signal(signum, handler)
        self._handlers.clear()


class CheckpointSession:
    """One writer per study, multiple concurrent worker calls, no module state."""

    def __init__(
        self, root: Path, *, fingerprint: str, phase: str, seed: int,
        config: CheckpointConfig, resume: bool = False,
        control: AllocationControl | None = None, handle_signals: bool = True,
    ) -> None:
        if type(seed) is not int or not phase or not phase.replace("_", "").isalnum():
            raise ValueError("checkpoint session requires an integer seed and a simple phase name")
        self.root = root
        self.fingerprint = fingerprint
        self.phase = phase
        self.seed = seed
        self.resume = resume
        self.control = control or AllocationControl(config)
        self.handle_signals = handle_signals
        self._mutex = threading.RLock()
        self._descriptor: int | None = None
        self.allocation = 0
        self.completed = False
        self.progress: dict[str, Any] = {}

    def __enter__(self) -> "CheckpointSession":
        durable_directory(self.root)
        self._descriptor = os.open(self.root / "writer.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(self._descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(self._descriptor)
            self._descriptor = None
            raise CheckpointError("another process owns this study checkpoint") from exc
        try:
            identity = {"fingerprint": self.fingerprint, "seed": self.seed, "format": "durable_v1"}
            identity_path = self.root / "identity.json"
            if identity_path.exists():
                if read_checkpoint(identity_path) != identity:
                    raise CheckpointError("checkpoint scientific fingerprint or seed changed")
            else:
                write_checkpoint(identity_path, identity)
            progress_path = self.root / f"{self.phase}_progress.json"
            if progress_path.exists():
                if not self.resume:
                    raise CheckpointError("phase checkpoint already exists; explicit --resume is required")
                self.progress = read_checkpoint(progress_path)
            allocations = self.root / "allocations"
            durable_directory(allocations)
            self.allocation = max((int(p.stem) for p in allocations.glob("*.json")), default=0) + 1
            write_checkpoint(allocations / f"{self.allocation:06d}.json", {
                "allocation": self.allocation, "phase": self.phase, "source_host": socket.gethostname(),
                "artifact_root": str(self.root.parent.resolve()), "pid": os.getpid(), "started_unix": time.time(),
                "runtime": self.control.config.model_dump(),
                "scheduler_deadline_unix": self.control.scheduler_deadline_unix,
                "scheduler_job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID"),
            })
            if self.handle_signals:
                self.control.install_handlers()
            self.save_progress(status="running", reason=None)
            return self
        except BaseException:
            if self.handle_signals:
                self.control.restore_handlers()
            self._release()
            raise

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> None:
        try:
            status = ("completed" if self.completed and exc is None else "paused" if isinstance(exc, PauseRequested)
                      else "blocked_unknown_call" if isinstance(exc, UnknownCallOutcome)
                      else "interrupted" if exc is not None else "stopped")
            self.save_progress(status=status, reason=str(exc) if isinstance(exc, PauseRequested)
                               else type(exc).__name__ if exc is not None else None)
        finally:
            if self.handle_signals:
                self.control.restore_handlers()
            self._release()

    def _release(self) -> None:
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None

    def _assert_active(self) -> None:
        if self._descriptor is None:
            raise CheckpointError("checkpoint session must hold the study lock")

    def save_progress(self, **changes: Any) -> None:
        with self._mutex:
            self._assert_active()
            self.progress.update(changes)
            self.progress.update(phase=self.phase, allocation=self.allocation, updated_unix=time.time(),
                                 allocation_active_seconds=self.control.clock() - self.control.started)
            write_checkpoint(self.root / f"{self.phase}_progress.json", self.progress, replace=True)

    def _path(self, namespace: str, kind: str, key: str, *, phase: str | None = None) -> Path:
        if not kind or not kind.replace("_", "").isalnum():
            raise ValueError("checkpoint kind must be a simple name")
        identifier = content_hash([self.phase if phase is None else phase, namespace, key])
        return self.root / kind / identifier[:2] / f"{identifier}.json"

    def load_value(self, namespace: str, kind: str, *, identity: Any,
                   phase: str | None = None) -> Any | None:
        self._assert_active()
        path = self._path(namespace, kind, "value", phase=phase)
        if not path.exists():
            return None
        stored = read_checkpoint(path)
        if (stored["identity"] != content_hash(identity) or stored["namespace"] != namespace
                or stored["phase"] != (self.phase if phase is None else phase)):
            raise CheckpointError(f"checkpoint unit identity changed: {namespace}")
        return stored["value"]

    def save_value(self, namespace: str, kind: str, value: Any, *, identity: Any) -> None:
        if value is None:
            raise ValueError("checkpoint values must be non-null JSON results")
        with self._mutex:
            existing = self.load_value(namespace, kind, identity=identity)
            if existing is not None:
                if content_hash(existing) != content_hash(value):
                    raise CheckpointError(f"refusing to change completed checkpoint: {namespace}")
                return
            write_checkpoint(self._path(namespace, kind, "value"), {
                "identity": content_hash(identity), "value": value,
                "phase": self.phase, "namespace": namespace})
            self.save_progress(last_completed_unit=namespace, last_completed_kind=kind)

    def values(self, kind: str) -> Iterator[Any]:
        self._assert_active()
        self._path("", kind, "")  # validate the directory name
        for path in sorted((self.root / kind).glob("*/*.json")):
            stored = read_checkpoint(path)
            if stored["phase"] == self.phase:
                yield stored["value"]

    def call(
        self, namespace: str, key: str, *, request: dict[str, Any],
        invoke: Callable[[], CompletionResponse], required_seconds: float,
        prepare: Callable[[], None] | None = None,
    ) -> SavedCall:
        request_path = self._path(namespace, "requests", key)
        response_path = self._path(namespace, "responses", key)
        with self._mutex:
            self._assert_active()
            if request_path.exists():
                original = read_checkpoint(request_path)
                if original["request_hash"] != content_hash(request):
                    raise CheckpointError(f"replay request changed: {namespace}/{key}")
                if not response_path.exists():
                    raise UnknownCallOutcome(f"remote outcome unknown; request retained at {request_path}")
                saved = read_checkpoint(response_path)
                if saved["request_hash"] != original["request_hash"]:
                    raise CheckpointError("saved response belongs to a different request")
                return SavedCall(CompletionResponse(**saved["response"]), saved["seconds"], True)
            if response_path.exists():
                raise CheckpointError("response checkpoint has no matching request")
            self.control.check(required_seconds=required_seconds)
            # Optional local-only initialization (e.g. credential loading) must
            # finish before recording intent to send a possibly billable call.
            if prepare is not None:
                prepare()
            self.control.check(required_seconds=required_seconds)
            write_checkpoint(request_path, {"request_hash": content_hash(request), "request": request,
                "allocation": self.allocation, "source_host": socket.gethostname(), "started_unix": time.time()})
            self.save_progress(active_unit=namespace, active_call=key)
        started = time.monotonic()
        try:
            response = invoke()
        except Exception as exc:
            with self._mutex:
                write_checkpoint(self._path(namespace, "request_errors", key), {
                    "error_type": type(exc).__name__, "allocation": self.allocation,
                    "request_hash": content_hash(request)})
            # Exception chains are printed by CLI entrypoints. Keep provider
            # response bodies and credentials out of that diagnostic channel.
            raise UnknownCallOutcome(f"request failed without a durable response: {request_path}") from None
        seconds = time.monotonic() - started
        with self._mutex:
            write_checkpoint(response_path, {"request_hash": content_hash(request),
                "response": asdict(response), "seconds": seconds, "allocation": self.allocation,
                "source_host": socket.gethostname(), "received_unix": time.time()})
            self.save_progress(last_saved_call=f"{namespace}/{key}")
        return SavedCall(response, seconds, False)

    def validate_call(self, namespace: str, key: str, *, request: dict[str, Any]) -> bool:
        """Check every member of a wave before submitting any new request."""
        with self._mutex:
            self._assert_active()
            request_path = self._path(namespace, "requests", key)
            response_path = self._path(namespace, "responses", key)
            if not request_path.exists():
                if response_path.exists():
                    raise CheckpointError("response checkpoint has no matching request")
                return False
            original = read_checkpoint(request_path)
            if original["request_hash"] != content_hash(request):
                raise CheckpointError(f"replay request changed: {namespace}/{key}")
            if not response_path.exists():
                raise UnknownCallOutcome(f"remote outcome unknown; request retained at {request_path}")
            saved = read_checkpoint(response_path)
            if saved["request_hash"] != original["request_hash"]:
                raise CheckpointError("saved response belongs to a different request")
            return True

    def _backup_trace(self, path: Path) -> None:
        self._assert_active()
        if not self.resume:
            raise FileExistsError(path)
        index = 1
        while True:
            backup = path.with_name(f"{path.stem}.interrupted_{index:04d}{path.suffix}")
            try:
                os.link(path, backup)
                break
            except FileExistsError:
                index += 1
        fsync_directory(path.parent)

    def preserve_partial_trace(self, path: Path) -> None:
        self._assert_active()
        if not path.exists():
            return
        self._backup_trace(path)
        path.unlink()
        fsync_directory(path.parent)

    def repair_jsonl_tail(self, path: Path) -> None:
        """Preserve a torn append and restore only complete newline-ended records."""
        data = path.read_bytes()
        valid = data if data.endswith(b"\n") else data[:data.rfind(b"\n") + 1]
        try:
            for line in valid.splitlines():
                json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise CheckpointError(f"corruption inside the durable trace: {path}") from exc
        if valid != data:
            # Keep the canonical path present even if repair itself is killed.
            self._backup_trace(path)
            atomic_bytes(path, valid, replace=True)
