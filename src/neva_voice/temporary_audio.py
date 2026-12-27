"""Daemon-owned temporary inference artifacts, independent of task history."""

import errno
import logging
import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from .lifecycle import DaemonLifecycle
from .protocol import ErrorCode, ProtocolError, is_artifact_id
from .task import TaskStatus, TerminalReceipt

logger = logging.getLogger(__name__)
TEMP_AUDIO_TTL = 300.0
TEMP_AUDIO_SWEEP_INTERVAL = 1.0
MARKER = ".neva-artifact"
DIRECTORY_PREFIX = "artifact-"


def temporary_root(socket_path: Path) -> Path:
    return socket_path.parent / "temporary-audio"


def validate_persistent_output(output: Path, root: Path) -> Path:
    destination = output.expanduser().resolve()
    if destination.is_relative_to(root.resolve()):
        raise ProtocolError(
            ErrorCode.INVALID_REQUEST,
            "Output cannot be inside the daemon's temporary audio directory.",
        )
    return destination


@dataclass(slots=True)
class TemporaryArtifact:
    id: str
    output: Path
    receipt: TerminalReceipt = field(default_factory=TerminalReceipt)
    released: bool = False


class TemporaryAudioStore:
    """Owns only its private marked artifact directories.

    Create and recover under daemon.lock. Close only after all writers and
    request handlers have exited. No filesystem I/O is performed by the
    task queue's terminal receipt notification.
    """

    def __init__(self, root: Path, *, ttl: float = TEMP_AUDIO_TTL) -> None:
        if not 0 < ttl < float("inf"):
            raise ValueError("Temporary audio TTL must be positive and finite.")
        self.root = root.absolute()
        self.ttl = ttl
        self._lock = Lock()
        self._cleanup_lock = Lock()
        self._artifacts: dict[str, TemporaryArtifact] = {}
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise RuntimeError(f"Unsafe temporary audio directory: {self.root}")
        self._recover()

    def _directory(self, artifact_id: str) -> Path:
        return self.root / f"{DIRECTORY_PREFIX}{artifact_id}"

    def _remove(self, artifact_id: str) -> bool:
        directory = self._directory(artifact_id)
        try:
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
                logger.warning("Refusing to remove unsafe artifact: %s", directory)
                return False
            marker = directory / MARKER
            try:
                marker_info = marker.lstat()
            except FileNotFoundError:
                # A crash between mkdir and marker creation can leave an empty dir.
                try:
                    directory.rmdir()
                except OSError as exc:
                    if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        raise
                    logger.warning(
                        "Refusing to remove unmarked artifact: %s", directory
                    )
                    return False
                return True
            if (
                not stat.S_ISREG(marker_info.st_mode)
                or marker.read_text(encoding="ascii") != artifact_id
            ):
                logger.warning("Refusing to remove unmarked artifact: %s", directory)
                return False
            # Preserve the marker until the contents are gone. Interrupted
            # cleanup remains recognizable on the next daemon startup.
            for entry in directory.iterdir():
                if entry.name == MARKER:
                    continue
                if stat.S_ISDIR(entry.lstat().st_mode):
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            marker.unlink()
            directory.rmdir()
            return True
        except FileNotFoundError:
            return not directory.exists() and not directory.is_symlink()
        except (OSError, UnicodeError):
            logger.warning(
                "Could not clean temporary audio: %s", directory, exc_info=True
            )
            return False

    def _recover(self) -> None:
        for entry in self.root.iterdir():
            if entry.name.startswith(DIRECTORY_PREFIX):
                artifact_id = entry.name.removeprefix(DIRECTORY_PREFIX)
                if is_artifact_id(artifact_id):
                    self._remove(artifact_id)

    def allocate(self) -> TemporaryArtifact:
        artifact_id = uuid4().hex
        directory = self._directory(artifact_id)
        directory.mkdir(mode=0o700)
        try:
            (directory / MARKER).write_text(artifact_id, encoding="ascii")
        except BaseException:
            # No task has been admitted yet; only this newly created directory
            # can be removed here.
            shutil.rmtree(directory)
            raise
        artifact = TemporaryArtifact(artifact_id, directory / "neva.wav")
        with self._lock:
            self._artifacts[artifact_id] = artifact
        return artifact

    def release(self, artifact_id: str) -> None:
        with self._lock:
            artifact = self._artifacts.get(artifact_id)
            if artifact is not None:
                artifact.released = True

    def discard(self, artifact: TemporaryArtifact) -> None:
        """Only for allocation followed by a rejected submission."""
        artifact.receipt.mark(TaskStatus.FAILED)
        self.release(artifact.id)
        self.sweep()

    def sweep(self, *, now: float | None = None) -> None:
        instant = monotonic() if now is None else now
        with self._cleanup_lock:
            with self._lock:
                candidates = [
                    artifact.id
                    for artifact in self._artifacts.values()
                    if artifact.receipt.finished.is_set()
                    and (
                        artifact.released
                        or artifact.receipt.status != TaskStatus.COMPLETED
                        or instant >= artifact.receipt.finished_at + self.ttl
                    )
                ]
            for artifact_id in candidates:
                if self._remove(artifact_id):
                    with self._lock:
                        self._artifacts.pop(artifact_id, None)

    def close(self) -> None:
        # Caller has stopped and joined the writer and all IPC handlers.
        with self._cleanup_lock:
            with self._lock:
                candidates = list(self._artifacts)
            for artifact_id in candidates:
                if self._remove(artifact_id):
                    with self._lock:
                        self._artifacts.pop(artifact_id, None)


def generate_temporary(
    lifecycle: DaemonLifecycle,
    store: TemporaryAudioStore,
    text: str,
    instruct: str | None,
    wait_timeout: float,
) -> dict:
    artifact = store.allocate()
    try:
        task = lifecycle.submit(
            text, artifact.output, instruct, receipt=artifact.receipt
        )
    except BaseException:
        store.discard(artifact)
        raise

    try:
        result = lifecycle.queue.wait(task["id"], timeout=wait_timeout)
        if result["status"] != TaskStatus.COMPLETED:
            raise ProtocolError(
                ErrorCode.GENERATION_FAILED, result["error"] or result["status"]
            )
        return {
            "success": True,
            "artifact_id": artifact.id,
            "output": str(artifact.output),
        }
    except BaseException:
        # A wait timeout is not a cancellation. The receipt prevents deletion
        # while inference can still write, even after the handler has returned.
        store.release(artifact.id)
        raise
