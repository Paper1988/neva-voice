"""Daemon state and admission gate; independent of IPC and the inference engine."""

import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .protocol import DaemonState, ErrorCode, ProtocolError
from .task import TerminalReceipt
from .task_queue import TaskQueue


class DaemonLifecycle:
    def __init__(self, queue: TaskQueue, instance_id: str | None = None) -> None:
        self.queue = queue
        self.instance_id = instance_id or str(uuid4())
        self._state = DaemonState.STARTING
        self._failure_reason: str | None = None
        self._lock = Lock()

    @property
    def state(self) -> DaemonState:
        with self._lock:
            return self._state

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "pid": os.getpid(),
                "instance_id": self.instance_id,
                "state": self._state.value,
                "failure_reason": self._failure_reason,
            }

    def finish_initialization(self, error: BaseException | None) -> None:
        with self._lock:
            if self._state != DaemonState.STARTING:
                return
            if error is None:
                self._state = DaemonState.READY
            else:
                self.queue.close()
                self._failure_reason = "Inference engine initialization failed."
                self._state = DaemonState.FAILED

    def _fail_worker_locked(self, reason: str) -> None:
        if self._failure_reason is None:
            self._failure_reason = reason
        self.queue.abort(self._failure_reason)
        if self._state != DaemonState.STOPPING:
            self._state = DaemonState.FAILED

    def fail_worker(self, reason: str) -> None:
        """Atomically close admission and fail tasks when the worker exits abnormally."""
        with self._lock:
            self._fail_worker_locked(reason)

    def worker_exited(self) -> None:
        """Fallback when the control loop observes a dead worker."""
        with self._lock:
            if self._state in (DaemonState.STARTING, DaemonState.READY):
                self._fail_worker_locked("Inference worker exited unexpectedly.")
            elif self._state == DaemonState.STOPPING:
                stats = self.queue.stats()
                if stats["pending"] or stats["running"]:
                    self._fail_worker_locked("Inference worker exited during shutdown.")

    def stop(self, instance_id: str | None = None) -> None:
        with self._lock:
            if instance_id is not None and instance_id != self.instance_id:
                raise ProtocolError(
                    ErrorCode.INSTANCE_MISMATCH, "Daemon instance has changed."
                )
            self.queue.close()
            self._state = DaemonState.STOPPING

    def submit(
        self,
        text: str,
        output: Path,
        instruct: str | None,
        *,
        receipt: TerminalReceipt | None = None,
    ) -> dict:
        with self._lock:
            if self._state != DaemonState.READY:
                raise ProtocolError(
                    ErrorCode.SERVICE_NOT_READY,
                    f"Daemon is {self._state.value}.",
                )
            # Serialize admission with stop; never hold this lock during inference.
            return self.queue.submit(
                text=text, output=output, instruct=instruct, receipt=receipt
            )
