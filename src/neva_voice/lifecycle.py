"""Daemon state and admission gate; independent of IPC and the inference engine."""

import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .protocol import DaemonState, ErrorCode, ProtocolError
from .task_queue import TaskQueue


class DaemonLifecycle:
    def __init__(self, queue: TaskQueue, instance_id: str | None = None) -> None:
        self.queue = queue
        self.instance_id = instance_id or str(uuid4())
        self._state = DaemonState.STARTING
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
            }

    def finish_initialization(self, error: BaseException | None) -> None:
        with self._lock:
            if self._state != DaemonState.STARTING:
                return
            if error is None:
                self._state = DaemonState.READY
            else:
                self.queue.close()
                self._state = DaemonState.FAILED

    def stop(self, instance_id: str | None = None) -> None:
        with self._lock:
            if instance_id is not None and instance_id != self.instance_id:
                raise ProtocolError(
                    ErrorCode.INSTANCE_MISMATCH, "Daemon instance has changed."
                )
            self.queue.close()
            self._state = DaemonState.STOPPING

    def submit(self, text: str, output: Path, instruct: str | None) -> dict:
        with self._lock:
            if self._state != DaemonState.READY:
                raise ProtocolError(
                    ErrorCode.SERVICE_NOT_READY,
                    f"Daemon is {self._state.value}.",
                )
            # Serialize admission with stop; never hold this lock during inference.
            return self.queue.submit(text=text, output=output, instruct=instruct)
