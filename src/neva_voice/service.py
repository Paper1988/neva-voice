import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from .client import SOCKET_PATH, VoiceClient
from .lock import DaemonLock, LockBusyError
from .protocol import DaemonState
from .runtime import cleanup_stale_socket

LOG_PATH = SOCKET_PATH.parent / "daemon.log"
POLL_INTERVAL = 0.1


class VoiceService:
    def __init__(
        self,
        socket_path: Path = SOCKET_PATH,
        *,
        command: Sequence[str] | None = None,
    ) -> None:
        self.socket_path = socket_path
        self.client = VoiceClient(socket_path)
        self.daemon_lock = socket_path.parent / "daemon.lock"
        self.service_lock = socket_path.parent / "service.lock"
        self.log_path = socket_path.parent / "daemon.log"
        self.command = list(command or [sys.executable, "-m", "neva_voice.daemon"])

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Daemon lifecycle operation timed out.")
        return remaining

    def _pause(self, deadline: float) -> None:
        time.sleep(min(POLL_INTERVAL, self._remaining(deadline)))

    @contextmanager
    def _management_lock(self, deadline: float) -> Iterator[None]:
        lock = DaemonLock(self.service_lock)
        while True:
            self._remaining(deadline)
            try:
                lock.__enter__()
                break
            except LockBusyError:
                self._pause(deadline)
        try:
            yield
        finally:
            lock.__exit__(None, None, None)

    def _probe(self, deadline: float) -> dict[str, Any] | None:
        timeout = min(1.0, self._remaining(deadline))
        try:
            return self.client.lifecycle(timeout)
        except OSError:
            return None

    def _launch(self, lock: DaemonLock) -> tuple[str, subprocess.Popen]:
        instance_id = str(uuid4())
        with self.log_path.open("a") as log:
            # Transfer the already-held lifetime lock to the child. Closing our
            # descriptor after Popen does not unlock the child's descriptor.
            fd = lock.fileno()
            process = subprocess.Popen(
                [
                    *self.command,
                    "--socket-path",
                    str(self.socket_path),
                    "--lock-fd",
                    str(fd),
                    "--instance-id",
                    instance_id,
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(fd,),
            )
        return instance_id, process

    def _select_start(self, deadline: float) -> tuple[str, subprocess.Popen | None]:
        """Called under service.lock; never wait for model initialization here."""
        while True:
            self._remaining(deadline)
            try:
                with DaemonLock(self.daemon_lock) as lock:
                    cleanup_stale_socket(self.socket_path)
                    return self._launch(lock)
            except LockBusyError:
                pass

            info = self._probe(deadline)
            if info is not None:
                state = DaemonState(info["state"])
                if state in (DaemonState.STARTING, DaemonState.READY):
                    return info["instance_id"], None
                if state == DaemonState.FAILED:
                    raise RuntimeError(
                        f"Daemon failed. Run neva-voice restart. Check {self.log_path}"
                    )
            self._pause(deadline)

    def _wait_ready(
        self,
        instance_id: str,
        process: subprocess.Popen | None,
        deadline: float,
    ) -> None:
        while True:
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"Daemon exited. Check {self.log_path}")
            info = self._probe(deadline)
            if info is not None:
                if info["instance_id"] != instance_id:
                    raise RuntimeError("Daemon instance changed during startup.")
                state = DaemonState(info["state"])
                if state == DaemonState.READY:
                    print(f"Neva is ready. (PID: {info['pid']})")
                    return
                if state in (DaemonState.STOPPING, DaemonState.FAILED):
                    raise RuntimeError(f"Daemon is {state.value}. Check {self.log_path}")
            else:
                try:
                    with DaemonLock(self.daemon_lock):
                        raise RuntimeError(f"Daemon exited. Check {self.log_path}")
                except LockBusyError:
                    pass
            self._pause(deadline)

    def start(self, timeout: float = 30) -> None:
        deadline = time.monotonic() + timeout
        with self._management_lock(deadline):
            instance_id, process = self._select_start(deadline)
        # Do not terminate the shared daemon on timeout or CLI interruption.
        self._wait_ready(instance_id, process, deadline)

    def _stop_locked(self, deadline: float) -> None:
        instance_id: str | None = None
        requested = False
        while True:
            self._remaining(deadline)
            try:
                with DaemonLock(self.daemon_lock):
                    cleanup_stale_socket(self.socket_path)
                    print("Neva stopped." if instance_id else "Neva is not running.")
                    return
            except LockBusyError:
                pass

            info = self._probe(deadline)
            if info is not None:
                if instance_id is not None and info["instance_id"] != instance_id:
                    raise RuntimeError("Daemon instance changed during shutdown.")
                instance_id = info["instance_id"]
                if not requested:
                    if info["state"] != DaemonState.STOPPING:
                        try:
                            self.client.shutdown(
                                instance_id, timeout=min(1.0, self._remaining(deadline))
                            )
                        except OSError:
                            # A lost response does not prove shutdown failed.
                            self._pause(deadline)
                            continue
                    requested = True
                    print("Waiting for Neva to finish...", flush=True)
            self._pause(deadline)

    def stop(self, timeout: float = 300) -> None:
        deadline = time.monotonic() + timeout
        with self._management_lock(deadline):
            self._stop_locked(deadline)

    def restart(self) -> None:
        stop_deadline = time.monotonic() + 300
        with self._management_lock(stop_deadline):
            self._stop_locked(stop_deadline)
            start_deadline = time.monotonic() + 30
            instance_id, process = self._select_start(start_deadline)
        self._wait_ready(instance_id, process, start_deadline)

    def status(self) -> None:
        try:
            response = self.client.status(timeout=1.0)
        except OSError:
            try:
                with DaemonLock(self.daemon_lock):
                    if self.socket_path.is_socket():
                        print("Neva is offline (stale socket).")
                    elif self.socket_path.exists() or self.socket_path.is_symlink():
                        print("Neva is offline (socket path conflict).")
                    else:
                        print("Neva is offline.")
            except LockBusyError:
                print("Neva is starting, stopping, or unresponsive (daemon lock held).")
            return

        try:
            state = DaemonState(response["state"])
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError(
                "Incompatible daemon status. Stop the previous daemon version first."
            ) from exc
        stats = response["stats"]
        if state == DaemonState.READY and not response["worker_alive"]:
            print("Neva's inference worker is offline.")
        elif state == DaemonState.READY:
            print("Neva is online.")
        else:
            print(f"Neva is {state.value}.")

        if reason := response.get("failure_reason"):
            print(f"Reason: {reason}")

        print()
        print(f"Pending:   {stats['pending']}")
        print(f"Running:   {stats['running']}")
        print(f"Completed: {stats['completed']}")
        print(f"Failed:    {stats['failed']}")
        print(f"Cancelled: {stats['cancelled']}")
        print(f"Total:     {stats['total']}")
        print()
        print(f"Retained:  {stats['retained']}")
        print(f"History:   {stats['history']}/{stats['max_history']}")
        print(f"Capacity:  {stats['max_pending']}")
        print(f"TTL:       {stats['history_ttl']} s")
