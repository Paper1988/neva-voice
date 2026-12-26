import subprocess
import sys
import time

from .client import SOCKET_PATH, VoiceClient

LOG_PATH = SOCKET_PATH.parent / "daemon.log"


class VoiceService:
    def __init__(self) -> None:
        self.client = VoiceClient()

    def start(self) -> None:
        pid = self.client.get_pid()

        if pid is not None:
            print(f"Neva is already running. (PID: {pid})")
            return

        SOCKET_PATH.parent.mkdir(
            mode=0o700,
            parents=True,
            exist_ok=True,
        )

        with LOG_PATH.open("a") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "neva_voice.daemon"],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        deadline = time.monotonic() + 30

        try:
            while time.monotonic() < deadline:
                pid = self.client.get_pid()

                if pid is not None:
                    print(f"Neva is ready. (PID: {pid})")
                    return

                time.sleep(0.1)

            if process.poll() is not None:
                raise RuntimeError(f"Daemon exited. Check {LOG_PATH}")

            raise TimeoutError(f"Daemon startup timed out. Check {LOG_PATH}")

        except BaseException:
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

            raise

    def stop(self, timeout: float = 300) -> None:
        if not SOCKET_PATH.exists():
            print("Neva is not running.")
            return

        self.client.shutdown()

        print("Waiting for Neva to finish...", flush=True)

        deadline = time.monotonic() + timeout

        while SOCKET_PATH.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Daemon shutdown timed out.")

            time.sleep(0.1)

        print("Neva stopped.")

    def restart(self) -> None:
        self.stop()
        self.start()

    def status(self) -> None:
        if not SOCKET_PATH.exists():
            print("Neva is offline.")
            return

        try:
            response = self.client.status()
        except OSError:
            print("Neva is unresponsive.")
            return

        stats = response["stats"]

        if not response["worker_alive"]:
            print("Neva's inference worker is offline.")
        elif stats["closed"]:
            print("Neva is shutting down.")
        else:
            print("Neva is online.")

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
