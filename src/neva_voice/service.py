import subprocess
import sys
import time

from .client import SOCKET_PATH, VoiceClient

LOG_PATH = SOCKET_PATH.parent / "daemon.log"


class VoiceService:
    def __init__(self) -> None:
        self.client = VoiceClient()

    def start(self) -> None:
        if SOCKET_PATH.exists():
            if self.client.ping():
                print("Neva is already running.")
                return

            raise RuntimeError(
                "Socket exists but daemon is not responding."
            )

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

        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"Daemon exited. Check {LOG_PATH}"
                )

            if self.client.ping():
                print(f"Neva is ready. (PID: {process.pid})")
                return

            time.sleep(0.1)

        raise TimeoutError(
            f"Daemon startup timed out. Check {LOG_PATH}"
        )

    def stop(self) -> None:
        if not SOCKET_PATH.exists():
            print("Neva is not running.")
            return

        self.client.shutdown()

        deadline = time.monotonic() + 10

        while SOCKET_PATH.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Daemon shutdown timed out.")

            time.sleep(0.1)

        print("Neva stopped.")

    def status(self) -> None:
        if not SOCKET_PATH.exists():
            print("Neva is offline.")
        elif self.client.ping():
            print("Neva is online.")
        else:
            print("Neva is busy or unresponsive.")
