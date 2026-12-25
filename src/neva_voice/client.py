import json
import socket
from pathlib import Path
from typing import Any

SOCKET_PATH = Path.home() / ".neva-voice" / "daemon.sock"


class VoiceClient:
    def request(
        self,
        action: str,
        timeout: float = 120,
        **payload: Any,
    ) -> dict[str, Any]:
        request = {"action": action, **payload}

        with socket.socket(
            socket.AF_UNIX,
            socket.SOCK_STREAM,
        ) as sock:
            sock.settimeout(timeout)
            sock.connect(str(SOCKET_PATH))

            sock.sendall(
                (json.dumps(request) + "\n").encode("utf-8")
            )

            with sock.makefile("rb") as reader:
                response = json.loads(reader.readline())

        if not response["success"]:
            raise RuntimeError(response["error"])

        return response

    def ping(self) -> bool:
        try:
            self.request("ping", timeout=1)
            return True
        except OSError:
            return False

    def shutdown(self) -> None:
        self.request("shutdown")

    def generate(
        self,
        text: str,
        output: Path,
        instruct: str | None = None,
    ) -> Path:
        response = self.request(
            "generate",
            text=text,
            output=str(output.expanduser().resolve()),
            instruct=instruct,
        )

        return Path(response["output"])
