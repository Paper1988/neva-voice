import json
import socket
from pathlib import Path

SOCKET_PATH = Path.home() / ".neva-voice" / "daemon.sock"


class VoiceClient:
    def generate(
        self,
        text: str,
        output: Path,
        instruct: str | None = None,
    ) -> Path:
        request = {
            "text": text,
            "output": str(output.expanduser().resolve()),
            "instruct": instruct,
        }

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(120)
            sock.connect(str(SOCKET_PATH))

            sock.sendall(
                (json.dumps(request) + "\n").encode("utf-8")
            )

            with sock.makefile("rb") as reader:
                response = json.loads(reader.readline())

        if not response["success"]:
            raise RuntimeError(response["error"])

        return Path(response["output"])
