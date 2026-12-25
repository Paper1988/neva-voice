import json
import socketserver
from pathlib import Path

from .engine import VoiceEngine

SOCKET_PATH = Path.home() / ".neva-voice" / "daemon.sock"


class RequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        try:
            request = json.loads(self.rfile.readline())
            action = request.get("action", "generate")

            match action:
                case "ping":
                    response = {"success": True}

                case "shutdown":
                    response = {"success": True}
                    self.server.stopping = True

                case "generate":
                    output = self.server.engine.generate(
                        text=request["text"],
                        output=Path(request["output"]),
                        instruct=request.get("instruct"),
                    )

                    response = {
                        "success": True,
                        "output": str(output),
                    }

                case _:
                    raise ValueError(f"Unknown action: {action}")

        except Exception as exc:
            response = {
                "success": False,
                "error": str(exc),
            }

        self.wfile.write(
            (json.dumps(response) + "\n").encode("utf-8")
        )


class VoiceServer(socketserver.UnixStreamServer):
    def __init__(self, engine: VoiceEngine) -> None:
        self.engine = engine
        self.stopping = False
        super().__init__(str(SOCKET_PATH), RequestHandler)


def main() -> None:
    SOCKET_PATH.parent.mkdir(
        mode=0o700,
        parents=True,
        exist_ok=True,
    )

    if SOCKET_PATH.exists():
        raise RuntimeError(
            f"Socket already exists: {SOCKET_PATH}"
        )

    print("Loading Neva's voice...", flush=True)
    engine = VoiceEngine()

    server = VoiceServer(engine)

    try:
        SOCKET_PATH.chmod(0o600)
        print("Neva is ready.", flush=True)
        while not server.stopping:
            server.handle_request()

    except KeyboardInterrupt:
        print("\nStopping Neva...")

    finally:
        server.server_close()
        SOCKET_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
