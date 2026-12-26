import json
import logging
import os
import socket
import socketserver
import stat
from pathlib import Path
from threading import Thread

from .engine import VoiceEngine
from .lock import DaemonLock
from .protocol import (
    DEFAULT_WAIT_TIMEOUT,
    MAX_REQUEST_BYTES,
    SOCKET_READ_TIMEOUT,
    Action,
    ErrorCode,
    ProtocolError,
    decode_request,
)
from .task_queue import TaskNotFoundError, TaskQueue
from .worker import InferenceWorker

logger = logging.getLogger(__name__)

SOCKET_PATH = Path.home() / ".neva-voice" / "daemon.sock"
LOCK_PATH = SOCKET_PATH.parent / "daemon.lock"


class RequestHandler(socketserver.StreamRequestHandler):
    def setup(self) -> None:
        self.request.settimeout(SOCKET_READ_TIMEOUT)
        super().setup()

    def handle(self) -> None:
        try:
            data = self.rfile.readline(MAX_REQUEST_BYTES + 1)

            if not data:
                return

            request = decode_request(data)
            response = self.dispatch(request)

        except ProtocolError as exc:
            response = exc.to_dict()

        except TaskNotFoundError as exc:
            response = ProtocolError(
                ErrorCode.TASK_NOT_FOUND,
                f"Task not found: {exc.task_id}",
            ).to_dict()

        except TimeoutError as exc:
            response = ProtocolError(
                ErrorCode.TIMEOUT,
                str(exc) or "Request timed out.",
            ).to_dict()

        except Exception:
            logger.exception("Unexpected IPC request failure.")

            response = ProtocolError(
                ErrorCode.INTERNAL_ERROR,
                "An internal server error occurred.",
            ).to_dict()

        try:
            self.wfile.write((json.dumps(response) + "\n").encode("utf-8"))
        except OSError:
            pass

    def dispatch(self, request: dict) -> dict:
        server = self.server

        if not isinstance(server, VoiceServer):
            raise TypeError("Invalid server type.")

        queue = server.queue
        action = Action(request["action"])

        match action:
            case Action.PING:
                return {
                    "success": True,
                    "pid": os.getpid(),
                }

            case Action.STATUS:
                return {
                    "success": True,
                    "stats": queue.stats(),
                    "worker_alive": server.worker.is_alive,
                }

            case Action.SUBMIT:
                task = queue.submit(
                    text=request["text"],
                    output=Path(request["output"]),
                    instruct=request["instruct"],
                )

                return {
                    "success": True,
                    "task": task,
                }

            case Action.GET:
                return {
                    "success": True,
                    "task": queue.get(request["task_id"]),
                }

            case Action.WAIT:
                task = queue.wait(
                    request["task_id"],
                    timeout=request["wait_timeout"],
                )

                return {
                    "success": True,
                    "task": task,
                }

            case Action.CANCEL:
                return {
                    "success": True,
                    "cancelled": queue.cancel(request["task_id"]),
                }

            case Action.GENERATE:
                task = queue.submit(
                    text=request["text"],
                    output=Path(request["output"]),
                    instruct=request["instruct"],
                )

                result = queue.wait(
                    task["id"],
                    timeout=DEFAULT_WAIT_TIMEOUT,
                )

                if result["status"] != "completed":
                    raise ProtocolError(
                        ErrorCode.GENERATION_FAILED,
                        result["error"] or result["status"],
                    )

                return {
                    "success": True,
                    "output": result["output"],
                }

            case Action.SHUTDOWN:
                queue.close()

                Thread(
                    target=server.shutdown,
                    name="neva-shutdown",
                    daemon=True,
                ).start()

                return {"success": True}

        raise ProtocolError(
            ErrorCode.UNKNOWN_ACTION,
            f"Unknown action: {action}",
        )


class VoiceServer(
    socketserver.ThreadingMixIn,
    socketserver.UnixStreamServer,
):
    daemon_threads = False
    block_on_close = True

    def __init__(
        self,
        queue: TaskQueue,
        worker: InferenceWorker,
    ) -> None:
        self.queue = queue
        self.worker = worker

        super().__init__(
            str(SOCKET_PATH),
            RequestHandler,
        )


def cleanup_stale_socket() -> None:
    try:
        mode = SOCKET_PATH.lstat().st_mode
    except FileNotFoundError:
        return

    if not stat.S_ISSOCK(mode):
        raise RuntimeError(f"Refusing to remove non-socket file: {SOCKET_PATH}")

    with socket.socket(
        socket.AF_UNIX,
        socket.SOCK_STREAM,
    ) as sock:
        sock.settimeout(1.0)

        try:
            sock.connect(str(SOCKET_PATH))
        except ConnectionRefusedError:
            SOCKET_PATH.unlink(missing_ok=True)
        except FileNotFoundError:
            return
        else:
            raise RuntimeError("Another daemon is already listening.")


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format=("%(asctime)s [%(levelname)s] %(name)s: %(message)s"),
    )

    with DaemonLock(LOCK_PATH):
        cleanup_stale_socket()

        queue = TaskQueue()
        worker = InferenceWorker(
            VoiceEngine,
            queue,
        )

        print(
            "Loading Neva's voice...",
            flush=True,
        )

        worker.start()

        owns_socket = False

        try:
            with VoiceServer(queue, worker) as server:
                owns_socket = True

                SOCKET_PATH.chmod(0o600)

                print(
                    "Neva is ready.",
                    flush=True,
                )

                try:
                    server.serve_forever(poll_interval=0.1)
                except KeyboardInterrupt:
                    print("\nStopping Neva...")
                finally:
                    queue.close()

        finally:
            try:
                worker.stop()
            finally:
                if owns_socket:
                    SOCKET_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
