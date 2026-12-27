import argparse
import json
import logging
import socketserver
from collections.abc import Callable
from pathlib import Path
from time import monotonic

from .lifecycle import DaemonLifecycle
from .lock import DaemonLock
from .protocol import (
    DEFAULT_WAIT_TIMEOUT,
    MAX_REQUEST_BYTES,
    SOCKET_READ_TIMEOUT,
    Action,
    DaemonState,
    ErrorCode,
    ProtocolError,
    decode_request,
)
from .runtime import cleanup_stale_socket, unlink_owned_socket
from .task_queue import TaskNotFoundError, TaskQueue
from .temporary_audio import (
    TEMP_AUDIO_SWEEP_INTERVAL,
    TemporaryAudioStore,
    generate_temporary,
    temporary_root,
    validate_persistent_output,
)
from .worker import InferenceWorker, SpeechEngine

logger = logging.getLogger(__name__)

SOCKET_PATH = Path.home() / ".neva-voice" / "daemon.sock"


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
            # A lost reply cannot leave a permanent artifact. If the complete
            # reply was buffered but never read, the TTL provides the fallback.
            if isinstance(self.server, VoiceServer) and "artifact_id" in response:
                self.server.temporary_audio.release(response["artifact_id"])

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
                    **server.lifecycle.snapshot(),
                }

            case Action.STATUS:
                return {
                    "success": True,
                    **server.lifecycle.snapshot(),
                    "stats": queue.stats(),
                    "worker_alive": server.worker.is_alive,
                }

            case Action.SUBMIT:
                task = server.lifecycle.submit(
                    text=request["text"],
                    output=validate_persistent_output(
                        Path(request["output"]), server.temporary_audio.root
                    ),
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
                task = server.lifecycle.submit(
                    text=request["text"],
                    output=validate_persistent_output(
                        Path(request["output"]), server.temporary_audio.root
                    ),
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

            case Action.GENERATE_TEMP:
                return generate_temporary(
                    server.lifecycle,
                    server.temporary_audio,
                    request["text"],
                    request["instruct"],
                    request["wait_timeout"],
                )

            case Action.RELEASE_TEMP:
                server.temporary_audio.release(request["artifact_id"])
                return {"success": True}

            case Action.SHUTDOWN:
                server.lifecycle.stop(request.get("instance_id"))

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
        lifecycle: DaemonLifecycle,
        worker: InferenceWorker,
        socket_path: Path,
        temporary_audio: TemporaryAudioStore,
    ) -> None:
        self.lifecycle = lifecycle
        self.queue = lifecycle.queue
        self.worker = worker
        self.temporary_audio = temporary_audio
        self.timeout = 0.1

        super().__init__(str(socket_path), RequestHandler, bind_and_activate=False)


def create_engine() -> SpeechEngine:
    # Keep MLX imports and model initialization out of the IPC control plane.
    from .engine import VoiceEngine

    return VoiceEngine()


def run_daemon(
    engine_factory: Callable[[], SpeechEngine] = create_engine,
    *,
    socket_path: Path = SOCKET_PATH,
    inherited_fd: int | None = None,
    instance_id: str | None = None,
) -> None:
    with DaemonLock(socket_path.parent / "daemon.lock", inherited_fd=inherited_fd):
        cleanup_stale_socket(socket_path)
        temporary_audio = TemporaryAudioStore(temporary_root(socket_path))
        queue = TaskQueue()
        lifecycle = DaemonLifecycle(queue, instance_id)
        worker = InferenceWorker(
            engine_factory, queue, on_failure=lifecycle.fail_worker
        )
        socket_info = None
        worker_started = False
        initialization_reported = False
        worker_exit_reported = False
        next_sweep = monotonic()

        try:
            with VoiceServer(lifecycle, worker, socket_path, temporary_audio) as server:
                server.server_bind()
                socket_info = socket_path.lstat()
                socket_path.chmod(0o600)
                server.server_activate()
                print("Loading Neva's voice...", flush=True)
                worker.start(wait=False)
                worker_started = True

                try:
                    while True:
                        if (
                            worker.initialization_finished and not initialization_reported
                        ):
                            initialization_reported = True
                            lifecycle.finish_initialization(worker.startup_error)
                            if lifecycle.state == DaemonState.READY:
                                print("Neva is ready.", flush=True)

                        if not worker.is_alive:
                            if not worker_exit_reported:
                                worker_exit_reported = True
                                if worker.startup_error is None:
                                    lifecycle.worker_exited()

                            # Startup failures exit as before; runtime failures
                            # retain the control plane until an explicit stop.
                            if lifecycle.state == DaemonState.STOPPING or (
                                lifecycle.state == DaemonState.FAILED
                                and worker.startup_error is not None
                            ):
                                break

                        now = monotonic()
                        if now >= next_sweep:
                            temporary_audio.sweep(now=now)
                            next_sweep = now + TEMP_AUDIO_SWEEP_INTERVAL

                        # Keep control IPC reachable throughout initialization and drain.
                        server.handle_request()
                except KeyboardInterrupt:
                    print("\nStopping Neva...", flush=True)
                    lifecycle.stop()
                finally:
                    if lifecycle.state != DaemonState.FAILED:
                        lifecycle.stop()
                    else:
                        queue.close()
                    worker.stop()
                    worker_started = False

            if worker.startup_error is not None:
                raise RuntimeError(
                    "Inference worker initialization failed."
                ) from worker.startup_error
        finally:
            if worker_started:
                worker.stop()
            try:
                temporary_audio.close()
            finally:
                if socket_info is not None:
                    unlink_owned_socket(socket_path, socket_info)


def main(engine_factory: Callable[[], SpeechEngine] = create_engine) -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket-path", type=Path, default=SOCKET_PATH)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--instance-id")
    args = parser.parse_args()
    run_daemon(
        engine_factory,
        socket_path=args.socket_path,
        inherited_fd=args.lock_fd,
        instance_id=args.instance_id,
    )


if __name__ == "__main__":
    main()
