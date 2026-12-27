import json
import socket
from pathlib import Path
from typing import Any

from .protocol import (
    DEFAULT_WAIT_TIMEOUT,
    MAX_REQUEST_BYTES,
    Action,
    DaemonState,
    ErrorCode,
    ProtocolError,
    is_artifact_id,
    validate_timeout,
)
from .temporary_audio import DIRECTORY_PREFIX, temporary_root

SOCKET_PATH = Path.home() / ".neva-voice" / "daemon.sock"

RESPONSE_TIMEOUT_MARGIN = 5.0


class DaemonOfflineError(ConnectionError):
    """Raised when the daemon cannot be reached."""


class VoiceClient:
    def __init__(self, socket_path: Path = SOCKET_PATH) -> None:
        self.socket_path = socket_path

    def request(
        self,
        action: Action | str,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
        **payload: Any,
    ) -> dict[str, Any]:
        request = {
            "action": action,
            **payload,
        }

        data = (
            json.dumps(
                request,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

        if len(data) > MAX_REQUEST_BYTES:
            raise ProtocolError(
                ErrorCode.REQUEST_TOO_LARGE,
                f"Request exceeds {MAX_REQUEST_BYTES} bytes.",
            )

        with socket.socket(
            socket.AF_UNIX,
            socket.SOCK_STREAM,
        ) as sock:
            sock.settimeout(timeout)

            try:
                sock.connect(str(self.socket_path))
            except (
                FileNotFoundError,
                ConnectionRefusedError,
            ) as exc:
                raise DaemonOfflineError("Cannot connect to Neva.") from exc

            sock.sendall(data)

            with sock.makefile("rb") as reader:
                response_data = reader.readline()

        if not response_data:
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR,
                "Daemon returned an empty response.",
            )

        try:
            response = json.loads(response_data)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR,
                "Daemon returned an invalid JSON response.",
            ) from exc

        if not isinstance(response, dict):
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR,
                "Invalid daemon response.",
            )

        success = response.get("success")

        if not isinstance(success, bool):
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR,
                "Invalid response status.",
            )

        if not success:
            raw_code = response.get(
                "code",
                ErrorCode.INTERNAL_ERROR,
            )

            try:
                code = ErrorCode(raw_code)
            except (ValueError, TypeError):
                code = ErrorCode.INTERNAL_ERROR

            raise ProtocolError(
                code,
                str(
                    response.get(
                        "error",
                        "Unknown daemon error.",
                    )
                ),
            )

        return response

    def ping(self) -> bool:
        try:
            self.request(Action.PING, timeout=1)
            return True
        except OSError:
            return False

    def get_pid(self) -> int | None:
        try:
            response = self.request(
                Action.PING,
                timeout=1,
            )
            return response["pid"]
        except OSError:
            return None

    def lifecycle(self, timeout: float = 1.0) -> dict[str, Any]:
        response = self.request(Action.PING, timeout=timeout)
        try:
            state = DaemonState(response["state"])
            instance_id = response["instance_id"]
            pid = response["pid"]
        except (KeyError, ValueError, TypeError) as exc:
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR, "Invalid daemon lifecycle response."
            ) from exc
        if (
            state == DaemonState.OFFLINE
            or not isinstance(instance_id, str)
            or not instance_id
            or type(pid) is not int
            or pid <= 0
        ):
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR, "Invalid daemon lifecycle response."
            )
        return response

    def shutdown(
        self, instance_id: str | None = None, *, timeout: float = DEFAULT_WAIT_TIMEOUT
    ) -> None:
        self.request(Action.SHUTDOWN, timeout=timeout, instance_id=instance_id)

    def generate(
        self,
        text: str,
        output: Path,
        instruct: str | None = None,
    ) -> Path:
        response = self.request(
            Action.GENERATE,
            timeout=(DEFAULT_WAIT_TIMEOUT + RESPONSE_TIMEOUT_MARGIN),
            text=text,
            output=str(output.expanduser().resolve()),
            instruct=instruct,
        )

        return Path(response["output"])

    def generate_temp(
        self,
        text: str,
        instruct: str | None = None,
        *,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
    ) -> tuple[str, Path]:
        timeout = validate_timeout(timeout)
        response = self.request(
            Action.GENERATE_TEMP,
            timeout=timeout + RESPONSE_TIMEOUT_MARGIN,
            text=text,
            instruct=instruct,
            wait_timeout=timeout,
        )
        artifact_id = response.get("artifact_id")
        output = response.get("output")
        if (
            not isinstance(artifact_id, str)
            or not is_artifact_id(artifact_id)
            or not isinstance(output, str)
        ):
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR, "Invalid temporary audio reply."
            )
        expected = (
            temporary_root(self.socket_path)
            / f"{DIRECTORY_PREFIX}{artifact_id}"
            / "neva.wav"
        ).resolve()
        path = Path(output)
        if not path.is_absolute() or path.resolve() != expected:
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR, "Invalid temporary audio path."
            )
        return artifact_id, path

    def release_temp(self, artifact_id: str) -> None:
        self.request(Action.RELEASE_TEMP, timeout=1.0, artifact_id=artifact_id)

    def status(self, timeout: float = DEFAULT_WAIT_TIMEOUT) -> dict[str, Any]:
        return self.request(Action.STATUS, timeout=timeout)

    def submit(
        self,
        text: str,
        output: Path,
        instruct: str | None = None,
    ) -> dict[str, Any]:
        response = self.request(
            Action.SUBMIT,
            text=text,
            output=str(output.expanduser().resolve()),
            instruct=instruct,
        )

        return response["task"]

    def get(
        self,
        task_id: str,
    ) -> dict[str, Any]:
        response = self.request(
            Action.GET,
            task_id=task_id,
        )

        return response["task"]

    def wait(
        self,
        task_id: str,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
    ) -> dict[str, Any]:
        timeout = validate_timeout(timeout)

        response = self.request(
            Action.WAIT,
            timeout=timeout + RESPONSE_TIMEOUT_MARGIN,
            task_id=task_id,
            wait_timeout=timeout,
        )

        return response["task"]

    def cancel(self, task_id: str) -> bool:
        response = self.request(
            Action.CANCEL,
            task_id=task_id,
        )

        return response["cancelled"]
