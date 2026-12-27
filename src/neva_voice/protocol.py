import json
import math
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

MAX_REQUEST_BYTES = 64 * 1024
MAX_TEXT_LENGTH = 2000
MAX_INSTRUCT_LENGTH = 1000

MAX_WAIT_TIMEOUT = 300.0
DEFAULT_WAIT_TIMEOUT = 120.0
SOCKET_READ_TIMEOUT = 5.0


class Action(StrEnum):
    PING = "ping"
    STATUS = "status"
    SUBMIT = "submit"
    GET = "get"
    WAIT = "wait"
    CANCEL = "cancel"
    GENERATE = "generate"
    GENERATE_TEMP = "generate_temp"
    RELEASE_TEMP = "release_temp"
    SHUTDOWN = "shutdown"


class DaemonState(StrEnum):
    OFFLINE = "offline"
    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"
    FAILED = "failed"


class ErrorCode(StrEnum):
    INVALID_REQUEST = "INVALID_REQUEST"
    REQUEST_TOO_LARGE = "REQUEST_TOO_LARGE"
    UNKNOWN_ACTION = "UNKNOWN_ACTION"
    TASK_NOT_FOUND = "TASK_NOT_FOUND"
    QUEUE_FULL = "QUEUE_FULL"
    QUEUE_CLOSED = "QUEUE_CLOSED"
    SERVICE_NOT_READY = "SERVICE_NOT_READY"
    INSTANCE_MISMATCH = "INSTANCE_MISMATCH"
    TIMEOUT = "TIMEOUT"
    GENERATION_FAILED = "GENERATION_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ProtocolError(RuntimeError):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
    ) -> None:
        super().__init__(message)
        self.code = code

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": False,
            "code": self.code.value,
            "error": str(self),
        }


def invalid_request(message: str) -> ProtocolError:
    return ProtocolError(
        ErrorCode.INVALID_REQUEST,
        message,
    )


def validate_string(
    value: object,
    field: str,
    *,
    max_length: int | None = None,
) -> str:
    if not isinstance(value, str):
        raise invalid_request(f"'{field}' must be a string.")

    if not value.strip():
        raise invalid_request(f"'{field}' cannot be empty.")

    if max_length is not None and len(value) > max_length:
        raise invalid_request(f"'{field}' exceeds {max_length} characters.")

    return value


def is_artifact_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def validate_timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise invalid_request("'wait_timeout' must be a number.")

    if not 0 < value <= MAX_WAIT_TIMEOUT:
        raise invalid_request(
            f"'wait_timeout' must be between 0 and {MAX_WAIT_TIMEOUT:g} seconds."
        )

    timeout = float(value)

    if not math.isfinite(timeout):
        raise invalid_request("'wait_timeout' must be finite.")

    return timeout


def validate_request(
    request: object,
) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise invalid_request("Request must be a JSON object.")

    raw_action = request.get("action", "generate")

    if not isinstance(raw_action, str):
        raise invalid_request("'action' must be a string.")

    try:
        action = Action(raw_action)
    except ValueError as exc:
        raise ProtocolError(
            ErrorCode.UNKNOWN_ACTION,
            f"Unknown action: {raw_action}",
        ) from exc

    validated: dict[str, Any] = {
        "action": action.value,
    }

    match action:
        case Action.SUBMIT | Action.GENERATE | Action.GENERATE_TEMP:
            validated["text"] = validate_string(
                request.get("text"),
                "text",
                max_length=MAX_TEXT_LENGTH,
            )

            if action == Action.GENERATE_TEMP:
                validated["wait_timeout"] = validate_timeout(
                    request.get("wait_timeout", DEFAULT_WAIT_TIMEOUT)
                )
            else:
                output = validate_string(
                    request.get("output"),
                    "output",
                )

                if "\x00" in output:
                    raise invalid_request("'output' contains a null character.")

                if Path(output).suffix.lower() != ".wav":
                    raise invalid_request("Output must be a WAV file.")

                validated["output"] = output

            instruct = request.get("instruct")

            if instruct is not None:
                instruct = validate_string(
                    instruct,
                    "instruct",
                    max_length=MAX_INSTRUCT_LENGTH,
                )

            validated["instruct"] = instruct

        case Action.RELEASE_TEMP:
            artifact_id = request.get("artifact_id")
            if not is_artifact_id(artifact_id):
                raise invalid_request("'artifact_id' must be a valid artifact ID.")
            validated["artifact_id"] = artifact_id

        case Action.SHUTDOWN:
            instance_id = request.get("instance_id")
            if instance_id is not None:
                validated["instance_id"] = validate_string(instance_id, "instance_id")

        case Action.GET | Action.WAIT | Action.CANCEL:
            validated["task_id"] = validate_string(
                request.get("task_id"),
                "task_id",
            )

            if action == Action.WAIT:
                validated["wait_timeout"] = validate_timeout(
                    request.get(
                        "wait_timeout",
                        DEFAULT_WAIT_TIMEOUT,
                    )
                )

    return validated


def decode_request(
    data: bytes,
) -> dict[str, Any]:
    if len(data) > MAX_REQUEST_BYTES:
        raise ProtocolError(
            ErrorCode.REQUEST_TOO_LARGE,
            f"Request exceeds {MAX_REQUEST_BYTES} bytes.",
        )

    if not data.endswith(b"\n"):
        raise invalid_request("Request must end with a newline.")

    try:
        request = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise invalid_request("Invalid JSON request.") from exc

    return validate_request(request)
