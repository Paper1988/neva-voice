import argparse
import json
import shutil
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path

from .client import DaemonOfflineError, VoiceClient
from .protocol import (
    DEFAULT_WAIT_TIMEOUT,
    ErrorCode,
    ProtocolError,
)
from .service import VoiceService
from .temporary_audio import temporary_root, validate_persistent_output


def read_text(args: argparse.Namespace) -> str:
    text = (
        subprocess.check_output(["pbpaste"], text=True) if args.clipboard else args.text
    )

    if not text or not text.strip():
        raise ProtocolError(
            ErrorCode.INVALID_REQUEST,
            "Text cannot be empty.",
        )

    return text.strip()


def validate_output(output: Path) -> Path:
    destination = output.expanduser().resolve()

    if destination.suffix.lower() != ".wav":
        raise ProtocolError(
            ErrorCode.INVALID_REQUEST,
            "Output must be a WAV file.",
        )

    return destination


def speak(args: argparse.Namespace) -> None:
    text = read_text(args)

    if args.no_play and args.output is None:
        raise ProtocolError(
            ErrorCode.INVALID_REQUEST,
            "--no-play requires --output.",
        )

    destination = validate_output(args.output) if args.output is not None else None

    client = VoiceClient()

    if destination is not None:
        destination = validate_persistent_output(
            destination, temporary_root(client.socket_path)
        )

    with tempfile.TemporaryDirectory(prefix="neva-") as tmp:
        artifact_id, source = client.generate_temp(text=text, instruct=args.instruct)
        output = Path(tmp) / "neva.wav"
        try:
            # Once opened, the descriptor remains readable even if the daemon
            # cleans up its pathname on shutdown or expiry (POSIX).
            with source.open("rb") as reader, output.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
        finally:
            # The daemon's TTL or next startup is the cleanup fallback.
            with suppress(OSError, ProtocolError):
                client.release_temp(artifact_id)

        if destination is not None:
            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copyfile(output, destination)

            print(f"Audio saved to: {destination}")

        if not args.no_play:
            subprocess.run(
                ["afplay", str(output)],
                check=True,
            )


def handle_task(args: argparse.Namespace) -> None:
    client = VoiceClient()

    match args.command:
        case "submit":
            result = client.submit(
                text=read_text(args),
                output=validate_output(args.output),
                instruct=args.instruct,
            )

        case "get":
            result = client.get(args.task_id)

        case "wait":
            result = client.wait(
                args.task_id,
                timeout=args.timeout,
            )

        case "cancel":
            result = {
                "task_id": args.task_id,
                "cancelled": client.cancel(args.task_id),
            }

        case _:
            raise ValueError("Unknown task command.")

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="neva-voice",
        description="Neva's local Japanese voice service.",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    commands.add_parser("start", help="Start the daemon")
    commands.add_parser("stop", help="Stop the daemon")
    commands.add_parser("restart", help="Restart the daemon")
    commands.add_parser("status", help="Check daemon status")

    speak_parser = commands.add_parser(
        "speak",
        help="Generate and play speech",
    )

    source = speak_parser.add_mutually_exclusive_group(
        required=True,
    )

    source.add_argument("text", nargs="?")
    source.add_argument("--clipboard", action="store_true")

    speak_parser.add_argument("--instruct")
    speak_parser.add_argument("--output", "-o", type=Path)
    speak_parser.add_argument("--no-play", action="store_true")

    submit_parser = commands.add_parser(
        "submit",
        help="Submit an asynchronous generation task",
    )

    source = submit_parser.add_mutually_exclusive_group(
        required=True,
    )

    source.add_argument("text", nargs="?")
    source.add_argument("--clipboard", action="store_true")

    submit_parser.add_argument("--instruct")

    submit_parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
    )

    get_parser = commands.add_parser(
        "get",
        help="Get task information",
    )
    get_parser.add_argument("task_id")

    wait_parser = commands.add_parser(
        "wait",
        help="Wait for a task to finish",
    )
    wait_parser.add_argument("task_id")

    wait_parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_WAIT_TIMEOUT,
    )

    cancel_parser = commands.add_parser(
        "cancel",
        help="Cancel a pending task",
    )
    cancel_parser.add_argument("task_id")

    args = parser.parse_args()
    service = VoiceService()

    try:
        match args.command:
            case "start":
                service.start()

            case "stop":
                service.stop()

            case "restart":
                service.restart()

            case "status":
                service.status()

            case "speak":
                speak(args)

            case "submit" | "get" | "wait" | "cancel":
                handle_task(args)

    except KeyboardInterrupt:
        parser.exit(130, "\nInterrupted.\n")

    except DaemonOfflineError:
        parser.exit(
            1,
            "Cannot connect to Neva. Run 'neva-voice start' or check daemon status.\n",
        )

    except ProtocolError as exc:
        parser.exit(
            1,
            f"Error [{exc.code.value}]: {exc}\n",
        )

    except TimeoutError as exc:
        parser.exit(
            1,
            f"Error [TIMEOUT]: {exc or 'Operation timed out.'}\n",
        )

    except subprocess.CalledProcessError as exc:
        parser.exit(
            1,
            f"Error: External command failed: {exc}\n",
        )

    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
