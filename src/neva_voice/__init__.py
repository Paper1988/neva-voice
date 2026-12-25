import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from .client import VoiceClient
from .service import VoiceService


def speak(args: argparse.Namespace) -> None:
    text = (
        subprocess.check_output(["pbpaste"], text=True)
        if args.clipboard
        else args.text
    )

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    if args.no_play and args.output is None:
        raise ValueError("--no-play requires --output.")

    client = VoiceClient()

    with tempfile.TemporaryDirectory(prefix="neva-") as tmp:
        output = client.generate(
            text=text.strip(),
            output=Path(tmp) / "neva.wav",
            instruct=args.instruct,
        )

        if args.output:
            destination = args.output.expanduser().resolve()

            if destination.suffix.lower() != ".wav":
                raise ValueError("Output must be a WAV file.")

            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output, destination)
            print(f"Audio saved to: {destination}")

        if not args.no_play:
            subprocess.run(
                ["afplay", str(output)],
                check=True,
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

    args = parser.parse_args()
    service = VoiceService()

    try:
        match args.command:
            case "start":
                service.start()
            case "stop":
                service.stop()
            case "status":
                service.status()
            case "speak":
                speak(args)

    except FileNotFoundError:
        parser.exit(
            1,
            "Required file or socket not found. "
            "Check daemon status.\n",
        )

    except Exception as exc:
        parser.exit(1, f"Error: {exc}\n")
