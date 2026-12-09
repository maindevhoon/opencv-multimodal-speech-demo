"""Send a spoken command prediction to a local Unreal OSC server."""

import argparse
from pathlib import Path

from pythonosc.udp_client import SimpleUDPClient


COMMANDS = ("wave", "nod", "turn")
OSC_ADDRESS = "/speech/command"
OSC_HOST = "127.0.0.1"
OSC_PORT = 9000


def send_command(command: str, port: int = OSC_PORT) -> None:
    if command not in COMMANDS:
        raise ValueError(f"Unknown command {command!r}. Use {', '.join(COMMANDS)}.")
    if not 1 <= port <= 65535:
        raise ValueError("OSC port must be between 1 and 65535.")
    with SimpleUDPClient(OSC_HOST, port) as client:
        client.send_message(OSC_ADDRESS, command)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--command", choices=COMMANDS, help="Send a manual test command.")
    source.add_argument("--manifest", type=Path, help="Train from this command manifest.")
    parser.add_argument("--audio", type=Path, help="WAV file for one utterance.")
    parser.add_argument("--crops", type=Path, help="OpenCV mouth crop directory for the same utterance.")
    parser.add_argument("--port", type=int, default=OSC_PORT, help=f"Local Unreal port (default: {OSC_PORT}).")
    args = parser.parse_args()

    if args.manifest and args.audio is None:
        parser.error("--manifest requires --audio")
    if args.command and (args.audio or args.crops):
        parser.error("--audio and --crops require --manifest")

    try:
        command = args.command
        if args.manifest:
            from speech_demo.benchmark import CommandRecognizer

            recognizer = CommandRecognizer.from_manifest(args.manifest)
            mode = "av" if args.crops is not None else "audio"
            command = recognizer.predict(args.audio, args.crops, mode=mode)

        send_command(command, args.port)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Sent {command!r} to {OSC_HOST}:{args.port}{OSC_ADDRESS}")


if __name__ == "__main__":
    main()
