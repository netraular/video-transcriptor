from pathlib import Path
import subprocess
import sys


COMMANDS = {"online": "main_online", "local": "main_local", "snagit": "watch_snagit", "cohere": "transcribe_cohere"}


def launch(command, *args):
    root = Path(__file__).resolve().parent
    flags = ["-S"] if sys.flags.no_site else []
    return subprocess.run([sys.executable, *flags, "-m", f"transcriptor.{COMMANDS[command]}", *args], cwd=root).returncode


def main():
    if len(sys.argv) > 1:
        command, *args = sys.argv[1:]
        if command in COMMANDS:
            return launch(command, *args)
        help_requested = command in ("-h", "--help")
        if not help_requested:
            print(f"Unknown mode: {command}", file=sys.stderr)
        print(f"Usage: python main.py [{'|'.join(COMMANDS)}] [options]")
        return 0 if help_requested else 2

    modes = {
        "1": ["online"],
        "2": ["local"],
        "3": ["snagit"],
        "4": ["snagit", "--watch"],
    }
    print("=== Video Transcriptor ===\n")
    print("Select transcription mode:")
    print("  [1] Online  (Groq API - fast, requires API key)")
    print("  [2] Local   (Whisper - runs on your machine, requires GPU recommended)")
    print("  [3] Snagit  (transcribe the latest video on CUDA)")
    print("  [4] Snagit  (watch for new videos and transcribe on CUDA)")
    print()

    while True:
        try:
            choice = input("Enter your choice (1-4): ").strip()
            if choice in modes:
                return launch(*modes[choice])
            print("Invalid choice. Please enter a number from 1 to 4.")
        except (KeyboardInterrupt, EOFError):
            print("\nOperation cancelled by user.")
            return

if __name__ == "__main__":
    sys.exit(main())
