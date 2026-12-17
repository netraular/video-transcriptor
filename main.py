from pathlib import Path
import subprocess
import sys


COMMANDS = {"online": "main_online", "local": "main_local", "snagit": "watch_snagit", "cohere": "transcribe_cohere"}
LINUX_COMMANDS = {"tts": "tts/generate.py", "course": "tts/generate-course.py", "qwen4": "transcriptor/qwen4.py"}
PATH_OPTIONS = {"--text-file", "--reference", "--output", "--source", "--file"}


def linux_args(args):
    converted = []
    for index, arg in enumerate(args):
        option, separator, value = arg.partition("=")
        if index and args[index - 1] in PATH_OPTIONS:
            value, option, separator = arg, "", ""
        elif option not in PATH_OPTIONS or not separator:
            converted.append(arg)
            continue
        path = Path(value)
        if path.drive and path.is_absolute():
            value = subprocess.check_output(["wsl.exe", "-d", "Ubuntu", "--exec", "wslpath", "-u", value],
                                            encoding="utf-8").strip()
        else:
            value = path.as_posix()
        converted.append(option + separator + value)
    return converted


def launch(command, *args):
    root = Path(__file__).resolve().parent
    if command in LINUX_COMMANDS:
        if sys.platform == "win32":
            return subprocess.run(["wsl.exe", "-d", "Ubuntu", "--cd", str(root), "--exec", "python3",
                                   "main.py", command, *linux_args(args)], cwd=root).returncode
        python = Path(sys.executable)
        if command != "qwen4":
            from tts.runtime import HOME
            python = HOME / ".venv/bin/python"
            if not python.is_file():
                print("Ming runtime missing. See tts/README.md for setup.", file=sys.stderr)
                return 1
        return subprocess.run([python, LINUX_COMMANDS[command], *args], cwd=root).returncode
    flags = ["-S"] if sys.flags.no_site else []
    return subprocess.run([sys.executable, *flags, "-m", f"transcriptor.{COMMANDS[command]}", *args], cwd=root).returncode


def main():
    if len(sys.argv) > 1:
        command, *args = sys.argv[1:]
        if command in COMMANDS or command in LINUX_COMMANDS:
            return launch(command, *args)
        help_requested = command in ("-h", "--help")
        if not help_requested:
            print(f"Unknown mode: {command}", file=sys.stderr)
        print(f"Usage: python main.py [{'|'.join([*COMMANDS, *LINUX_COMMANDS])}] [options]")
        return 0 if help_requested else 2

    modes = {
        "1": ["online"],
        "2": ["local"],
        "3": ["snagit"],
        "4": ["snagit", "--watch"],
    }
    print("=== Video Transcriptor ===\n")
    print("Select mode:")
    print("  [1] Online  (Groq API - fast, requires API key)")
    print("  [2] Local   (Whisper - runs on your machine, requires GPU recommended)")
    print("  [3] Snagit  (transcribe the latest video on CUDA)")
    print("  [4] Snagit  (watch for new videos and transcribe on CUDA)")
    print("  [5] Ming    (Spanish text to WAV)")
    print("  [6] Qwen4   (title and summary from a transcript)")
    print("  [7] Course  (resume the saved Ming course)")
    print()

    while True:
        try:
            choice = input("Enter your choice (1-7): ").strip()
            if choice in modes:
                return launch(*modes[choice])
            if choice == "5":
                text = input("Spanish text: ").strip()
                output = input("Output WAV path: ").strip().strip('"')
                if text and output:
                    return launch("tts", "--text", text, "--output", output)
                continue
            if choice == "6":
                transcript = input("Transcript path: ").strip().strip('"')
                if transcript:
                    return launch("qwen4", "--file", transcript, "--summary")
                continue
            if choice == "7":
                return launch("course")
            print("Invalid choice. Please enter a number from 1 to 7.")
        except (KeyboardInterrupt, EOFError):
            print("\nOperation cancelled by user.")
            return

if __name__ == "__main__":
    sys.exit(main())
