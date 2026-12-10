from pathlib import Path
import subprocess
import sys

def main():
    root = Path(__file__).resolve().parent
    modes = {
        "1": ["main_online.py"],
        "2": ["main_local.py"],
        "3": ["watch_snagit.py"],
        "4": ["watch_snagit.py", "--watch"],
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
                script, *args = modes[choice]
                flags = ["-S"] if sys.flags.no_site else []
                return subprocess.run([sys.executable, *flags, str(root / script), *args], cwd=root).returncode
            print("Invalid choice. Please enter a number from 1 to 4.")
        except (KeyboardInterrupt, EOFError):
            print("\nOperation cancelled by user.")
            return

if __name__ == "__main__":
    sys.exit(main())
