from pathlib import Path


HOME = Path.home() / '.local' / 'share' / 'video-transcriptor' / 'tts'
ENGINE = HOME / 'Ming-3.0-tts'
MODEL = HOME / 'models' / 'Ming-3.0-tts-0.5B'
OUTPUT = Path(__file__).resolve().parents[1] / 'output' / 'tts'