import argparse
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


ROOT = Path(__file__).resolve().parent
DEFAULT_FOLDER = Path.home() / 'Desktop' / 'Snagit'
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}
POLL_SECONDS = 5
SETTLE_NS = 10 * 10 ** 9


def signature(source):
    if source.suffix.lower() not in VIDEO_EXTENSIONS:
        return None
    try:
        info = source.stat()
    except FileNotFoundError:
        return None
    if stat.S_ISREG(info.st_mode):
        return info.st_size, info.st_mtime_ns
    return None


def snapshot(folder):
    return {source: stamp for source in folder.iterdir() if (stamp := signature(source)) is not None}


def ready(stamp, previous, now_ns):
    return stamp is not None and stamp == previous and stamp[0] > 0 and now_ns - stamp[1] >= SETTLE_NS


def transcript_path(source):
    return source.with_suffix('.cohere.txt')


def cohere_interpreter():
    environment = os.environ.copy()
    if sys.flags.no_site:
        return [sys.executable, '-S'], environment
    venv = ROOT / '.venv-cohere' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if venv.is_file():
        return [str(venv)], environment
    if local_app_data := environment.get('LOCALAPPDATA'):
        benchmark = Path(local_app_data) / 'VideoTranscriptor' / 'model-benchmark'
        packages = [benchmark / name for name in ('cohere-audio124', 'cohere-cuda124', 'cohere-deps', 'python-deps')]
        cache = benchmark / 'hf-cache'
        if all(path.is_dir() for path in packages) and (cache / 'models--CohereLabs--cohere-transcribe-2.0').is_dir():
            environment['PYTHONPATH'] = os.pathsep.join(map(str, packages))
            environment['HF_HUB_CACHE'] = str(cache)
            return [sys.executable, '-S'], environment
    return [sys.executable], environment


def process_recording(source, *, language='en'):
    transcript = transcript_path(source)
    stamp = signature(source)
    if stamp is None:
        raise RuntimeError(f'Recording is unavailable: {source}')
    if transcript.is_file():
        if transcript.stat().st_mtime_ns < stamp[1]:
            raise RuntimeError(f'Existing transcript is older than the recording; move it aside to regenerate: {transcript}')
    else:
        interpreter, environment = cohere_interpreter()
        with TemporaryDirectory(prefix='.cohere-', dir=source.parent) as directory:
            pending = Path(directory) / transcript.name
            subprocess.run([*interpreter, str(ROOT / 'transcribe_cohere.py'), str(source),
                            '--output', str(pending), '--language', language], env=environment, check=True)
            if signature(source) != stamp:
                raise RuntimeError('Recording changed during transcription; no transcript was saved')
            if transcript.exists():
                raise FileExistsError(transcript)
            pending.rename(transcript)
    print(f'Transcript: {transcript}', flush=True)
    return source


def watch(folder, process):
    handled = snapshot(folder)
    previous = handled
    print(f'Watching {folder} for new or changed videos. Press Ctrl+C to stop.', flush=True)
    while True:
        time.sleep(POLL_SECONDS)
        current = snapshot(folder)
        handled = {source: stamp for source, stamp in handled.items() if source in current}
        now = time.time_ns()
        for source, stamp in sorted(current.items(), key=lambda item: item[1][1]):
            if stamp == handled.get(source) or not ready(stamp, previous.get(source), now):
                continue
            if stamp != signature(source):
                continue
            handled[source] = stamp
            try:
                result = process(source)
                if result != source:
                    handled[result] = stamp
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                print(f'{source.name}: {error}. Retry with --file.', file=sys.stderr, flush=True)
        previous = current


def main():
    parser = argparse.ArgumentParser(description='Transcribe Snagit recordings locally with Cohere on CUDA.')
    parser.add_argument('--folder', type=Path, default=DEFAULT_FOLDER, help='Snagit recording folder')
    parser.add_argument('--language', default='en', help='Recording language (default: en)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--watch', action='store_true', help='Watch for new or changed recordings')
    mode.add_argument('--file', type=Path, help='Transcribe a specific recording instead of the latest')
    args = parser.parse_args()

    def process(source):
        return process_recording(source, language=args.language)

    try:
        if args.watch:
            watch(args.folder, process)
        else:
            source = args.file
            if source is None:
                files = snapshot(args.folder)
                if not files:
                    raise RuntimeError(f'No video files in {args.folder}')
                source = max(files, key=lambda path: files[path][1])
            stamp = signature(source)
            if stamp is None:
                raise RuntimeError(f'Not a supported video file: {source}')
            time.sleep(POLL_SECONDS)
            if not ready(signature(source), stamp, time.time_ns()):
                raise RuntimeError(f'{source.name} is new or still changing; wait for Snagit to finish and retry')
            process(source)
    except KeyboardInterrupt:
        print('\nStopped.')
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Snagit transcription failed: {error}\n')


if __name__ == '__main__':
    main()