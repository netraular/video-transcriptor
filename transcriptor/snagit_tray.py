import os
from pathlib import Path
import subprocess
import sys
import traceback


def show_icon(folder, log):
    import pystray
    from PIL import Image, ImageDraw

    image = Image.new('RGBA', (64, 64))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 63, 63), radius=15, fill='#00675f')
    draw.rounded_rectangle((24, 8, 40, 37), radius=8, fill='white')
    draw.arc((16, 13, 48, 45), 0, 180, fill='white', width=4)
    draw.line((32, 44, 32, 54), fill='white', width=4)
    draw.line((22, 54, 42, 54), fill='white', width=4)
    menu = pystray.Menu(
        pystray.MenuItem('Abrir Snagit', lambda: os.startfile(folder), default=True),
        pystray.MenuItem('Ver registro', lambda: os.startfile(log)),
    )
    icon = pystray.Icon('VideoTranscriptor', image, 'Video Transcriptor - Snagit', menu)
    icon.run_detached()
    return icon


def main():
    log = Path(os.environ['LOCALAPPDATA']) / 'VideoTranscriptor' / 'snagit-tray.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8', buffering=1) as output:
        sys.stdout = sys.stderr = output
        try:
            folder = sys.argv[sys.argv.index('--folder') + 1]
            python = Path(sys.executable).with_name('python.exe')
            command = [python, '-u', '-m', 'transcriptor.watch_snagit', *sys.argv[1:]]
            environment = dict(os.environ, PYTHONIOENCODING='utf-8')
            environment.pop('SNAGIT_TITLE_MODEL', None)
            with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                  stderr=subprocess.STDOUT, env=environment,
                                  creationflags=subprocess.CREATE_NO_WINDOW) as worker:
                icon = None
                try:
                    icon = show_icon(folder, log)
                except Exception:
                    traceback.print_exc()
                result = worker.wait()
                if icon:
                    icon.stop()
                return result
        except Exception:
            traceback.print_exc()
            return 1


if __name__ == '__main__':
    sys.exit(main())