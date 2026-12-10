from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from watch_snagit import SETTLE_NS, process_recording, ready, snapshot, transcript_path, watch


class SnagitWatchTests(unittest.TestCase):
    def test_only_video_files_are_seen(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            video = folder / '2026-12-10_10-43-03.MP4'
            video.touch()
            (folder / 'screenshot.snagx').touch()
            (folder / 'folder.mp4').mkdir()
            self.assertEqual(list(snapshot(folder)), [video])

    def test_recording_must_be_nonempty_old_enough_and_unchanged(self):
        stamp = (300, 10)
        self.assertFalse(ready(stamp, (200, 10), SETTLE_NS + 10))
        self.assertFalse(ready(stamp, stamp, SETTLE_NS + 9))
        self.assertFalse(ready((0, 10), (0, 10), SETTLE_NS + 10))
        self.assertTrue(ready(stamp, stamp, SETTLE_NS + 10))

    def test_watch_skips_existing_files_and_processes_a_new_video_once(self):
        old = Path('old.mp4')
        new = Path('new.mp4')
        baseline = {old: (10, 10)}
        growing = {**baseline, new: (10, 20)}
        stable = {**baseline, new: (20, 30)}
        process = Mock(return_value=new)
        with patch('watch_snagit.snapshot', side_effect=[baseline, growing, stable, stable, stable]), \
                patch('watch_snagit.signature', return_value=stable[new]), \
                patch('watch_snagit.time.time_ns', return_value=SETTLE_NS + 100), \
                patch('watch_snagit.time.sleep', side_effect=[None] * 4 + [KeyboardInterrupt]), \
                patch('builtins.print'):
            with self.assertRaises(KeyboardInterrupt):
                watch(Path('Snagit'), process)
        process.assert_called_once_with(new)

    def test_existing_transcript_does_not_run_cohere_again(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / 'recording.mp4'
            video.touch()
            transcript_path(video).write_text('Existing transcript', encoding='utf-8')
            with patch('watch_snagit.subprocess.run') as run, patch('builtins.print'):
                self.assertEqual(process_recording(video), video)
            run.assert_not_called()

    def test_recording_changed_during_transcription_does_not_publish_result(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / 'recording.mp4'
            video.write_bytes(b'old')

            def run(command, **kwargs):
                Path(command[command.index('--output') + 1]).write_text('Pending', encoding='utf-8')
                video.write_bytes(b'new and longer')

            with patch('watch_snagit.subprocess.run', side_effect=run):
                with self.assertRaisesRegex(RuntimeError, 'Recording changed'):
                    process_recording(video)
            self.assertFalse(transcript_path(video).exists())


if __name__ == '__main__':
    unittest.main()