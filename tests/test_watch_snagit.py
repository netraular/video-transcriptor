from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from transcriptor import watch_snagit
from transcriptor.watch_snagit import SETTLE_NS, generate_title, process_recording, ready, snapshot, transcript_path, watch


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
        with patch.object(watch_snagit, 'snapshot', side_effect=[baseline, growing, stable, stable, stable]), \
            patch.object(watch_snagit, 'signature', return_value=stable[new]), \
            patch.object(watch_snagit.time, 'time_ns', return_value=SETTLE_NS + 100), \
            patch.object(watch_snagit.time, 'sleep', side_effect=[None] * 4 + [KeyboardInterrupt]), \
                patch('builtins.print'):
            with self.assertRaises(KeyboardInterrupt):
                watch(Path('Snagit'), process)
        process.assert_called_once_with(new)

    def test_existing_transcript_does_not_run_cohere_again(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / 'recording.mp4'
            video.touch()
            transcript_path(video).write_text('Existing transcript', encoding='utf-8')
            with patch.object(watch_snagit.subprocess, 'run') as run, patch('builtins.print'):
                self.assertEqual(process_recording(video), video)
            run.assert_not_called()

    def test_recording_changed_during_transcription_does_not_publish_result(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / 'recording.mp4'
            video.write_bytes(b'old')

            def run(command, **kwargs):
                Path(command[command.index('--output') + 1]).write_text('Pending', encoding='utf-8')
                video.write_bytes(b'new and longer')

            with patch.object(watch_snagit.subprocess, 'run', side_effect=run):
                with self.assertRaisesRegex(RuntimeError, 'Recording changed'):
                    process_recording(video)
            self.assertFalse(transcript_path(video).exists())

    def test_ollama_title_is_cleaned_and_model_is_unloaded(self):
        transcript = Mock()
        transcript.read_text.return_value = 'Recorded discussion about Chrome.'
        result = {'response': '{"title":"Chrome/Browser: rollout?"}'}
        with patch.object(watch_snagit, 'ollama_request', side_effect=[{}, result]) as request:
            self.assertEqual(generate_title(transcript, 'qwen3.5:4b'), 'Chrome Browser rollout')
        route, payload = request.call_args.args
        self.assertEqual(route, '/api/generate')
        self.assertEqual(payload['keep_alive'], 0)

    def test_titling_moves_pair_with_original_timestamp_and_skips_manual_names(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / '2026-12-10_10-43-03.mp4'
            video.write_bytes(b'video')
            modified = video.stat().st_mtime_ns
            transcript_path(video).write_text('Meeting transcript', encoding='utf-8')
            with patch.object(watch_snagit, 'generate_title', return_value='Chrome rollout notes') as title, patch('builtins.print'):
                target = process_recording(video, title_model='local-model')
                self.assertEqual(process_recording(target, title_model='local-model'), target)
            self.assertEqual(target.name, '2026-12-10_10-43-03 - Chrome rollout notes.mp4')
            self.assertEqual(target.stat().st_mtime_ns, modified)
            self.assertEqual(target.read_bytes(), b'video')
            self.assertEqual(transcript_path(target).read_text(encoding='utf-8'), 'Meeting transcript')
            self.assertFalse(video.exists())
            self.assertFalse(transcript_path(video).exists())
            title.assert_called_once()

    def test_title_collision_keeps_original_recording_and_transcript(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / '2026-12-10_10-43-03.mp4'
            video.touch()
            transcript_path(video).write_text('Meeting transcript', encoding='utf-8')
            other = video.with_stem(f'{video.stem} - Chrome rollout notes')
            other.write_bytes(b'other video')
            with patch.object(watch_snagit, 'generate_title', return_value='Chrome rollout notes'), patch('builtins.print'):
                with self.assertRaisesRegex(RuntimeError, 'already in use'):
                    process_recording(video, title_model='local-model')
            self.assertTrue(video.exists())
            self.assertTrue(transcript_path(video).exists())
            self.assertEqual(other.read_bytes(), b'other video')

    def test_locked_video_restores_the_original_transcript_name(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / '2026-12-10_10-43-03.mp4'
            video.touch()
            transcript = transcript_path(video)
            transcript.write_text('Meeting transcript', encoding='utf-8')
            rename = Path.rename

            def deny_video_rename(source, target):
                if source == video:
                    raise PermissionError('Video is locked')
                return rename(source, target)

            with patch.object(watch_snagit, 'generate_title', return_value='Chrome rollout'), \
                    patch.object(Path, 'rename', deny_video_rename), patch('builtins.print'):
                with self.assertRaisesRegex(PermissionError, 'Video is locked'):
                    process_recording(video, title_model='local-model')
            self.assertCountEqual(video.parent.iterdir(), [video, transcript])


if __name__ == '__main__':
    unittest.main()