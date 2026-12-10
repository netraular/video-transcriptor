import os
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from transcriptor import watch_snagit
from transcriptor.watch_snagit import RETRY_SECONDS, SETTLE_NS, generate_title, process_recording, ready, snapshot, transcript_path, watch


class SnagitWatchTests(unittest.TestCase):
    def write_transcript(self, video, text='Meeting transcript'):
        transcript = transcript_path(video)
        transcript.parent.mkdir(parents=True, exist_ok=True)
        transcript.write_text(text, encoding='utf-8')
        return transcript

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

    def test_automatic_watch_catches_up_and_retries_after_a_cooldown(self):
        old = Path('old.mp4')
        copied_while_away = Path('copied.mp4')
        files = {old: (10, 10, 10), copied_while_away: (20, 10, 30)}
        process = Mock(side_effect=[RuntimeError('GPU busy'), copied_while_away])
        with patch.object(watch_snagit, 'snapshot', return_value=files), \
                patch.object(watch_snagit, 'signature', return_value=files[copied_while_away]), \
                patch.object(watch_snagit.time, 'time_ns', return_value=SETTLE_NS + 100), \
                patch.object(watch_snagit.time, 'monotonic', side_effect=[0, RETRY_SECONDS - 1, RETRY_SECONDS]), \
                patch.object(watch_snagit.time, 'sleep', side_effect=[None] * 4 + [KeyboardInterrupt]), \
                patch('builtins.print'):
            with self.assertRaises(KeyboardInterrupt):
                watch(Path('Snagit'), process, since_ns=20)
        self.assertEqual([call.args[0] for call in process.call_args_list], [copied_while_away, copied_while_away])

    def test_automatic_watch_sorts_captures_and_moves_completed_transcripts(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            old = folder / 'old.mp4'
            old.write_bytes(b'old video')
            screenshot = folder / 'capture.SNAGX'
            screenshot.write_bytes(b'screenshot')
            legacy = folder / 'Transcripts' / 'old.cohere.txt'
            legacy.parent.mkdir()
            legacy.write_text('Completed transcript', encoding='utf-8')
            cutoff = time.time_ns() + 10 ** 9
            new = folder / 'new.mp4'
            new.write_bytes(b'new video')
            os.utime(new, ns=(cutoff + 1, cutoff + 1))
            moved = folder / 'Videos' / new.name

            with patch.object(watch_snagit.time, 'time_ns', return_value=cutoff + SETTLE_NS + 100), \
                    patch.object(watch_snagit.time, 'sleep', side_effect=[None, None, KeyboardInterrupt]), \
                    patch('builtins.print'):
                process = Mock(return_value=moved)
                with self.assertRaises(KeyboardInterrupt):
                    watch(folder, process, since_ns=cutoff, organize=True)

            process.assert_called_once_with(moved)
            self.assertEqual(moved.read_bytes(), b'new video')
            self.assertEqual((folder / 'Videos' / old.name).read_bytes(), b'old video')
            self.assertEqual((folder / 'Screenshots' / screenshot.name).read_bytes(), b'screenshot')
            self.assertFalse(old.exists() or new.exists() or screenshot.exists() or legacy.exists())
            saved = folder / 'Videos' / 'Transcripts' / legacy.name
            self.assertEqual(saved.read_text(encoding='utf-8'), 'Completed transcript')

    def test_capture_collision_leaves_both_files_intact(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            video = folder / 'recording.mp4'
            video.write_bytes(b'new recording')
            target = folder / 'Videos' / video.name
            target.parent.mkdir()
            target.write_bytes(b'original recording')

            with self.assertRaises(FileExistsError):
                watch_snagit.move_capture(video)

            self.assertEqual(video.read_bytes(), b'new recording')
            self.assertEqual(target.read_bytes(), b'original recording')

    def test_restart_recovers_old_backlog_and_ignores_partial_output(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / watch_snagit.BACKFILL_MARKER).touch()
            videos = folder / 'Videos'
            videos.mkdir()
            complete = videos / 'complete.mp4'
            interrupted = videos / 'interrupted.mp4'
            complete.write_bytes(b'old video')
            interrupted.write_bytes(b'old video')
            existing = self.write_transcript(complete, 'Completed before shutdown')
            destination = self.write_transcript(interrupted, '')
            orphan = destination.parent / '.cohere-interrupted' / destination.name
            orphan.parent.mkdir()
            orphan.write_text('Incomplete output from before shutdown', encoding='utf-8')
            cutoff = time.time_ns() + 10 ** 9

            def transcribe(command, **kwargs):
                self.assertIn(str(interrupted), command)
                Path(command[command.index('--output') + 1]).write_text('Fresh complete transcript', encoding='utf-8')

            with patch.object(watch_snagit.time, 'time_ns', return_value=cutoff + SETTLE_NS + 100), \
                    patch.object(watch_snagit.time, 'sleep', side_effect=[None, KeyboardInterrupt]), \
                    patch.object(watch_snagit.subprocess, 'run', side_effect=transcribe) as run, \
                    patch('builtins.print'):
                with self.assertRaises(KeyboardInterrupt):
                    watch(folder, process_recording, since_ns=cutoff, organize=True)

            run.assert_called_once()
            self.assertEqual(existing.read_text(encoding='utf-8'), 'Completed before shutdown')
            self.assertEqual(destination.read_text(encoding='utf-8'), 'Fresh complete transcript')

    def test_failed_transcription_never_publishes_partial_text(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / 'recording.mp4'
            video.write_bytes(b'video')

            def interrupted(command, **kwargs):
                Path(command[command.index('--output') + 1]).write_text('Partial text', encoding='utf-8')
                raise CalledProcessError(1, command)

            with patch.object(watch_snagit.subprocess, 'run', side_effect=interrupted):
                with self.assertRaises(CalledProcessError):
                    process_recording(video)

            self.assertFalse(transcript_path(video).exists())

    def test_existing_transcript_does_not_run_cohere_again(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / 'recording.mp4'
            video.touch()
            self.write_transcript(video, 'Existing transcript')
            with patch.object(watch_snagit.subprocess, 'run') as run, patch('builtins.print'):
                self.assertEqual(process_recording(video), video)
            run.assert_not_called()

    def test_legacy_transcript_is_copied_to_subfolder_without_transcribing(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / 'recording.mp4'
            video.touch()
            legacy = video.with_suffix('.cohere.txt')
            legacy.write_text('Existing transcript', encoding='utf-8')
            with patch.object(watch_snagit.subprocess, 'run') as run, patch('builtins.print'):
                self.assertEqual(process_recording(video), video)
            run.assert_not_called()
            saved = video.parent / 'Videos' / 'Transcripts' / 'recording.cohere.txt'
            self.assertEqual(saved.read_text(encoding='utf-8'), 'Existing transcript')
            self.assertTrue(legacy.is_file())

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
            self.write_transcript(video)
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
            self.write_transcript(video)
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
            transcript = self.write_transcript(video)
            rename = Path.rename

            def deny_video_rename(source, target):
                if source == video:
                    raise PermissionError('Video is locked')
                return rename(source, target)

            with patch.object(watch_snagit, 'generate_title', return_value='Chrome rollout'), \
                    patch.object(Path, 'rename', deny_video_rename), patch('builtins.print'):
                with self.assertRaisesRegex(PermissionError, 'Video is locked'):
                    process_recording(video, title_model='local-model')
            self.assertCountEqual(video.parent.iterdir(), [video, transcript.parent.parent])
            self.assertEqual(list(transcript.parent.iterdir()), [transcript])


if __name__ == '__main__':
    unittest.main()