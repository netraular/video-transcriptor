from contextlib import nullcontext, redirect_stderr
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from transcriptor.audio_chunks import SAMPLE_RATE, plan_chunks
from transcriptor.transcribe_cohere import DEFAULT_CUDA_BUDGET_MIB, Transcript, stitch_transcript, transcribe


class ChunkPlanningTests(unittest.TestCase):
    def test_pause_near_limit_avoids_overlap(self):
        audio = np.full(30 * SAMPLE_RATE, 0.1, dtype=np.float32)
        audio[22 * SAMPLE_RATE:23 * SAMPLE_RATE] = 0

        first, second = plan_chunks(audio)

        self.assertEqual(first.end, 22 * SAMPLE_RATE + SAMPLE_RATE // 2)
        self.assertEqual(first.end, first.keep_end)
        self.assertEqual(first.end, second.start)

    def test_continuous_speech_overlaps_with_no_gap_in_output_ownership(self):
        audio = np.full(80 * SAMPLE_RATE, 0.1, dtype=np.float32)
        chunks = list(plan_chunks(audio))

        self.assertEqual(chunks[0].keep_start, 0)
        self.assertEqual(chunks[-1].keep_end, len(audio))
        for chunk in chunks:
            self.assertLessEqual(chunk.end - chunk.start, 24 * SAMPLE_RATE)
            self.assertTrue(chunk.start <= chunk.keep_start < chunk.keep_end <= chunk.end)
        for left, right in zip(chunks, chunks[1:]):
            self.assertEqual(left.end - right.start, SAMPLE_RATE * 3 // 2)
            self.assertEqual(left.keep_end, right.keep_start)

    def test_empty_and_short_audio_need_no_cuts(self):
        self.assertEqual(list(plan_chunks(np.empty(0))), [])
        (chunk,) = plan_chunks(np.zeros(24 * SAMPLE_RATE))
        self.assertEqual(chunk.start, chunk.keep_start)
        self.assertEqual(chunk.end, chunk.keep_end)


class TranscriptStitchingTests(unittest.TestCase):
    def setUp(self):
        self.chunks = list(plan_chunks(np.full(30 * SAMPLE_RATE, 0.1, dtype=np.float32)))

    def test_overlap_keeps_one_copy_of_a_word_spanning_the_cut(self):
        left = Transcript('We deploy today', (('We', (22.8, 23.0)), ('deploy', (23.0, 23.4)), ('today', (23.5, 23.8))))
        right = Transcript('We deploy today today.', (('We', (.3, .5)), ('deploy', (.5, .9)),
                                                       ('today', (1.0, 1.3)), ('today.', (2.0, 2.3))))

        self.assertEqual(stitch_transcript(self.chunks, [left, right]), 'We deploy\n\ntoday today.')

    def test_word_centered_on_boundary_belongs_to_the_right_chunk(self):
        left = Transcript('boundary', (('boundary', (23.0, 23.5)),))
        right = Transcript('boundary', (('boundary', (.5, 1.0)),))

        self.assertEqual(stitch_transcript(self.chunks, [left, right]), 'boundary')

    def test_missing_alignment_preserves_both_versions(self):
        left = Transcript('first boundary', (('first', (22.5, 23.0)), ('boundary', (23.5, 23.8))))

        self.assertEqual(stitch_transcript(self.chunks, [left, Transcript('boundary last')]),
                         'first boundary\n\nboundary last')

    def test_small_timestamp_disagreement_neither_duplicates_nor_drops_word(self):
        for left_time, right_time in ((23.2, .8), (23.35, .7)):
            with self.subTest(left_time=left_time, right_time=right_time):
                left = Transcript('boundary', (('boundary', (left_time, left_time)),))
                right = Transcript('boundary', (('boundary', (right_time, right_time)),))

                self.assertEqual(stitch_transcript(self.chunks, [left, right]), 'boundary')


class CohereDriverTests(unittest.TestCase):
    def test_overlap_requests_word_timestamps_and_reserves_headroom(self):
        audio = np.full(30 * SAMPLE_RATE, 0.1, dtype=np.float32)
        mib = 1024 ** 2
        cuda = Mock()
        cuda.mem_get_info.return_value = (4800 * mib, 6141 * mib)
        torch = SimpleNamespace(cuda=cuda, bfloat16=object(), inference_mode=nullcontext)
        torchaudio = SimpleNamespace(functional=SimpleNamespace(forced_align=object()))
        processor = Mock()
        processor.apply_transcription_request.return_value.to.return_value = {'attention_mask': object()}
        processor.decode.side_effect = [['first boundary'], ['boundary last']]
        processor.align_word_timestamps.side_effect = [
            {'chunks': [{'text': 'first', 'timestamp': (22.8, 23.0)},
                        {'text': 'boundary', 'timestamp': (23.0, 23.4)}], 'unaligned_words': [], 'alignment_error': None},
            {'chunks': [{'text': 'boundary', 'timestamp': (.5, .9)},
                        {'text': 'last', 'timestamp': (1.1, 1.2)}], 'unaligned_words': [], 'alignment_error': None},
        ]
        model = Mock()
        model.parameters.return_value = [SimpleNamespace(device=SimpleNamespace(type='cuda'))]
        transformers = SimpleNamespace(
            AutoProcessor=Mock(from_pretrained=Mock(return_value=processor)),
            AutoModelForSpeechSeq2Seq=Mock(from_pretrained=Mock(return_value=model)),
        )

        with patch.dict('sys.modules', torch=torch, torchaudio=torchaudio, transformers=transformers):
            with redirect_stderr(io.StringIO()):
                text = transcribe(audio, 'cached-model', 'en', 4550)

        self.assertEqual(text, 'first boundary\n\nlast')
        cuda.set_per_process_memory_fraction.assert_called_once_with(4450 / 6141, device=0)
        self.assertEqual(model.generate.call_count, 2)
        self.assertTrue(all(call.kwargs['return_word_timestamp_logits'] for call in model.generate.call_args_list))

    def test_inference_oom_retries_with_shorter_chunks_at_same_budget(self):
        class CudaOutOfMemory(RuntimeError):
            pass

        audio = np.full(40 * SAMPLE_RATE, 0.1, dtype=np.float32)
        mib = 1024 ** 2
        cuda = Mock(OutOfMemoryError=CudaOutOfMemory)
        cuda.mem_get_info.return_value = (5075 * mib, 6141 * mib)
        torch = SimpleNamespace(cuda=cuda, bfloat16=object())
        torchaudio = SimpleNamespace(functional=SimpleNamespace(forced_align=object()))
        model = Mock()
        model.parameters.return_value = [SimpleNamespace(device=SimpleNamespace(type='cuda'))]
        transformers = SimpleNamespace(
            AutoProcessor=Mock(), AutoModelForSpeechSeq2Seq=Mock(from_pretrained=Mock(return_value=model)),
        )

        with patch.dict('sys.modules', torch=torch, torchaudio=torchaudio, transformers=transformers):
            with patch('transcriptor.transcribe_cohere.transcribe_chunks', side_effect=[CudaOutOfMemory(), 'recovered']) as run:
                with redirect_stderr(io.StringIO()):
                    text = transcribe(audio, 'cached-model', 'en', DEFAULT_CUDA_BUDGET_MIB)

        self.assertEqual(text, 'recovered')
        first, retry = (list(call.args[1]) for call in run.call_args_list)
        self.assertEqual(first[0].end, 24 * SAMPLE_RATE)
        self.assertEqual(retry[0].end, 16 * SAMPLE_RATE)
        self.assertEqual(retry[-1].keep_end, len(audio))
        cuda.empty_cache.assert_called_once_with()
        cuda.set_per_process_memory_fraction.assert_called_once_with(4428 / 6141, device=0)
        transformers.AutoModelForSpeechSeq2Seq.from_pretrained.assert_called_once()


if __name__ == '__main__':
    unittest.main()