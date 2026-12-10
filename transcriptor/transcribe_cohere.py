import argparse
from dataclasses import dataclass
from pathlib import Path
import string
import subprocess
import sys

import numpy as np

from .audio_chunks import SAMPLE_RATE, AudioChunk, plan_chunks


DEFAULT_CUDA_BUDGET_MIB = 4428


@dataclass(frozen=True)
class Transcript:
    text: str
    words: tuple[tuple[str, tuple[float, float]], ...] | None = None


def boundary_candidates(words, boundary):
    candidates = {}
    for index, (word, (start, end)) in enumerate(words):
        offset = (start + end) / 2 - boundary
        key = word.casefold().strip(string.punctuation)
        if key and abs(offset) <= 0.3:
            candidates.setdefault(key, []).append((index, offset))
    return candidates


def overlap_split(left_words, right_words, left_boundary, right_boundary):
    left_candidates = boundary_candidates(left_words, left_boundary)
    right_candidates = boundary_candidates(right_words, right_boundary)
    for key, left_occurrences in left_candidates.items():
        right_occurrences = right_candidates.get(key, [])
        if len(left_occurrences) != 1 or len(right_occurrences) != 1:
            continue
        (left_index, left_offset), (right_index, right_offset) = left_occurrences[0], right_occurrences[0]
        if (left_offset < 0) != (right_offset < 0) and abs(left_offset - right_offset) <= 0.25:
            keep_left = left_offset + right_offset < 0
            return left_index + keep_left, right_index + keep_left
    left_end = sum((start + end) / 2 < left_boundary for _, (start, end) in left_words)
    right_start = sum((start + end) / 2 < right_boundary for _, (start, end) in right_words)
    return left_end, right_start


def stitch_transcript(chunks: list[AudioChunk], results: list[Transcript]):
    if len(chunks) != len(results):
        raise ValueError('Number of transcriptions must match number of audio chunks.')
    first_words = [None] * len(chunks)
    last_words = [None] * len(chunks)
    for index, (left, right) in enumerate(zip(chunks, chunks[1:])):
        left_words, right_words = results[index].words, results[index + 1].words
        if left.end > right.start and left_words is not None and right_words is not None:
            last_words[index], first_words[index + 1] = overlap_split(
                left_words, right_words, (left.keep_end - left.start) / SAMPLE_RATE,
                (right.keep_start - right.start) / SAMPLE_RATE,
            )

    paragraphs = []
    for result, first, last in zip(results, first_words, last_words, strict=True):
        if result.words is None or (first is None and last is None):
            text = result.text
        else:
            text = ' '.join(word.strip() for word, _ in result.words[first:last])
        if text.strip():
            paragraphs.append(text.strip())
    return '\n\n'.join(paragraphs)


def read_audio(source):
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(source), '-map', '0:a:0',
               '-ac', '1', '-ar', str(SAMPLE_RATE), '-f', 's16le', 'pipe:1']
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(output, dtype='<i2').astype(np.float32) / 32768


def transcribe(audio, checkpoint, language, requested_budget):
    import torch
    import torchaudio
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError('Cohere requires CUDA; CPU inference is disabled.')
    if not hasattr(torchaudio.functional, 'forced_align'):
        raise RuntimeError('Install a TorchAudio build with forced_align, such as TorchAudio 2.6.')
    mib = 1024 ** 2
    free, total = torch.cuda.mem_get_info(0)
    budget = min(requested_budget, free // mib - 350)
    if budget < 4400:
        raise RuntimeError(f'Only {free // mib} MiB is free on CUDA. Close GPU-heavy apps and retry.')
    torch.cuda.set_per_process_memory_fraction(budget * mib / total, device=0)
    print(f'CUDA allocator limit: {budget} MiB', file=sys.stderr)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, device_map={'': 'cuda:0'}, use_kernels=False,
    )
    if any(parameter.device.type != 'cuda' for parameter in model.parameters()):
        raise RuntimeError('Cohere weights must be fully on CUDA.')

    try:
        return transcribe_chunks(audio, plan_chunks(audio), model, processor, language)
    except torch.cuda.OutOfMemoryError:
        print('CUDA ran out of memory during inference; retrying with 16-second chunks.', file=sys.stderr)
    torch.cuda.empty_cache()
    return transcribe_chunks(audio, plan_chunks(audio, max_seconds=16), model, processor, language)


def transcribe_chunks(audio, chunks, model, processor, language):
    import torch

    chunks = list(chunks)
    results = []
    with torch.inference_mode():
        for index, chunk in enumerate(chunks, 1):
            needs_times = chunk.start < chunk.keep_start or chunk.keep_end < chunk.end
            inputs = processor.apply_transcription_request(audio[chunk.start:chunk.end], language=language)
            inputs = inputs.to(model.device, dtype=model.dtype)
            if needs_times:
                output = model.generate(**inputs, return_word_timestamp_logits=True)
                text = processor.decode(output.sequences, skip_special_tokens=True)[0].strip()
                alignment = processor.align_word_timestamps(
                    text, output.alignment_logits, inputs['attention_mask'], language=language,
                ) if text else None
                if alignment and alignment['chunks'] and not alignment['unaligned_words'] and not alignment['alignment_error']:
                    results.append(Transcript(text, tuple((word['text'], word['timestamp'])
                                                          for word in alignment['chunks'])))
                else:
                    results.append(Transcript(text))
                    if text:
                        print(f'Chunk {index}: incomplete alignment; retaining overlap text.', file=sys.stderr)
                del output
            else:
                text = processor.decode(model.generate(**inputs), skip_special_tokens=True)[0].strip()
                results.append(Transcript(text))
            del inputs
            print(f'Transcribed {index}/{len(chunks)} chunks', file=sys.stderr)
    return stitch_transcript(chunks, results)


def main():
    parser = argparse.ArgumentParser(description='Transcribe local media with Cohere on CUDA.')
    parser.add_argument('source', type=Path)
    parser.add_argument('--checkpoint', default='CohereLabs/cohere-transcribe-2.0',
                        help='Local checkpoint directory or cached model ID')
    parser.add_argument('--output', type=Path, help='Text output path (default: output/<name>.cohere.txt)')
    parser.add_argument('--language', default='en')
    parser.add_argument('--cuda-budget-mib', type=int, choices=range(4400, 4551), metavar='4400-4550',
                        default=DEFAULT_CUDA_BUDGET_MIB, help='CUDA allocator cap in MiB (default: %(default)s)')
    args = parser.parse_args()
    destination = args.output or Path('output') / f'{args.source.stem}.cohere.txt'
    if not args.source.is_file():
        parser.error(f'Input file not found: {args.source}')
    if destination.exists():
        parser.error(f'Output already exists: {destination}')
    try:
        audio = read_audio(args.source)
        if not len(audio):
            raise RuntimeError('No audio samples were found.')
        text = transcribe(audio, args.checkpoint, args.language, args.cuda_budget_mib)
        if not text:
            raise RuntimeError('No transcript was produced.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('x', encoding='utf-8') as output:
            output.write(text + '\n')
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Cohere transcription failed: {error}\n')
    print(destination)


if __name__ == '__main__':
    main()