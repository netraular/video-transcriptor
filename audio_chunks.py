from dataclasses import dataclass

import numpy as np


SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class AudioChunk:
    start: int
    end: int
    keep_start: int
    keep_end: int


def quiet_cut(audio, earliest, latest):
    frame_size = SAMPLE_RATE // 50
    frame_count = (latest - earliest) // frame_size
    if frame_count < 8:
        return None
    frames = audio[earliest:earliest + frame_count * frame_size].reshape(-1, frame_size)
    levels = np.sqrt(np.mean(np.square(frames), axis=1))
    quiet_limit = np.clip(np.percentile(levels, 80) * 0.15, 0.0004, 0.012)
    quiet = levels <= quiet_limit
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    for first, last in reversed(list(zip(edges[::2], edges[1::2], strict=True))):
        if last - first >= 8:
            return earliest + (int(first) + int(last)) * frame_size // 2
    return None


def plan_chunks(audio, *, max_seconds=24):
    """Plan bounded 16 kHz mono chunks and disjoint ranges for their output."""
    max_samples = max_seconds * SAMPLE_RATE
    overlap = SAMPLE_RATE * 3 // 2
    if max_samples <= overlap:
        raise ValueError('Chunk length must exceed the overlap.')
    start = keep_start = 0
    while len(audio) - start > max_samples:
        limit = start + max_samples
        pause = quiet_cut(audio, max(keep_start, limit - 4 * SAMPLE_RATE), limit)
        if pause is not None:
            yield AudioChunk(start, pause, keep_start, pause)
            start = keep_start = pause
        else:
            boundary = limit - overlap // 2
            yield AudioChunk(start, limit, keep_start, boundary)
            start, keep_start = limit - overlap, boundary
    if start < len(audio):
        yield AudioChunk(start, len(audio), keep_start, len(audio))