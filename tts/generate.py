import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch

from runtime import ENGINE, MODEL, OUTPUT

sys.path.insert(0, str(ENGINE))

from ming_tts import MingTTS


def main():
    parser = argparse.ArgumentParser(description="Generate Spanish audio with Ming 0.5B.")
    text_options = parser.add_mutually_exclusive_group()
    text_options.add_argument("--text")
    text_options.add_argument("--text-file", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT / "muestra-inferencia.wav")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-text")
    parser.add_argument("--seed", type=int, default=1895)
    args = parser.parse_args()
    if bool(args.reference) != bool(args.reference_text):
        parser.error("--reference and --reference-text must be provided together")
    text = args.text if args.text is not None else (
        args.text_file or Path(__file__).with_name("muestra-inferencia.txt")
    ).read_text(encoding="utf-8")
    if not text.strip():
        parser.error("text must not be empty")
    if args.reference and not args.reference.is_file():
        parser.error("reference audio does not exist")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; check the NVIDIA driver")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = MingTTS(str(MODEL), text_normalization=False)
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    waveform = model.synthesize(
        task="MULTILINGUAL",
        language_id="Spanish",
        text=text,
        prompt_wav_path=str(args.reference) if args.reference else None,
        prompt_text=args.reference_text,
        use_spk_emb=bool(args.reference),
        use_zero_spk_emb=not args.reference,
        max_length=80,
    )
    torch.cuda.synchronize()
    finished = time.perf_counter()
    audio = waveform.detach().cpu().float().numpy().reshape(-1)
    if audio.size == 0 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.001:
        raise RuntimeError("Generation returned empty, invalid or silent audio")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), audio, model.sample_rate, subtype="PCM_16")
    duration = audio.size / model.sample_rate
    report = {
        "model": "inclusionAI/Ming-3.0-tts-0.5B",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "language": "Spanish",
        "seed": args.seed,
        "reference": str(args.reference) if args.reference else None,
        "reference_text": args.reference_text,
        "text": text.strip(),
        "output": str(args.output.resolve()),
        "sample_rate": model.sample_rate,
        "duration_seconds": round(duration, 3),
        "load_seconds": round(loaded - started, 3),
        "generation_seconds": round(finished - loaded, 3),
        "real_time_factor": round((finished - loaded) / duration, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()