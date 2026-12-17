# Spanish speech synthesis with Ming

Run these setup commands from the repository root in Ubuntu WSL with Python 3.12, `venv`, Git and an NVIDIA GPU with CUDA 12.4 support. Use a dedicated environment, not the Cohere or Whisper environment. The engine and weights are external dependencies. Review the upstream `LICENSE` and `LEGAL.md` before use.

```bash
runtime="$HOME/.local/share/video-transcriptor/tts"
mkdir -p "$runtime/models"
git clone https://github.com/inclusionAI/Ming-3.0-tts.git "$runtime/Ming-3.0-tts"
git -C "$runtime/Ming-3.0-tts" checkout --detach c88c023ea6ccc08fd1e7a1d289cb6246c21deff1
python3.12 -m venv "$runtime/.venv"
python="$runtime/.venv/bin/python"
"$python" -m pip install -r tts/requirements-local.txt -r "$runtime/Ming-3.0-tts/requirements.txt"
"$python" -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download("inclusionAI/Ming-3.0-tts-0.5B", revision="7247f4c94a5b2e987404ed28a5cfec41b1a4ca61", local_dir=sys.argv[1])' "$runtime/models/Ming-3.0-tts-0.5B"
```

## Generate audio

```bash
"$python" tts/generate.py --text 'Hola, esta es una prueba.' --output output/tts/voz.wav
"$python" tts/generate.py --text-file input/guion.txt --output output/tts/guion.wav
```

Without text arguments the bundled Spanish sample is used. Each run writes a PCM 16-bit WAV and a JSON report with the text, timings and settings. Choose a new output name to keep an earlier result. For a reference voice you have permission to use, supply both `--reference input/voz.wav` and `--reference-text 'Exact transcript of the reference'`.

## Resume a course

The original statistics generator uses `output/tts/inferencia-estadistica` by default. Local course data is not part of Git. Supply `--output` to use another snapshot directory. The saved `curso.json`, reference voice and fragments let a run resume without the original website.

```bash
"$python" tts/generate-course.py --status
"$python" tts/generate-course.py --max-scenes 1
"$python" tts/generate-course.py
```

To create a new snapshot, use `--prepare-only --source /path/to/course-project --output output/tts/new-course`. This requires Node.js and the original project's `pages/inferencia/course.js` and `data-src/inferencia-estadistica/export-lecturas.mjs`. Preparing refreshes the manifest; use a fresh output directory. Do not mix newer batch formats with these checkpoints.