# Video Transcriptor

Transcribe video to `.srt` subtitles or `.txt` using Groq, Whisper, or Cohere. Start with `python main.py` for the menu. For unattended Snagit transcription, use `python main.py snagit --watch`.

## Local audio and transcript tools

Run from the repository root on Windows or Linux. Windows launches the following tools in Ubuntu WSL. Relative paths are resolved from the repository root. See [Ming setup](tts/README.md) for the separate CUDA environment and [Qwen4 setup](#local-qwen4-titles-windows-default) for llama.cpp. No other workspace checkout is required.

```powershell
python main.py tts --text "Hola, esta es una prueba." --output output/tts/voz.wav
python main.py tts --text-file input/guion.txt --output output/tts/guion.wav
python main.py course --status
python main.py course --max-scenes 1
python main.py qwen4 --file input/transcript.txt
python main.py qwen4 --file input/transcript.txt --summary
```

The menu also offers Spanish voice generation (5), transcript title and summary (6), and resuming the existing statistics course (7). The course needs a local snapshot or a source project for its initial export. Keep audio, course snapshots, models and virtual environments out of Git.

See the ASR benchmark in [HTML](docs/ASR_BENCHMARK.html) or [Markdown](docs/ASR_BENCHMARK.md).

## Requisitos

- Windows, macOS o Linux.
- Python 3.8-3.12. En Windows se recomienda Python 3.12.
- FFmpeg instalado y disponible en el `PATH`.
- Una clave de API de Groq.

## Instalacion en Windows

Desde PowerShell, dentro de la carpeta del proyecto:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Instala FFmpeg con [winget](https://www.gyan.dev/ffmpeg/builds/) o desde la [pagina oficial](https://ffmpeg.org/download.html). Comprueba la instalacion con:

```powershell
ffmpeg -version
```

En macOS y Linux, instala FFmpeg con el gestor de paquetes del sistema.

## Configuracion de Groq

Crea un archivo `.env` en la raiz del proyecto con:

```ini
GROQ_API_KEY="gsk_..."
```

No compartas ni subas este archivo al repositorio.

## Ejecucion

Activa el entorno virtual y ejecuta:

```powershell
.\venv\Scripts\Activate.ps1
python main.py online
```

Selecciona las opciones en este orden para generar subtitulos:

1. `1` - Transcribe audio/video.
2. `en` - Idioma del audio, o el codigo que corresponda.
3. `1` - Salida SRT.
4. `1` - Archivo individual.
5. Introduce la ruta del video.

El archivo `.srt` se guarda en la misma carpeta que el video. Para procesar una carpeta completa, selecciona la opcion `2` como origen.

## Modo local

El modo local usa OpenAI Whisper en tu propio equipo. No necesita una clave de Groq, pero es mucho mas lento y requiere mas espacio y memoria.

### Instalacion adicional

El modo local no esta incluido en `requirements.txt`, porque las dependencias de Whisper y PyTorch son pesadas y no hacen falta para el modo online.

Con el entorno virtual activado, instala Whisper:

```powershell
pip install openai-whisper
```

Para usar una GPU NVIDIA, instala la version de PyTorch compatible con tu version de CUDA desde la [pagina oficial de PyTorch](https://pytorch.org/get-started/locally/). Por ejemplo:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Ejecucion

Coloca los videos en la carpeta `input` y ejecuta:

```powershell
.\venv\Scripts\Activate.ps1
python main.py local
```

El script guarda los subtitulos en `output`. El modelo predeterminado es `medium`; puedes cambiarlo editando `MODEL` en [el modo local](transcriptor/main_local.py). Las opciones disponibles son `tiny`, `base`, `small`, `medium`, `large`, `large-v2` y `large-v3`.

Tambien puedes usar `python main.py` para abrir el menu y elegir entre el modo online y el local.

## Optional: Cohere on NVIDIA CUDA

The separate Cohere command writes a plain-text transcript. It does not change the existing Whisper or Groq modes. Use FFmpeg on `PATH` and a separate Python 3.12 environment with matching CUDA builds of PyTorch and TorchAudio. The benchmark used these CUDA 12.4 builds:

```powershell
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==5.27.0 accelerate jinja2
hf download CohereLabs/cohere-transcribe-2.0
python main.py cohere "input\meeting.mp4" --language en
```

The command reads cached weights and keeps the recording local. Use `--checkpoint` to point to an existing checkpoint directory. The default output is `output/<name>.cohere.txt`; an existing transcript is not overwritten.

Audio chunks are at most 24 seconds on the first pass. The splitter looks for a quiet point in the last four seconds; if it cannot find one, it gives the adjacent chunks 1.5 seconds of overlap and joins them using Cohere's word timestamps. If alignment is incomplete, the overlap text is retained rather than discarded. This reduces cut-word errors but does not guarantee a perfect join.

The default PyTorch allocator limit is 4,428 MiB. The `--cuda-budget-mib` option accepts 4,400 to 4,550 MiB, and the command reduces the selected limit if needed to leave 350 MiB of reported free memory outside the budget. This is not a total GPU memory cap. The command requires at least 4,750 MiB free as reported by CUDA before loading the model.

If inference runs out of CUDA memory, the command clears the unused allocator cache and restarts transcription once with chunks of at most 16 seconds. It keeps the same loaded model and memory limit. If the model cannot load or the retry also fails, close GPU-heavy applications and try again. There is no CPU inference fallback.

## Snagit Recordings

On Windows, start a background watcher now and at every sign-in:

```powershell
.\venv\Scripts\python.exe main.py snagit --install-startup
```

The default folder is `%USERPROFILE%\Desktop\Snagit`. The scheduled task waits for captures to stop changing, then moves `.mp4` files to `Videos` and `.snagx` files to `Screenshots` without overwriting existing files. Transcripts are stored in `Videos\Transcripts`. Matching transcripts from the old top-level `Transcripts` folder are moved there as well. New timestamp-only recordings get a local Qwen4 title after transcription.

By default, recordings that were already present at setup are organized but not transcribed automatically. To also include them, run `python main.py snagit --queue-existing`. This opts the folder in across watcher restarts and Windows sign-ins, without starting a second transcription process.

If the PC shuts down mid-transcription, the watcher restarts the unfinished video from the beginning at the next sign-in. Completed transcripts are reused. Temporary outputs are never treated as complete. The task catches up on eligible recordings and retries failures after five minutes. Logs go to `%LOCALAPPDATA%\VideoTranscriptor\snagit-tray.log`. To stop it and remove the sign-in task, run `python main.py snagit --remove-startup`.

For manual use, run `python main.py` and choose **3** for the latest video or **4** to watch for new videos until `Ctrl+C`. The launcher uses the project's `.venv-cohere` environment if present, or reuses the existing Windows benchmark runtime and checkpoint under `%LOCALAPPDATA%\VideoTranscriptor\model-benchmark`. Otherwise it uses the current Python environment, which needs the Cohere setup above.

```powershell
python main.py snagit
python main.py snagit --watch --folder "D:\Recordings"
python main.py snagit --file "$env:USERPROFILE\Desktop\Snagit\2026-12-10_10-43-03.mp4"
```

Use `--file` to process a specific existing recording and `--language` if the recording is not in English.

### Local Qwen4 titles (Windows default)

The tray task and manual Snagit commands use Qwen4 after the Cohere subprocess exits. The watcher titles only newly transcribed timestamp-only recordings and pending retries, not archived transcripts. `--file` can explicitly title an existing timestamp-only recording. Use `--no-title` on manual runs to preserve the original name.

Install WSL with the `Ubuntu` distribution, Python 3.10+, NVIDIA CUDA support and Windows `nvidia-smi`. In the default Ubuntu user's home directory, install these files outside Git:

- `~/.cache/snagit-qwen4/llama-b13411/`: [llama.cpp b13411](https://github.com/ggml-org/llama.cpp/releases/tag/b13411) Linux CUDA `llama-server` and shared libraries.
- `~/.cache/snagit-qwen4/`: both [Qwen4-35B-A3B UD-Q4_K_M shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M), without an extra subdirectory.

The fixed profile uses 16,384 context tokens, 1,024 MiB expert cache, 8/16 threads and a 2,048-token microbatch. With less than 4,900 MiB free on GPU 0 or a model failure, the scheduled watcher keeps the transcript and `.cohere.title-pending` marker for retry. No text is sent to a remote service. The model is unloaded after each request.

For standalone JSON output from Ubuntu, run `python3 transcriptor/qwen4.py < transcript.txt`. Add `--summary` for a full-text three-point summary within the context limit. The watcher requests only a title and samples up to 12,000 characters.

### Optional Ollama override for manual runs

Start Ollama with a local model already installed. To disable Ollama's cloud features, set `$env:OLLAMA_NO_CLOUD = '1'` in the PowerShell where you start `ollama serve`.

```powershell
python main.py snagit --title-model qwen3.5:4b
python main.py snagit --watch --title-model qwen3.5:4b
```

To select Ollama from menu options **3** and **4**, set `$env:SNAGIT_TITLE_MODEL = 'qwen3.5:4b'` in the PowerShell where you launch `main.py`. This override sends an excerpt to Ollama at `127.0.0.1:11434` after Cohere exits.

Both providers **rename** timestamp-only recordings and their transcripts, for example `2026-12-10_10-43-03 - Grid Testing and Patching.mp4`. They keep the original date and time, leave already-titled recordings alone, and retain the transcript if title generation fails.

## Tests

Run `python -m unittest discover -s tests` from the repository root.