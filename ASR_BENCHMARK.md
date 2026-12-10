# Local Speech Recognition Benchmark

[Open the visual HTML report](ASR_BENCHMARK.html).

December 10, 2026. Windows, NVIDIA RTX 1000 Ada Generation Laptop GPU, 6,141 MiB of VRAM. English transcription without a glossary, for meeting summaries, documentation, and action items. All ranked models ran inference on the GPU; no recordings were uploaded.

## Model Release Dates

These dates are for the upstream models, not the quantized builds or runtimes used in the tests.

| Model | Release date | Source |
| --- | --- | --- |
| Granite Speech 5.0 2B | 2026-10-20 | [IBM model card](https://huggingface.co/ibm-granite/granite-speech-5.0-2b); [announced October 21](https://huggingface.co/blog/ibm-granite/granite-speech-5) |
| Cohere Transcribe 2.0 | 2026-12-04 | [Checkpoint with weights](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/commit/77da1ffc0fb0783fa8a297b36c2d7e4e0d26df6d); [announced December 7](https://cohere.com/blog/transcribe-2) |
| Parakeet TDT 0.6B v3 | 2025-08-14 | [NVIDIA release record](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/containers/parakeet-0.6b-tdt/-) |
| Whisper Large v3 Turbo | 2024-09-30 | [OpenAI release that introduced Turbo](https://github.com/openai/whisper/releases/tag/v20240930) |
| Qwen3-ASR 1.7B | 2026-01-29 | [Qwen release notes](https://github.com/QwenLM/Qwen3-ASR#news) |
| Whisper Medium | 2022-09-21 | [Original OpenAI Whisper release](https://openai.com/index/whisper/) |

## 1. Local Recommendation

1. **Granite Speech 5.0 2B Q8 is the default I would use now.** It completed all five recordings, preserved key caveats in the image-cleanup and TFS clips, and needed about 3.26 GiB above idle on the new 11:37 clip. It is not consistently the best at proper names.
2. **Cohere Transcribe 2 BF16 had the strongest terminology in the spot checks, but is not the default after the GPU reset.** It preserved `ECR` and rendered `PSKit` where the other outputs wavered. On the 6:12 technical clip it got `HashiCorp`, `CI pod`, `EC2`, and `EFS`. It completed the 1:50:50 recording in a separate run, but the 11:37 run did not finish. Its stability on this setup is unresolved.
3. **Parakeet v3 Q8 is the best low-memory option.** It was the fastest on each clip it shared with the other models and usually preserved the main decisions. Some names and technical terms were less reliable.
4. **Faster-Whisper Large v3 Turbo INT8 is the practical Whisper upgrade.** It was strong on TFS terminology and very close to Parakeet in the accuracy spot checks, but generated an unrelated URL in one brief window in the long recording.
5. **Qwen3-ASR 1.7B BF16 and Whisper Medium FP16 are alternatives, not upgrades over Granite on this evidence.** Qwen got `HashiCorp` and `CI pod` on the 6:12 clip, but missed the opening `ECR` on image cleanup. Medium caught `ECR` and the important deletion caveat, but rendered `ADO` as `I do` on TFS. Neither showed a consistent overall accuracy advantage.

The order is a recommendation for this machine, not a measured accuracy ranking. There are no human reference transcripts for the recordings. If stability were verified separately, Cohere would be my first quality-focused challenger to Granite.

## 2. Recommendation From Published Benchmarks

1. **Cohere Transcribe 2** is the strongest candidate on paper among these models: 4.97% mean English word error rate (WER) and 6.52% on AMI meetings in the [December 4 Open ASR Leaderboard snapshot reproduced by Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-2.0#results).
2. **Granite Speech 5.0 2B** is a strong meeting candidate: 6.96% AMI WER in [NVIDIA's separate evaluation](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf). [IBM lists AMI in its training sources](https://huggingface.co/ibm-granite/granite-speech-5.0-2b), and the reported result is not a score for our Q8 configuration.
3. **Qwen3-ASR 1.7B** scored 6.15% mean English WER and 8.31% AMI in the same December snapshot as Cohere.
4. **Parakeet v3** scored 6.95% mean English WER and 9.01% AMI in that snapshot. Its main advantage locally was throughput and memory use.

Lower WER is better. Granite's AMI figure is from a different evaluation, so the first two positions are a shortlist, not a strict head-to-head result. The December table does not provide directly comparable entries for the exact Whisper Medium or Faster-Whisper Turbo setups tested here. `whisper-large-v3` and TheStage's `thewhisper-large-v3-turbo` are different checkpoints from those local setups.

## 3. Measured Speed

All times are seconds. The ranking uses the four clips completed by every model. The 11:37 clip is shown separately because only three models completed it. Times include speech detection and model loading, but exclude audio extraction. Parakeet's timing includes its CLI startup and temporary WAV preparation.

| Rank | Model | Image cleanup | TFS archiving | Snagit 08:26 | Snagit 10:31 | Snagit 10:43 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Parakeet v3 Q8, Vulkan | 8.76 | 7.84 | 48.30 | 7.17 | 9.20 |
| 2 | Faster-Whisper Large v3 Turbo INT8, CUDA | 23.44 | 21.24 | 141.79 | 18.12 | 23.31 |
| 3 | Granite Speech 5.0 2B Q8, Vulkan | 37.47 | 31.67 | 208.16 | 25.07 | 33.68 |
| 4 | Cohere Transcribe 2 BF16, CUDA | 40.70 | 39.95 | 248.12 | 37.35 | Interrupted |
| 5 | Whisper Medium FP16, CUDA | 65.92 | 54.39 | 430.83 | 101.86 | Not run |
| 6 | Qwen3-ASR 1.7B BF16, CUDA | 85.92 | 67.49 | 452.88 | 125.34 | Not run |

| Recording | Original audio | Audio sent to ASR | Windows |
| --- | ---: | ---: | ---: |
| Remove old bad images | 12:27 | 11:30 | 14 |
| Archiving TFS-Tickets using AI | 13:41 | 10:26 | 21 |
| Snagit 2026-12-10 08:26:00 | 1:50:50 | 1:10:46 | 168 |
| Snagit 2026-12-10 10:31:14 | 6:12 | 6:07 | 8 |
| Snagit 2026-12-10 10:43:03 | 11:37 | 10:43 | 13 |

For every completed comparison, the models received identical 16 kHz mono audio windows selected by Silero VAD. Window durations include short pauses for context. The original Whisper Medium pipeline did not use these shared windows; the table uses the matched-input reruns instead.

## 4. Peak VRAM

The first three rows are comparable: peak total NVIDIA-reported GPU memory minus the median idle baseline, sampled every 100 ms during the 11:37 run. This is a device-wide estimate, not exact process accounting. The last three rows show PyTorch allocator peaks from earlier runs because same-clip sampling was interrupted; they must not be ranked directly against the first three.

| Model | Peak above idle, 11:37 clip | Peak device total, 11:37 clip | Earlier PyTorch peak reserved |
| --- | ---: | ---: | ---: |
| Parakeet v3 Q8 | 1,127 MiB (1.10 GiB) | 2,083 MiB | Not applicable |
| Faster-Whisper Turbo INT8 | 1,241 MiB (1.21 GiB) | 2,154 MiB | Not applicable |
| Granite Speech 5.0 2B Q8 | 3,334 MiB (3.26 GiB) | 4,300 MiB | Not applicable |
| Cohere Transcribe 2 BF16 | No valid sample | No valid sample | 4.39 GiB, 6:12 clip |
| Whisper Medium FP16 | Not run | Not run | 4,516 MiB (4.41 GiB), image cleanup without shared VAD |
| Qwen3-ASR 1.7B BF16 | Not run | Not run | 4.65 GiB, earlier short-clip runs |

VRAM usage can vary with chunk length, decoder output, background applications, and runtime. A previously measured peak is not a guarantee of headroom or stability.

## 5. GPU Incident and Limits

- At approximately 11:03, the displays reset during the Cohere run for the 11:37 clip. Windows recorded NVIDIA `nvlddmkm` events 14 and 153, a corrected PCI Express endpoint error (`WHEA-Logger` 17), and `LiveKernelEvent` 117. These are consistent with a GPU timeout and recovery; they do not establish that Cohere, VRAM exhaustion, or a hardware fault was the root cause.
- No valid Cohere time, transcript, or VRAM peak was produced for that run. The interrupted batch never reached Medium or Qwen. Successful Cohere runs on other clips are retained as separate evidence, not proof that the reset is resolved.
- GPU stress testing was paused after the incident was reported. Before another retry, check the laptop vendor's graphics driver guidance and investigate the PCIe warning if it recurs. Don't treat changing Windows timeout settings as a fix.
- In the completed 11:37 transcripts, Granite and Parakeet both rendered `one build` in the opening where Turbo wrote `one bed`. That spot check does not establish an overall winner on a recording with missing results. Earlier CPU-only MOSS excerpts were excluded from all GPU rankings.
- Timestamped text, per-window JSON, and available VRAM samples are stored locally under `%LOCALAPPDATA%\VideoTranscriptor\model-benchmark`. This report does not contain raw transcripts or change the transcription application.