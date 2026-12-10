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
2. **Cohere Transcribe 2 BF16 had the strongest terminology in the spot checks and completed all five recordings after a controlled retry.** It preserved `ECR` and `PSKit`, and got `HashiCorp`, `CI pod`, `EC2`, and `EFS` on the 6:12 technical clip. On the 11:37 clip it took 34.66 s versus Granite's 33.68 s, but used 1,302 MiB more above idle. The successful retry does not explain the earlier GPU reset.
3. **Parakeet v3 Q8 is the best low-memory option.** It was the fastest on each clip it shared with the other models and usually preserved the main decisions. Some names and technical terms were less reliable.
4. **Faster-Whisper Large v3 Turbo INT8 is the practical Whisper upgrade.** It was strong on TFS terminology and very close to Parakeet in the accuracy spot checks, but generated an unrelated URL in one brief window in the long recording.
5. **Qwen3-ASR 1.7B BF16 and Whisper Medium FP16 are alternatives, not upgrades over Granite on this evidence.** Qwen got `HashiCorp` and `CI pod` on the 6:12 clip, but missed the opening `ECR` on image cleanup. Medium caught `ECR` and the important deletion caveat, but rendered `ADO` as `I do` on TFS. Neither showed a consistent overall accuracy advantage.

The order is a recommendation for this machine, not a measured accuracy ranking. There are no human reference transcripts. Cohere is the quality-focused alternative; Granite keeps more VRAM headroom and had no reset in these tests.

## 2. Recommendation From Published Benchmarks

1. **Cohere Transcribe 2** is the strongest candidate on paper among these models: 4.97% mean English word error rate (WER) and 6.52% on AMI meetings in the [December 4 Open ASR Leaderboard snapshot reproduced by Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-2.0#results).
2. **Granite Speech 5.0 2B** is a strong meeting candidate: 6.96% AMI WER in [NVIDIA's separate evaluation](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf). [IBM lists AMI in its training sources](https://huggingface.co/ibm-granite/granite-speech-5.0-2b), and the reported result is not a score for our Q8 configuration.
3. **Qwen3-ASR 1.7B** scored 6.15% mean English WER and 8.31% AMI in the same December snapshot as Cohere.
4. **Parakeet v3** scored 6.95% mean English WER and 9.01% AMI in that snapshot. Its main advantage locally was throughput and memory use.

Lower WER is better. Granite's AMI figure is from a different evaluation, so the first two positions are a shortlist, not a strict head-to-head result. The December table does not provide directly comparable entries for the exact Whisper Medium or Faster-Whisper Turbo setups tested here. `whisper-large-v3` and TheStage's `thewhisper-large-v3-turbo` are different checkpoints from those local setups.

## 3. Measured Speed

All times are seconds. All six models completed all five recordings, and the speed order is the same on each. Times include speech detection and model loading, but exclude audio extraction. Parakeet's timing includes its CLI startup and temporary WAV preparation. On 10:43, the Cohere, Medium, and Qwen results are from the follow-up session.

| Rank | Model | Image cleanup | TFS archiving | Snagit 08:26 | Snagit 10:31 | Snagit 10:43 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Parakeet v3 Q8, Vulkan | 8.76 | 7.84 | 48.30 | 7.17 | 9.20 |
| 2 | Faster-Whisper Large v3 Turbo INT8, CUDA | 23.44 | 21.24 | 141.79 | 18.12 | 23.31 |
| 3 | Granite Speech 5.0 2B Q8, Vulkan | 37.47 | 31.67 | 208.16 | 25.07 | 33.68 |
| 4 | Cohere Transcribe 2 BF16, CUDA | 40.70 | 39.95 | 248.12 | 37.35 | 34.66 |
| 5 | Whisper Medium FP16, CUDA | 65.92 | 54.39 | 430.83 | 101.86 | 69.88 |
| 6 | Qwen3-ASR 1.7B BF16, CUDA | 85.92 | 67.49 | 452.88 | 125.34 | 98.86 |

| Recording | Original audio | Audio sent to ASR | Windows |
| --- | ---: | ---: | ---: |
| Remove old bad images | 12:27 | 11:30 | 14 |
| Archiving TFS-Tickets using AI | 13:41 | 10:26 | 21 |
| Snagit 2026-12-10 08:26:00 | 1:50:50 | 1:10:46 | 168 |
| Snagit 2026-12-10 10:31:14 | 6:12 | 6:07 | 8 |
| Snagit 2026-12-10 10:43:03 | 11:37 | 10:43 | 13 |

For every completed comparison, the models received identical 16 kHz mono audio windows selected by Silero VAD. Window durations include short pauses for context. The original Whisper Medium pipeline did not use these shared windows; the table uses the matched-input reruns instead.

## 4. Peak VRAM

All six rows use the same recording and method: peak total NVIDIA-reported GPU memory minus each run's median idle baseline, sampled every 100 ms. This is a device-wide estimate, not exact process accounting. The runs span two sessions, so small gaps such as Qwen versus Cohere should not be treated as meaningful.

| Model | Peak above idle, 11:37 clip | Peak device total, 11:37 clip | Run |
| --- | ---: | ---: | ---: |
| Parakeet v3 Q8 | 1,127 MiB (1.10 GiB) | 2,083 MiB | Original |
| Faster-Whisper Turbo INT8 | 1,241 MiB (1.21 GiB) | 2,154 MiB | Original |
| Granite Speech 5.0 2B Q8 | 3,334 MiB (3.26 GiB) | 4,300 MiB | Original |
| Qwen3-ASR 1.7B BF16 | 4,621 MiB (4.51 GiB) | 5,604 MiB | Follow-up |
| Cohere Transcribe 2 BF16 | 4,636 MiB (4.53 GiB) | 5,623 MiB | Follow-up |
| Whisper Medium FP16 | 4,764 MiB (4.65 GiB) | 5,758 MiB | Follow-up |

VRAM usage can vary with chunk length, decoder output, background applications, and runtime. A previously measured peak is not a guarantee of headroom or stability.

Earlier PyTorch peaks are separate measurements: Cohere 4.39 GiB on the 6:12 clip, Medium 4,516 MiB on image cleanup without shared VAD, and Qwen 4.65 GiB on earlier short clips. They are allocator readings, not part of the device-wide ranking.

## 5. GPU Incident, Retry, and Limits

- At approximately 11:03, the displays reset during the Cohere run for the 11:37 clip. Windows recorded NVIDIA `nvlddmkm` events 14 and 153, a corrected PCI Express endpoint error (`WHEA-Logger` 17), and `LiveKernelEvent` 117. These are consistent with a GPU timeout and recovery; they do not establish that Cohere, VRAM exhaustion, or a hardware fault was the root cause.
- The initial Cohere attempt produced no valid result. In the follow-up, Medium and Qwen ran separately; Cohere passed a first-and-longest-window pilot and then completed all 13 windows. All three follow-up runs produced non-empty text in every window, with no new NVIDIA, display, PCIe, or LiveKernelEvent entries observed.
- Qwen and Cohere used a 4,550 MiB PyTorch allocator limit, with no CPU inference, model changes, or changes to drivers or Windows settings. This limits PyTorch allocations, not total device usage. One successful retry does not prove that the limit prevented the reset or that the underlying issue is fixed. If it recurs, check laptop vendor driver guidance and investigate the PCIe warning.
- On the 11:37 clip, Granite, Parakeet, Cohere, and Medium rendered `one build` in the opening where Turbo wrote `one bed`. That single spot check does not establish an overall winner. Earlier CPU-only MOSS excerpts were excluded from all GPU rankings.
- Timestamped text, per-window JSON, and available VRAM samples are stored locally under `%LOCALAPPDATA%\VideoTranscriptor\model-benchmark`. This report does not contain raw transcripts or change the transcription application.

## 6. Cohere vs. Granite Follow-up

These two English samples are separate from the six-model benchmark. Both models received identical speech windows of at most 24 s, with no glossary. Times include model loading and cached voice detection, not audio extraction.

| Recording | Tested audio | Windows | Granite Q8 | Cohere BF16 |
| --- | ---: | ---: | ---: | ---: |
| Chrome update for E2E | 8:38 (full) | 27 | 26.96 s | 38.18 s |
| User manual automation | 3:00 (opening excerpt) | 11 | 12.13 s | 19.24 s |

- **Cohere advantages:** At 0:00 in the Chrome recording, it wrote `Chrome version` where Granite wrote `conversion`. At 3:18 it wrote `YAML` where Granite wrote `camel`; the screen shows a YAML file filter. On the manual excerpt it wrote `folders` where Granite wrote `followers`, matching what the speaker showed.
- **Granite advantages:** In the opening Chrome exchange, `ticket in the backlog` fits the discussion better than Cohere's `ticket in the background`. At 0:36 in the manual excerpt, Granite wrote `drive folder` where Cohere wrote `dry folder`; the screen shows Google Drive.
- **Neither was exact:** At 7:07 in the Chrome recording the screen shows `wdio.conf.ts`; neither transcript spelled `WDIO` correctly. Near 7:30, Cohere's `117.3` is closer to the visible `v1.17.3` release branch than Granite's `170.3`, but neither preserves it exactly. These are screen- and context-supported spot checks, not a human reference transcript or a WER result.

Cohere hit a PyTorch out-of-memory error on the initial longer windows under the available memory budget, with no new GPU driver or PCIe errors. Both models then completed all 38 shared shorter windows on GPU. Cohere used a 4,428 MiB allocator limit on the successful run; this is not a measured VRAM peak. Granite remains the faster default, while Cohere is useful for a second pass on technical details. Check exact versions and identifiers against the source before putting them into documentation or action items.