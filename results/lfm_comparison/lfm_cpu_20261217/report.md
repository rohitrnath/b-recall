# B Recall: LFM3-VL-2B pipelines compared with baseline, Qwen3-VL and hybrid (FINAL, partial by decision)

Status: **FINAL-PARTIAL.** On 17 Dec 2026 the user decided to stop the Python LFM runs and conclude from the data already collected. At 19:22 IST the orchestrator, the lfm-router run and its workers were stopped.
- lfm_router_20261217 stopped during workflow at 1 thread: 11 of 15 replays done, so it is **partial**.
- lfm_rules512_20261217 (rules parser with 512 px labels) and lfm_parkv2_20261217 (LFM parking prompt v2) **never ran**.
- The lfm and lfm-hybrid workflow jobs at 4 threads crashed (rc 1) in demo.py. The DB check raised a TypeError when the parking save had failed and nothing was stored. This is fixed in b9e180e, but those jobs were not rerun.

All numbers come from rows measured on this box: a shared 8-core Xeon, no GPU, llama.cpp b13401 on CPU with -ngl 0. Missing measurements are shown as "not measured".

## Model
- **LFM3-VL-2B** from Liquid AI. This is the real model named on the AI Hub page, not a substitute. Weights: LiquidAI/LFM3-VL-2B-GGUF at revision 1add221a5ea6c047fcf1eaaf2d247939d7cf8849. Files: LFM3-VL-2B-Q4_K_M.gguf (1,099,627,808 bytes) and mmproj-LFM3-VL-2B-F16.gguf (378,996,032 bytes), about 1.48 GB together. Licence: LFM Open License v1.0 (lfm1.0).
- It uses the same pinned llama.cpp b13401 CPU llama-server as Qwen, with greedy decoding. Thinking is switched off, because LFM3 is a reasoning model and with thinking on every smoke request hit max_tokens. Qwen3-VL-4B-Instruct does not think, so this keeps the two comparable.
- The frozen v1 prompts were used unchanged. The design variants change only how the model's transcription is parsed (`label_parser=rules`) or which component handles each story (lfm-router).

## Pipelines
- **baseline**: PP-OCRv5 plus rules for parking and shopping labels, and YOLOv8n plus MobileNetV3 for objects. This is the default mode.
- **qwen**: Qwen3-VL-4B Q4_K_M reads every story. **hybrid**: Qwen reads labels, and objects use the baseline.
- **lfm**: LFM3-VL-2B reads every story. **lfm-hybrid**: LFM reads labels, and objects use the baseline.
- **lfm+rules**: LFM3-VL-2B only transcribes the sign or label lines. The baseline's deterministic parsers then extract the fields. It was run end to end for parking and shopping.
- **lfm-router**: parking uses baseline OCR, shopping uses LFM transcription plus the rules parser, and objects use the baseline.
- **cascade rows**: composed offline from the measured per-case outputs of two pipelines. They are not end-to-end runs.

## Smoke-test observations and the harness label
- In the smoke test, the object query obj13_60_viewpoint got candidate 5, but the truth is 13. Product pr01 came back with the name "Example" (truth "Example Coffee") and no price.
- models_invoked ["qwen3vl"] on the lfm object rows was a stale label hard-coded in the harness. The loaded model was LFM3 VL 2B, which the llama-server logs confirm. This was fixed in 5d916a4, but the lfm accuracy rows of the main run still carry the old label.

## Clean runtimes (isolated phases only)
| component | threads | clean measurement | source |
|---|---|---|---|
| PP-OCRv5 det+rec (baseline parking/labels OCR) | 4 | p50 114 ms, p90 130 ms (n=100) | lfm_cpu standalone, isolated |
| PP-OCRv5 det+rec | 1 | p50 290 ms, p90 297 ms (n=100) | lfm_cpu standalone, isolated |
| YOLOv8n | 4 / 1 | p50 29 ms / 74 ms (n=100) | lfm_cpu standalone, isolated |
| MobileNetV3-Small | 4 / 1 | p50 3 ms / 3 ms (n=100) | lfm_cpu standalone, isolated |
| LFM3-VL-2B parking prompt | 4 | p50 9.3 s, p90 9.9 s (n=20) | lfm_cpu standalone, isolated |
| LFM3-VL-2B product (shopping label) prompt | 4 | p50 10.2 s, p90 12.5 s (n=20) | lfm_cpu standalone, isolated |
| LFM3-VL-2B object-match prompt | 4 | p50 13.4 s, p90 15.0 s (n=20) | lfm_cpu standalone, isolated |
| LFM3-VL-2B, all three prompts | 1 | **contended** (C++ CPU work 18:43-19:00 IST): parking 30.0 s, product 32.2 s, object 49.6 s p50 | not a headline |
| Qwen3-VL-4B | 4 / 1 | standalone **not measured** (run stopped). Accuracy-phase per-case medians at 4 threads: parking 39.4 s, shopping 23.5 s, objects 31.2 s | qwen_cpu_20261217 |

- The C++ project notes mention a clean median of 10.1 s for the LFM shopping label call at 4 threads. I could not find that figure in /workspace/b-recall-cpp. The Python standalone data gives **10.19 s** (p50, n=20, 4 threads, isolated).
- **lfm-router has no clean per-story latency.** Its workflow at 4 threads is contended (19:07:54-19:11:07), and its workflow at 1 thread is partial and was not planned as a clean measurement. The clean component timings above stand in for it:
  - parking and objects: the baseline components, milliseconds;
  - shopping: one LFM product call, p50 10.2 s at 4 threads, plus parsing.
- Workflow vision-turn latencies (end of speech to first audio), for reference:
  - baseline at 4 threads: parking p50 858 ms, objects 194 ms, shopping 571 ms (30 reps per story).
  - lfm-router at 4 threads (**contended**): parking 834 ms, objects 207 ms, shopping 10.2 s (5 reps).
  - lfm-router at 1 thread (**partial**, 4/4/3 reps): parking 1.6 s, objects 225 ms, shopping 34.5 s.

## Memory and model size
| pipeline | model files on disk | peak RSS |
|---|---|---|
| baseline | YOLOv8n 12.8 MB + MobileNetV3 4.1 MB + PP-OCRv5 det 4.8 MB + rec 7.9 MB, about 29.6 MB | workflow python peak 883 MB (4 threads) |
| qwen / hybrid | Qwen3-VL-4B Q4_K_M 2.50 GB + mmproj F16 0.84 GB, about 3.33 GB | llama-server 6617 MB + python 626 MB (workflow, 4 threads) |
| lfm / lfm-hybrid / lfm+rules | LFM3-VL-2B Q4_K_M 1.10 GB + mmproj F16 0.38 GB, about 1.48 GB | llama-server 3057 MB (standalone, 4 threads) |
| lfm-router | baseline models + LFM 1.48 GB | workflow python 772 MB + llama-server 2838 MB (4 threads) |

## Accuracy (4 threads, all cases; per-case latency from the accuracy phase)

**Latency caveat (accuracy phase):** these per-case latencies are indicative only and are not headline runtimes. lfm accuracy (13:29-14:20 IST) ran alone. lfm-hybrid accuracy (14:20-15:07 IST) overlapped two other LFM accuracy runs from 14:27 to about 14:36 IST (parking cases p11..n01 took 37-99 s). lfm+rules accuracy (19:00:44-19:03:05) and the start of lfm-router accuracy (19:03:11-19:04:32) overlapped C++ project CPU work. Qwen-run latencies: another job shared the VM from about 10:29 IST. Headline runtimes come only from the isolated timing phases (standalone / workflow) in the clean-runtime table below.

Story metrics: parking = exact floor/zone/bay/landmark on readable signs; shopping = name+pack+price+MRP exact on readable labels; objects = correct decision over known + unknown queries. untuned = excludes pr03, pr05, pr06, pr08, pr14, p09, p12 and the tuned object set (rows with tuned=false).

| pipeline | parking exact | parking untuned | shopping success | shopping untuned | objects overall | objects untuned | object false accepts | median / p90 per-case latency (parking, shopping, objects) |
|---|---|---|---|---|---|---|---|---|
| baseline | 48/48 (100.0%) | 40/40 (100.0%) | 20/26 (76.9%) | 15/18 (83.3%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 625 ms / 664 ms ; 151 ms / 165 ms ; 35 ms / 41 ms |
| qwen | 46/48 (95.8%) | 39/40 (97.5%) | 26/26 (100.0%) | 18/18 (100.0%) | 145/162 (89.5%) | 140/155 (90.3%) | 6/82 (7.3%) | 39.4 s / 43.6 s ; 23.5 s / 24.8 s ; 31.2 s / 32.6 s |
| hybrid | 46/48 (95.8%) | 39/40 (97.5%) | 26/26 (100.0%) | 18/18 (100.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 38.2 s / 58.4 s ; 22.8 s / 27.8 s ; 44 ms / 49 ms |
| lfm | 10/48 (20.8%) | 9/40 (22.5%) | 1/26 (3.8%) | 0/18 (0.0%) | 63/162 (38.9%) | 61/155 (39.4%) | 75/82 (91.5%) | 8.1 s / 16.2 s ; 9.1 s / 17.1 s ; 12.5 s / 14.5 s (accuracy phase, indicative) |
| lfm-hybrid | 11/48 (22.9%) | 10/40 (25.0%) | 1/26 (3.8%) | 0/18 (0.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 8.5 s / 43.5 s ; 11.8 s / 20.7 s ; 43 ms / 52 ms (partly contended) |
| lfm+rules | 46/48 (95.8%) | 38/40 (95.0%) | 25/26 (96.2%) | 18/18 (100.0%) | not measured | not measured | not measured | 19.6 s / 87.2 s ; 9.0 s / 14.0 s ; not measured / not measured (partly contended) |
| lfm-router | 48/48 (100.0%) | 40/40 (100.0%) | 25/26 (96.2%) | 18/18 (100.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 930 ms / 1.1 s ; 9.0 s / 55.5 s ; 38 ms / 42 ms (partly contended) |
| cascade[qwen]: labels on doubt + object verify | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 131/162 (80.9%) | 127/155 (81.9%) | 1/82 (1.2%) | 627 ms / 36.9 s ; 153 ms / 23.9 s ; 43 ms / 31.7 s |
| cascade[qwen]: labels on doubt + objects in score band | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 137/162 (84.6%) | 133/155 (85.8%) | 8/82 (9.8%) | 627 ms / 36.9 s ; 153 ms / 23.9 s ; 36 ms / 31.8 s |
| cascade[lfm]: labels on doubt + object verify | 48/48 (100.0%) | 40/40 (100.0%) | 20/26 (76.9%) | 15/18 (83.3%) | 120/162 (74.1%) | 118/155 (76.1%) | 5/82 (6.1%) | 622 ms / 8.8 s ; 178 ms / 8.8 s ; 64 ms / 13.0 s (partly contended) |
| cascade[lfm]: labels on doubt + objects in score band | 48/48 (100.0%) | 40/40 (100.0%) | 20/26 (76.9%) | 15/18 (83.3%) | 106/162 (65.4%) | 102/155 (65.8%) | 35/82 (42.7%) | 622 ms / 8.8 s ; 178 ms / 8.8 s ; 44 ms / 12.7 s (partly contended) |
| cascade[lfm+rules]: labels on doubt + object verify | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | not measured | not measured | not measured | 622 ms / 20.2 s ; 178 ms / 10.2 s ; not measured / not measured (partly contended) |
| cascade[lfm+rules]: labels on doubt + objects in score band | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | not measured | not measured | not measured | 622 ms / 20.2 s ; 178 ms / 10.2 s ; not measured / not measured (partly contended) |
| qwen transcribe->rules (labels re-parsed; objects as qwen) | 47/48 (97.9%) | 39/40 (97.5%) | 26/26 (100.0%) | 18/18 (100.0%) | 145/162 (89.5%) | 140/155 (90.3%) | 6/82 (7.3%) | 39.4 s / 43.6 s ; 23.5 s / 24.8 s ; 31.2 s / 32.6 s |
| qwen-hybrid transcribe->rules (labels re-parsed; objects baseline) | 47/48 (97.9%) | 39/40 (97.5%) | 26/26 (100.0%) | 18/18 (100.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 39.4 s / 43.6 s ; 23.5 s / 24.8 s ; 35 ms / 41 ms |
| cascade[qwen transcribe->rules]: labels on doubt, objects baseline | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 627 ms / 36.9 s ; 153 ms / 23.9 s ; 35 ms / 41 ms |
| lfm transcribe->rules (labels re-parsed; objects as lfm) | 47/48 (97.9%) | 39/40 (97.5%) | 25/26 (96.2%) | 18/18 (100.0%) | 63/162 (38.9%) | 61/155 (39.4%) | 75/82 (91.5%) | 8.1 s / 16.2 s ; 9.1 s / 17.1 s ; 12.5 s / 14.5 s (accuracy phase, indicative) |
| lfm-hybrid transcribe->rules (labels re-parsed; objects baseline) | 47/48 (97.9%) | 39/40 (97.5%) | 25/26 (96.2%) | 18/18 (100.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 8.1 s / 16.2 s ; 9.1 s / 17.1 s ; 39 ms / 56 ms (accuracy phase, indicative) |
| cascade[lfm transcribe->rules]: labels on doubt, objects baseline | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 622 ms / 8.8 s ; 178 ms / 8.8 s ; 39 ms / 56 ms (partly contended) |
| lfm+rules transcribe->rules (labels re-parsed; objects as lfm+rules) | 46/48 (95.8%) | 38/40 (95.0%) | 25/26 (96.2%) | 18/18 (100.0%) | not measured | not measured | not measured | 19.6 s / 87.2 s ; 9.0 s / 14.0 s ; not measured / not measured (partly contended) |
| lfm+rules-hybrid transcribe->rules (labels re-parsed; objects baseline) | 46/48 (95.8%) | 38/40 (95.0%) | 25/26 (96.2%) | 18/18 (100.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 19.6 s / 87.2 s ; 9.0 s / 14.0 s ; 39 ms / 56 ms (partly contended) |
| cascade[lfm+rules transcribe->rules]: labels on doubt, objects baseline | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 622 ms / 20.2 s ; 178 ms / 10.2 s ; 39 ms / 56 ms (partly contended) |

Secondary (all label cases incl. ambiguous / missing / non-sign, success = correct read or correct refusal):

| pipeline | parking all cases | shopping all cases |
|---|---|---|
| baseline | 55/55 (100.0%) | 22/30 (73.3%) |
| qwen | 53/55 (96.4%) | 29/30 (96.7%) |
| hybrid | 53/55 (96.4%) | 29/30 (96.7%) |
| lfm | 17/55 (30.9%) | 5/30 (16.7%) |
| lfm-hybrid | 18/55 (32.7%) | 5/30 (16.7%) |
| lfm+rules | 53/55 (96.4%) | 27/30 (90.0%) |
| lfm-router | 55/55 (100.0%) | 27/30 (90.0%) |
| cascade[qwen]: labels on doubt + object verify | 55/55 (100.0%) | 25/30 (83.3%) |
| cascade[qwen]: labels on doubt + objects in score band | 55/55 (100.0%) | 25/30 (83.3%) |
| cascade[lfm]: labels on doubt + object verify | 55/55 (100.0%) | 24/30 (80.0%) |
| cascade[lfm]: labels on doubt + objects in score band | 55/55 (100.0%) | 24/30 (80.0%) |
| cascade[lfm+rules]: labels on doubt + object verify | 55/55 (100.0%) | 24/30 (80.0%) |
| cascade[lfm+rules]: labels on doubt + objects in score band | 55/55 (100.0%) | 24/30 (80.0%) |
| qwen transcribe->rules (labels re-parsed; objects as qwen) | 54/55 (98.2%) | 28/30 (93.3%) |
| qwen-hybrid transcribe->rules (labels re-parsed; objects baseline) | 54/55 (98.2%) | 28/30 (93.3%) |
| cascade[qwen transcribe->rules]: labels on doubt, objects baseline | 55/55 (100.0%) | 24/30 (80.0%) |
| lfm transcribe->rules (labels re-parsed; objects as lfm) | 54/55 (98.2%) | 27/30 (90.0%) |
| lfm-hybrid transcribe->rules (labels re-parsed; objects baseline) | 54/55 (98.2%) | 27/30 (90.0%) |
| cascade[lfm transcribe->rules]: labels on doubt, objects baseline | 55/55 (100.0%) | 24/30 (80.0%) |
| lfm+rules transcribe->rules (labels re-parsed; objects as lfm+rules) | 53/55 (96.4%) | 27/30 (90.0%) |
| lfm+rules-hybrid transcribe->rules (labels re-parsed; objects baseline) | 53/55 (96.4%) | 27/30 (90.0%) |
| cascade[lfm+rules transcribe->rules]: labels on doubt, objects baseline | 55/55 (100.0%) | 24/30 (80.0%) |

- cascade[qwen]: labels on doubt + object verify: VLM called on parking 7/55, products 6/30, objects 74/162
- cascade[qwen]: labels on doubt + objects in score band: VLM called on parking 7/55, products 6/30, objects 45/162
- cascade[lfm]: labels on doubt + object verify: VLM called on parking 7/55, products 6/30, objects 74/162
- cascade[lfm]: labels on doubt + objects in score band: VLM called on parking 7/55, products 6/30, objects 45/162
- cascade[lfm+rules]: labels on doubt + object verify: VLM called on parking 7/55, products 6/30
- cascade[lfm+rules]: labels on doubt + objects in score band: VLM called on parking 7/55, products 6/30
- cascade[qwen transcribe->rules]: labels on doubt, objects baseline: VLM called on parking 7/55, products 6/30, objects 0/162
- cascade[lfm transcribe->rules]: labels on doubt, objects baseline: VLM called on parking 7/55, products 6/30, objects 0/162
- cascade[lfm+rules transcribe->rules]: labels on doubt, objects baseline: VLM called on parking 7/55, products 6/30, objects 0/162

'transcribe->rules' rows re-parse the VLM's recorded sign_lines / label_lines with the baseline's deterministic parsers (no OCR, no extra inference); objects are the VLM's own selections.

Cascade rows are composed from the two pipelines' measured per-case outputs on identical inputs; latency = baseline latency + VLM latency when the VLM is called. Not an end-to-end run.

## State transitions and workflow replays

| pipeline | transitions passed | workflow threads | replays | vision turn end-of-speech -> first audio p50 / p90 | replays passed | peak RSS python / VLM server MB |
|---|---|---|---|---|---|---|
| baseline (qwen_cpu_20261217) | 38/39 (97.4%) | 4 | 90 | 561 ms / 873 ms | 88/90 (97.8%) | 875.8 / - |
| qwen (qwen_cpu_20261217) | 38/39 (97.4%) | 4 | 15 | 25.5 s / 40.4 s | 15/15 (100.0%) | 625.9 / 6616.7 |
| hybrid (qwen_cpu_20261217) | 38/39 (97.4%) | 4 | 11 (partial: 11 of 15 planned replays; interrupted) | 27.1 s / 117.0 s | 11/11 (100.0%) | 646.0 / 6616.5 |
| baseline (lfm_cpu_20261217) | 38/39 (97.4%) | 4 | 90 | 616 ms / 1.1 s | 88/90 (97.8%) | 882.8 / - |
| baseline (lfm_cpu_20261217) | 38/39 (97.4%) | 1 | 90 | 778 ms / 1.8 s | 88/90 (97.8%) | 869.4 / - |
| lfm (lfm_cpu_20261217) | 16/39 (41.0%) | - | not measured (workflow job crashed: demo.py DB check on unsaved parking, fixed in b9e180e; not rerun) | - | - | - |
| lfm-hybrid (lfm_cpu_20261217) | 24/39 (61.5%) | - | not measured (workflow job crashed: demo.py DB check on unsaved parking, fixed in b9e180e; not rerun) | - | - | - |
| lfm-router (lfm_router_20261217) | 38/39 (97.4%) | 4 | 15 | 834 ms / 10.4 s (contended: C++ CPU work 19:07:54-19:11:07) | 15/15 (100.0%) | 771.7 / 2837.7 |
| lfm-router (lfm_router_20261217) | 38/39 (97.4%) | 1 | 11 (partial: 11 of 15 planned replays; interrupted) | 1.6 s / 34.9 s | 11/11 (100.0%) | 782.2 / 2836.9 |

Workflow labels: 'partial' = fewer completed replays than planned (run interrupted). lfm-router workflow t4 overlapped C++ CPU work from 19:07:54 to 19:11:07 IST, so it is **contended** and not a headline runtime.

## Standalone per-model timing (warm calls, fresh process per configuration)

| run | model / prompt | threads | n | p50 | p90 |
|---|---|---|---|---|---|
| lfm_cpu_20261217 | mobilenet_v3_small | 1 | 100 | 3 ms (clean) | 3 ms |
| lfm_cpu_20261217 | mobilenet_v3_small | 4 | 100 | 3 ms (clean) | 3 ms |
| lfm_cpu_20261217 | ppocrv5_det+rec | 1 | 100 | 290 ms (clean) | 297 ms |
| lfm_cpu_20261217 | ppocrv5_det+rec | 4 | 100 | 114 ms (clean) | 130 ms |
| lfm_cpu_20261217 | yolov8n | 1 | 100 | 74 ms (clean) | 76 ms |
| lfm_cpu_20261217 | yolov8n | 4 | 100 | 29 ms (clean) | 47 ms |
| lfm_cpu_20261217 | lfm3vl:object-match-v1 | 1 | 10 | 49.6 s (contended: C++ CPU work 18:43-19:00 IST) | 51.1 s |
| lfm_cpu_20261217 | lfm3vl:object-match-v1 | 4 | 20 | 13.4 s (clean) | 15.0 s |
| lfm_cpu_20261217 | lfm3vl:parking-v1 | 1 | 10 | 30.0 s (contended: C++ CPU work 18:43-19:00 IST) | 32.8 s |
| lfm_cpu_20261217 | lfm3vl:parking-v1 | 4 | 20 | 9.3 s (clean) | 9.9 s |
| lfm_cpu_20261217 | lfm3vl:product-v1 | 1 | 10 | 32.2 s (contended: C++ CPU work 18:43-19:00 IST) | 32.8 s |
| lfm_cpu_20261217 | lfm3vl:product-v1 | 4 | 20 | 10.2 s (clean) | 12.5 s |
| lfm_cpu_20261217 | lfm llama-server peak RSS | 4 | - | 3057 MB | |
| lfm_cpu_20261217 | lfm llama-server peak RSS | 1 | - | 3055 MB | |


## Live test on the user's own photos (observations, not committed)
- Baseline and lfm-router behaved the same way.
- The bottle and the phone were remembered and recalled across sessions, and the negative queries were rejected.
- "what did I ask you to remember?" and "have you seen this?" were not understood. This is an intent-parsing gap, not a perception gap.
- The van's plate and colour cannot be stored. OCR read "HP 66B 0716", but there is no vehicle memory, which is a design gap.

## Earlier experiment decisions (still valid)
- YOLOv8n stays the default detector. D-FINE-N's gain was measured on synthetic data.
- TinyCLIP is not adopted. FunctionGemma alone is not usable. The rules-first parser hybrid is optional.

## Conclusion
See docs/PIPELINE_DECISION.md.
