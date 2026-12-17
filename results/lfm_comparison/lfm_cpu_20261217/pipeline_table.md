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
