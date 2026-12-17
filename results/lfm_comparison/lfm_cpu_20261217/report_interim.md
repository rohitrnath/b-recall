# B Recall: LFM3-VL-2B pipeline vs baseline / Qwen3-VL / hybrid (INTERIM)

Status: INTERIM. Written 2026-12-17T08:57 UTC, 17 Dec 2026. The LFM run lfm_cpu_20261217 is still running (transitions, workflow and standalone timing phases).
Design-experiment runs are queued behind it. Every number below was computed from rows measured on this box (shared 8-core Xeon, no GPU, llama.cpp b13401 CPU, -ngl 0).

## Model
- **LFM3-VL-2B** by Liquid AI. This is the real model from the AI Hub page, not a substitute. Weights: LiquidAI/LFM3-VL-2B-GGUF, revision 1add221a5ea6c047fcf1eaaf2d247939d7cf8849, files LFM3-VL-2B-Q4_K_M.gguf (1.10 GB) and mmproj-LFM3-VL-2B-F16.gguf (0.38 GB). Licence: LFM Open License v1.0 ("lfm1.0").
- Runtime: the same pinned llama.cpp b13401 CPU llama-server as qwen (the model card says b12088 or newer is needed), with greedy decoding.
- LFM3-VL is a reasoning model. With thinking on, every smoke request hit max_tokens inside <think>, so thinking is off (chat_template_kwargs.enable_thinking=false). Qwen3-VL-4B-Instruct is a non-thinking model, so this keeps the comparison like for like.
- Prompts and schemas: the frozen v1 prompts, unchanged and untuned for LFM.

## Harness label bug (fixed)
In the smoke run and in the lfm objects rows of lfm_cpu_20261217, models_invoked reads ["qwen3vl"]. That label was hard-coded in the harness (_accuracy_objects). The model that actually ran was LFM3-VL-2B: the llama-server logs show `general.name = LFM3 VL 2B` and `-m models/lfm_vl/LFM3-VL-2B-Q4_K_M.gguf`, and the hub routes the "qwen" key to LfmPerception in lfm modes. The fix is commit 5d916a4. The lfm accuracy worker of the main run had already imported the old code, so its objects rows still carry the stale label. All later phases record "lfm3vl".

## lfm-router (design variant)
A new mode, opt-in only. Parking goes through the baseline OCR and rules. For shopping labels, LFM3-VL-2B only transcribes label_lines, and the baseline's deterministic product parser extracts the name, pack and price. Personal objects go through the baseline YOLOv8n and MobileNetV3. Why: the LFM transcription is accurate, but its JSON field filling and its object selection are poor. No OCR runs in the VLM label path, and model output never triggers a tool, SQL or a write.

## Smoke-test weaknesses (reported as seen)
- Object query obj13_60_viewpoint: LFM chose candidate 5, but the truth is 13.
- Product pr01: LFM transcribed "Example Coffee / 500 g / INR 499" correctly, but returned product="Example" and left every price field null.
- Parking: LFM set is_parking_sign=false while filling in floor, zone and bay. The validator rejects that as a conflict, so the app asks for clarification and writes nothing.

## Accuracy (4 threads, all cases; per-case latency from the accuracy phase)

**Latency caveat:** per-case accuracy latencies of every LFM row (lfm, lfm-hybrid, LFM variants and LFM cascades) were gathered while other jobs shared the CPU (from about 13:40 IST; several LFM runs overlapped from 14:27 to 14:36 IST) and are marked (contended). The Qwen run notes that another job shared the VM from about 10:29 IST. Runtime claims use only the isolated timing phases (workflow / standalone) below.

Story metrics: parking = exact floor/zone/bay/landmark on readable signs; shopping = name+pack+price+MRP exact on readable labels; objects = correct decision over known + unknown queries. untuned = excludes pr03, pr05, pr06, pr08, pr14, p09, p12 and the tuned object set (rows with tuned=false).

| pipeline | parking exact | parking untuned | shopping success | shopping untuned | objects overall | objects untuned | object false accepts | median / p90 per-case latency (parking, shopping, objects) |
|---|---|---|---|---|---|---|---|---|
| baseline | 48/48 (100.0%) | 40/40 (100.0%) | 20/26 (76.9%) | 15/18 (83.3%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 625 ms / 664 ms ; 151 ms / 165 ms ; 35 ms / 41 ms |
| qwen | 46/48 (95.8%) | 39/40 (97.5%) | 26/26 (100.0%) | 18/18 (100.0%) | 145/162 (89.5%) | 140/155 (90.3%) | 6/82 (7.3%) | 39.4 s / 43.6 s ; 23.5 s / 24.8 s ; 31.2 s / 32.6 s |
| hybrid | 46/48 (95.8%) | 39/40 (97.5%) | 26/26 (100.0%) | 18/18 (100.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 38.2 s / 58.4 s ; 22.8 s / 27.8 s ; 44 ms / 49 ms |
| lfm | 10/48 (20.8%) | 9/40 (22.5%) | 1/26 (3.8%) | 0/18 (0.0%) | 63/162 (38.9%) | 61/155 (39.4%) | 75/82 (91.5%) | 8.1 s / 16.2 s ; 9.1 s / 17.1 s ; 12.5 s / 14.5 s (contended) |
| lfm-hybrid | 10/45 (22.2%) | 9/37 (24.3%) | not measured | not measured | not measured | not measured | not measured | 8.4 s / 43.5 s ; not measured / not measured ; not measured / not measured (contended) |
| lfm-router | 48/48 (100.0%) | 40/40 (100.0%) | 7/8 (87.5%) | 6/6 (100.0%) | not measured | not measured | not measured | 930 ms / 1.1 s ; 55.5 s / 60.6 s ; not measured / not measured (contended) |
| cascade[qwen]: labels on doubt + object verify | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 131/162 (80.9%) | 127/155 (81.9%) | 1/82 (1.2%) | 627 ms / 36.9 s ; 153 ms / 23.9 s ; 43 ms / 31.7 s |
| cascade[qwen]: labels on doubt + objects in score band | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 137/162 (84.6%) | 133/155 (85.8%) | 8/82 (9.8%) | 627 ms / 36.9 s ; 153 ms / 23.9 s ; 36 ms / 31.8 s |
| cascade[lfm]: labels on doubt + object verify | 48/48 (100.0%) | 40/40 (100.0%) | 20/26 (76.9%) | 15/18 (83.3%) | 120/162 (74.1%) | 118/155 (76.1%) | 5/82 (6.1%) | 622 ms / 8.8 s ; 178 ms / 8.8 s ; 64 ms / 13.0 s (contended) |
| cascade[lfm]: labels on doubt + objects in score band | 48/48 (100.0%) | 40/40 (100.0%) | 20/26 (76.9%) | 15/18 (83.3%) | 106/162 (65.4%) | 102/155 (65.8%) | 35/82 (42.7%) | 622 ms / 8.8 s ; 178 ms / 8.8 s ; 44 ms / 12.7 s (contended) |
| qwen transcribe->rules (labels re-parsed; objects as qwen) | 47/48 (97.9%) | 39/40 (97.5%) | 26/26 (100.0%) | 18/18 (100.0%) | 145/162 (89.5%) | 140/155 (90.3%) | 6/82 (7.3%) | 39.4 s / 43.6 s ; 23.5 s / 24.8 s ; 31.2 s / 32.6 s |
| qwen-hybrid transcribe->rules (labels re-parsed; objects baseline) | 47/48 (97.9%) | 39/40 (97.5%) | 26/26 (100.0%) | 18/18 (100.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 39.4 s / 43.6 s ; 23.5 s / 24.8 s ; 35 ms / 41 ms |
| cascade[qwen transcribe->rules]: labels on doubt, objects baseline | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 627 ms / 36.9 s ; 153 ms / 23.9 s ; 35 ms / 41 ms |
| lfm transcribe->rules (labels re-parsed; objects as lfm) | 47/48 (97.9%) | 39/40 (97.5%) | 25/26 (96.2%) | 18/18 (100.0%) | 63/162 (38.9%) | 61/155 (39.4%) | 75/82 (91.5%) | 8.1 s / 16.2 s ; 9.1 s / 17.1 s ; 12.5 s / 14.5 s (contended) |
| lfm-hybrid transcribe->rules (labels re-parsed; objects baseline) | 47/48 (97.9%) | 39/40 (97.5%) | 25/26 (96.2%) | 18/18 (100.0%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 8.1 s / 16.2 s ; 9.1 s / 17.1 s ; 39 ms / 56 ms (contended) |
| cascade[lfm transcribe->rules]: labels on doubt, objects baseline | 48/48 (100.0%) | 40/40 (100.0%) | 22/26 (84.6%) | 17/18 (94.4%) | 120/162 (74.1%) | 116/155 (74.8%) | 17/82 (20.7%) | 622 ms / 8.8 s ; 178 ms / 8.8 s ; 39 ms / 56 ms (contended) |

Secondary (all label cases incl. ambiguous / missing / non-sign, success = correct read or correct refusal):

| pipeline | parking all cases | shopping all cases |
|---|---|---|
| baseline | 55/55 (100.0%) | 22/30 (73.3%) |
| qwen | 53/55 (96.4%) | 29/30 (96.7%) |
| hybrid | 53/55 (96.4%) | 29/30 (96.7%) |
| lfm | 17/55 (30.9%) | 5/30 (16.7%) |
| lfm-hybrid | 17/52 (32.7%) | not measured |
| lfm-router | 55/55 (100.0%) | 7/8 (87.5%) |
| cascade[qwen]: labels on doubt + object verify | 55/55 (100.0%) | 25/30 (83.3%) |
| cascade[qwen]: labels on doubt + objects in score band | 55/55 (100.0%) | 25/30 (83.3%) |
| cascade[lfm]: labels on doubt + object verify | 55/55 (100.0%) | 24/30 (80.0%) |
| cascade[lfm]: labels on doubt + objects in score band | 55/55 (100.0%) | 24/30 (80.0%) |
| qwen transcribe->rules (labels re-parsed; objects as qwen) | 54/55 (98.2%) | 28/30 (93.3%) |
| qwen-hybrid transcribe->rules (labels re-parsed; objects baseline) | 54/55 (98.2%) | 28/30 (93.3%) |
| cascade[qwen transcribe->rules]: labels on doubt, objects baseline | 55/55 (100.0%) | 24/30 (80.0%) |
| lfm transcribe->rules (labels re-parsed; objects as lfm) | 54/55 (98.2%) | 27/30 (90.0%) |
| lfm-hybrid transcribe->rules (labels re-parsed; objects baseline) | 54/55 (98.2%) | 27/30 (90.0%) |
| cascade[lfm transcribe->rules]: labels on doubt, objects baseline | 55/55 (100.0%) | 24/30 (80.0%) |

- cascade[qwen]: labels on doubt + object verify: VLM called on parking 7/55, products 6/30, objects 74/162
- cascade[qwen]: labels on doubt + objects in score band: VLM called on parking 7/55, products 6/30, objects 45/162
- cascade[lfm]: labels on doubt + object verify: VLM called on parking 7/55, products 6/30, objects 74/162
- cascade[lfm]: labels on doubt + objects in score band: VLM called on parking 7/55, products 6/30, objects 45/162
- cascade[qwen transcribe->rules]: labels on doubt, objects baseline: VLM called on parking 7/55, products 6/30, objects 0/162
- cascade[lfm transcribe->rules]: labels on doubt, objects baseline: VLM called on parking 7/55, products 6/30, objects 0/162

'transcribe->rules' rows re-parse the VLM's recorded sign_lines / label_lines with the baseline's deterministic parsers (no OCR, no extra inference); objects are the VLM's own selections.

Cascade rows are composed from the two pipelines' measured per-case outputs on identical inputs; latency = baseline latency + VLM latency when the VLM is called. Not an end-to-end run.

## State transitions and workflow replays

| pipeline | transitions passed | workflow threads | replays | vision turn end-of-speech -> first audio p50 / p90 | replays passed | peak RSS python / VLM server MB |
|---|---|---|---|---|---|---|
| baseline (qwen_cpu_20261217) | 38/39 (97.4%) | 4 | 90 | 561 ms / 873 ms | 88/90 (97.8%) | 875.8 / - |
| qwen (qwen_cpu_20261217) | 38/39 (97.4%) | 4 | 15 | 25.5 s / 40.4 s | 15/15 (100.0%) | 625.9 / 6616.7 |
| hybrid (qwen_cpu_20261217) | 38/39 (97.4%) | 4 | 11 | 27.1 s / 117.0 s | 11/11 (100.0%) | 646.0 / 6616.5 |

## Standalone per-model timing (warm calls, fresh process per configuration)

| run | model / prompt | threads | n | p50 | p90 |
|---|---|---|---|---|---|
| - | not measured | | | | |
