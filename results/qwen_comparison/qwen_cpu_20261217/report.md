> ## FINAL-PARTIAL: run stopped by the user at 13:21 IST (17 Dec 2026)
>
> The comparison was stopped on request before every planned phase finished. Everything below comes from
> completed, measured trials only. Nothing missing has been estimated or filled in.
>
> | phase | status |
> |---|---|
> | accuracy, 4 threads: baseline / qwen / hybrid, all 247 unique cases each (55 parking, 30 products, 162 objects) | measured |
> | state transitions (yes / no / cancel / new command / 10 s expiry / restart / stale), 4 threads: all three modes | measured |
> | workflow replays, 4 threads: baseline 30 per story | measured |
> | workflow replays, 4 threads: qwen 5 per story (agreed minimum 5) | measured |
> | workflow replays, 4 threads: hybrid, planned 5 per story | **partial**: 4 parking, 4 object_memory, 3 price_comparison completed replays; interrupted mid-run. Shown for reference only, labelled partial |
> | standalone per-model timing, 4 threads (baseline 100 runs; Qwen 20 timed calls per prompt) | **not measured** |
> | workflow replays, 1 thread: baseline 30 per story | **not measured** |
> | standalone per-model timing, 1 thread (baseline 100 runs; Qwen 10 timed calls per prompt) | **not measured** |
> | Qwen workflow replays at 1 thread | not planned (agreed 0) |
>
> Latency figures in this report are per-case accuracy latencies and end-of-speech-to-first-audio workflow
> latencies recorded at 4 threads. There are no isolated per-model standalone timings (warmup + repeated runs).
> Another job shared the VM during part of the run (from about 10:29 IST), which may have affected timings.
> Resume command (only if the remaining phases are wanted): `python -m b_recall compare --backends baseline,qwen,hybrid --device cpu --threads 1,4 --warmup 10 --runs 100 --workflow-runs 30 --seed 42 --offline --run-id qwen_cpu_20261217 --qwen-runs-t4 20 --qwen-runs-t1 10 --qwen-warmup 2 --qwen-workflow-runs 5 --qwen-workflow-runs-t1 0`

# Qwen3-VL-4B vs baseline perception - run qwen_cpu_20261217

All numbers below are local measurements from this run on a desktop x86-64 CPU (no GPU, no Qualcomm hardware). Nothing here is AR1 / HTP / Adreno data.

## Environment

- CPU: Intel(R) Xeon(R) Processor (8 logical CPUs, ISA avx2, avx512f, avx512_vnni, amx_tile, amx_int8, amx_bf16), RAM 15.63 GB, Linux-6.12.115+-x86_64-with-glibc2.41, Python 3.12.16
- Qwen: Qwen/Qwen3-VL-4B-Instruct-GGUF@1cd86afb9a95 (Apache-2.0), LLM Q4_K_M, mmproj F16, context 4096, max tokens {'parking': 128, 'product': 160, 'object_match': 48}, prompts {'parking': 'parking-v1', 'product': 'product-v1', 'object_match': 'object-match-v1'}, decoding: temperature 0, top_k 1, seed 42, cache_prompt=false, --cache-ram 0, 1 slot, offload: -ngl 0 --no-mmproj-offload
- llama.cpp b13401 (e9be3d8), Release, GGML_NATIVE=ON, CPU only, LLAMA_CURL=OFF, LLAMA_OPENSSL=OFF, static
- Images: source frames {'parking_and_products': '1280x720 JPEG', 'objects': '1280x720 JPEG'}; Qwen label/scene longest side 896/896 px, reference tiles [224, 126] px; parking frames read by Qwen: up to 3 of 5 (early stop on 2 agreeing)
- Baseline precision: YOLOv8n FP32 ONNX, MobileNetV3-Small FP32 TFLite, PP-OCRv5 mobile det/rec FP32 ONNX

## Accuracy on unique cases (perception only, fixed commands, 4 threads)

Unique cases are counted once (decoding is deterministic); timing repetitions are reported separately. 'untuned' excludes every fixture inspected while the prompts were written (parking p01/p09/p12, products pr03/pr05/pr06/pr08/pr14, COIL object 13 and the first unknown query tried).

### Parking

| mode | subset | exact fields (readable signs) | multi-number sign flagged | non-sign correctly empty | avoidable refusals | wrong field values | clarifications | median latency ms |
|---|---|---|---|---|---|---|---|---|
| baseline | full | 48/48 (100.0%) | 4/4 (100.0%) | 3/3 (100.0%) | 0/48 (0.0%) | 4 | 0 | 625 |
| baseline | untuned | 40/40 (100.0%) | 0/0 (n/a) | 3/3 (100.0%) | 0/40 (0.0%) | 0 | 0 | 625 |
| baseline | original fixtures | 45/45 (100.0%) | 4/4 (100.0%) | 3/3 (100.0%) | 0/45 (0.0%) | 4 | 0 | 625 |
| baseline | added glare cases | 3/3 (100.0%) | 0/0 (n/a) | 0/0 (n/a) | 0/3 (0.0%) | 0 | 0 | 639 |
| hybrid | full | 46/48 (95.8%) | 4/4 (100.0%) | 3/3 (100.0%) | 0/48 (0.0%) | 2 | 0 | 38179 |
| hybrid | untuned | 39/40 (97.5%) | 0/0 (n/a) | 3/3 (100.0%) | 0/40 (0.0%) | 1 | 0 | 38017 |
| hybrid | original fixtures | 43/45 (95.6%) | 4/4 (100.0%) | 3/3 (100.0%) | 0/45 (0.0%) | 2 | 0 | 38248 |
| hybrid | added glare cases | 3/3 (100.0%) | 0/0 (n/a) | 0/0 (n/a) | 0/3 (0.0%) | 0 | 0 | 37666 |
| qwen | full | 46/48 (95.8%) | 4/4 (100.0%) | 3/3 (100.0%) | 0/48 (0.0%) | 2 | 0 | 39405 |
| qwen | untuned | 39/40 (97.5%) | 0/0 (n/a) | 3/3 (100.0%) | 0/40 (0.0%) | 1 | 0 | 39280 |
| qwen | original fixtures | 43/45 (95.6%) | 4/4 (100.0%) | 3/3 (100.0%) | 0/45 (0.0%) | 2 | 0 | 39471 |
| qwen | added glare cases | 3/3 (100.0%) | 0/0 (n/a) | 0/0 (n/a) | 0/3 (0.0%) | 0 | 0 | 39049 |

### Shopping labels

| mode | subset | identity (name+pack), all cases | price+currency+MRP exact (readable) | full success (readable) | conflict/missing handled | unsupported prices | clarifications | median latency ms |
|---|---|---|---|---|---|---|---|---|
| baseline | full | 26/30 (86.7%) | 22/26 (84.6%) | 20/26 (76.9%) | 2/4 (50.0%) | 2 | 0 | 151 |
| baseline | untuned | 17/20 (85.0%) | 16/18 (88.9%) | 15/18 (83.3%) | 2/2 (100.0%) | 0 | 0 | 151 |
| baseline | original fixtures | 24/28 (85.7%) | 20/24 (83.3%) | 18/24 (75.0%) | 2/4 (50.0%) | 2 | 0 | 152 |
| baseline | added glare cases | 2/2 (100.0%) | 2/2 (100.0%) | 2/2 (100.0%) | 0/0 (n/a) | 0 | 0 | 138 |
| hybrid | full | 30/30 (100.0%) | 26/26 (100.0%) | 26/26 (100.0%) | 3/4 (75.0%) | 1 | 0 | 22755 |
| hybrid | untuned | 20/20 (100.0%) | 18/18 (100.0%) | 18/18 (100.0%) | 1/2 (50.0%) | 1 | 0 | 24970 |
| hybrid | original fixtures | 28/28 (100.0%) | 24/24 (100.0%) | 24/24 (100.0%) | 3/4 (75.0%) | 1 | 0 | 22755 |
| hybrid | added glare cases | 2/2 (100.0%) | 2/2 (100.0%) | 2/2 (100.0%) | 0/0 (n/a) | 0 | 0 | 24970 |
| qwen | full | 30/30 (100.0%) | 26/26 (100.0%) | 26/26 (100.0%) | 3/4 (75.0%) | 1 | 0 | 23471 |
| qwen | untuned | 20/20 (100.0%) | 18/18 (100.0%) | 18/18 (100.0%) | 1/2 (50.0%) | 1 | 0 | 23560 |
| qwen | original fixtures | 28/28 (100.0%) | 24/24 (100.0%) | 24/24 (100.0%) | 3/4 (75.0%) | 1 | 0 | 23560 |
| qwen | added glare cases | 2/2 (100.0%) | 2/2 (100.0%) | 2/2 (100.0%) | 0/0 (n/a) | 0 | 0 | 21832 |

### Savings arithmetic from each mode's own readings (Decimal, Python)

| mode | previous -> current | expected saving / % | computed saving / % | correct |
|---|---|---|---|---|
| baseline | 499 -> 449 | 50 / 10.02 | 50 / 10.02 | yes |
| baseline | 180 -> 195 | -15 / 8.33 | -15 / 8.33 | yes |
| baseline | 0 -> 50 | -50 / n/a (zero previous) | -50 / None | yes |
| hybrid | 499 -> 449 | 50 / 10.02 | 50 / 10.02 | yes |
| hybrid | 180 -> 195 | -15 / 8.33 | -15 / 8.33 | yes |
| hybrid | 0 -> 50 | -50 / n/a (zero previous) | -50 / None | yes |
| qwen | 499 -> 449 | 50 / 10.02 | 50 / 10.02 | yes |
| qwen | 180 -> 195 | -15 / 8.33 | -15 / 8.33 | yes |
| qwen | 0 -> 50 | -50 / n/a (zero previous) | -50 / None | yes |

### Personal objects (anonymous-ID selection for qwen; calibrated cosine for baseline/hybrid)

| mode | set | subset | top-1 known | false accepts (unknown) | false rejects | wrong identity | abstentions (invalid output) | overall | median latency ms |
|---|---|---|---|---|---|---|---|---|---|
| baseline | coil_test | full | 41/60 (68.3%) | 17/72 (23.6%) | 17/60 (28.3%) | 2 | 0 | 96/132 (72.7%) | 35 |
| baseline | coil_test | untuned | 37/53 (69.8%) | 17/72 (23.6%) | 14/53 (26.4%) | 2 | 0 | 92/125 (73.6%) | 35 |
| baseline | real_photo | full | 1/3 (33.3%) | 0/5 (0.0%) | 2/3 (66.7%) | 0 | 0 | 6/8 (75.0%) | 35 |
| baseline | real_photo | untuned | 1/3 (33.3%) | 0/5 (0.0%) | 2/3 (66.7%) | 0 | 0 | 6/8 (75.0%) | 35 |
| baseline | real_aug | full | 13/17 (76.5%) | 0/5 (0.0%) | 4/17 (23.5%) | 0 | 0 | 18/22 (81.8%) | 33 |
| baseline | real_aug | untuned | 13/17 (76.5%) | 0/5 (0.0%) | 4/17 (23.5%) | 0 | 0 | 18/22 (81.8%) | 33 |
| baseline | all | full | 55/80 (68.8%) | 17/82 (20.7%) | 23/80 (28.8%) | 2 | 0 | 120/162 (74.1%) | 35 |
| baseline | all | untuned | 51/73 (69.9%) | 17/82 (20.7%) | 20/73 (27.4%) | 2 | 0 | 116/155 (74.8%) | 35 |
| hybrid | coil_test | full | 41/60 (68.3%) | 17/72 (23.6%) | 17/60 (28.3%) | 2 | 0 | 96/132 (72.7%) | 44 |
| hybrid | coil_test | untuned | 37/53 (69.8%) | 17/72 (23.6%) | 14/53 (26.4%) | 2 | 0 | 92/125 (73.6%) | 44 |
| hybrid | real_photo | full | 1/3 (33.3%) | 0/5 (0.0%) | 2/3 (66.7%) | 0 | 0 | 6/8 (75.0%) | 44 |
| hybrid | real_photo | untuned | 1/3 (33.3%) | 0/5 (0.0%) | 2/3 (66.7%) | 0 | 0 | 6/8 (75.0%) | 44 |
| hybrid | real_aug | full | 13/17 (76.5%) | 0/5 (0.0%) | 4/17 (23.5%) | 0 | 0 | 18/22 (81.8%) | 46 |
| hybrid | real_aug | untuned | 13/17 (76.5%) | 0/5 (0.0%) | 4/17 (23.5%) | 0 | 0 | 18/22 (81.8%) | 46 |
| hybrid | all | full | 55/80 (68.8%) | 17/82 (20.7%) | 23/80 (28.8%) | 2 | 0 | 120/162 (74.1%) | 44 |
| hybrid | all | untuned | 51/73 (69.9%) | 17/82 (20.7%) | 20/73 (27.4%) | 2 | 0 | 116/155 (74.8%) | 44 |
| qwen | coil_test | full | 50/60 (83.3%) | 4/72 (5.6%) | 9/60 (15.0%) | 1 | 1 | 118/132 (89.4%) | 31478 |
| qwen | coil_test | untuned | 45/53 (84.9%) | 4/72 (5.6%) | 7/53 (13.2%) | 1 | 1 | 113/125 (90.4%) | 31514 |
| qwen | real_photo | full | 3/3 (100.0%) | 1/5 (20.0%) | 0/3 (0.0%) | 0 | 0 | 7/8 (87.5%) | 27523 |
| qwen | real_photo | untuned | 3/3 (100.0%) | 1/5 (20.0%) | 0/3 (0.0%) | 0 | 0 | 7/8 (87.5%) | 27523 |
| qwen | real_aug | full | 16/17 (94.1%) | 1/5 (20.0%) | 1/17 (5.9%) | 0 | 0 | 20/22 (90.9%) | 25258 |
| qwen | real_aug | untuned | 16/17 (94.1%) | 1/5 (20.0%) | 1/17 (5.9%) | 0 | 0 | 20/22 (90.9%) | 25258 |
| qwen | all | full | 69/80 (86.2%) | 6/82 (7.3%) | 10/80 (12.5%) | 1 | 1 | 145/162 (89.5%) | 31238 |
| qwen | all | untuned | 64/73 (87.7%) | 6/82 (7.3%) | 8/73 (11.0%) | 1 | 1 | 140/155 (90.3%) | 31276 |

'coil_test' = COIL-100 object photographs composited on synthetic scenes (10 enrolled objects x 3 views; unknown queries include similar bottles); 'real_photo' = Wikimedia photographs (1 reference view, held-out objects as unknowns); 'real_aug' = synthetic augmentations of those photos. Baseline/hybrid latency here is per query with cached gallery vectors.

### Accuracy difference vs baseline (percentage points)

| metric | subset | baseline | hybrid | qwen |
|---|---|---|---|---|
| objects coil false accept | full | 23.6% | +0.0 pp | -18.1 pp |
| objects coil false accept | untuned | 23.6% | +0.0 pp | -18.1 pp |
| objects coil overall | full | 72.7% | +0.0 pp | +16.7 pp |
| objects coil overall | untuned | 73.6% | +0.0 pp | +16.8 pp |
| objects coil top-1 known | full | 68.3% | +0.0 pp | +15.0 pp |
| objects coil top-1 known | untuned | 69.8% | +0.0 pp | +15.1 pp |
| parking exact | added glare cases | 100.0% | +0.0 pp | +0.0 pp |
| parking exact | full | 100.0% | -4.2 pp | -4.2 pp |
| parking exact | original fixtures | 100.0% | -4.4 pp | -4.4 pp |
| parking exact | untuned | 100.0% | -2.5 pp | -2.5 pp |
| products success | added glare cases | 100.0% | +0.0 pp | +0.0 pp |
| products success | full | 76.9% | +23.1 pp | +23.1 pp |
| products success | original fixtures | 75.0% | +25.0 pp | +25.0 pp |
| products success | untuned | 83.3% | +16.7 pp | +16.7 pp |

### Models that actually ran (routing)

| mode | story | models invoked (union over cases) | forbidden-model attempts |
|---|---|---|---|
| baseline | objects | detector, embedder | none |
| baseline | parking | ocr_det, ocr_rec | none |
| baseline | products | embedder, ocr_det, ocr_rec | none |
| hybrid | objects | detector, embedder | none |
| hybrid | parking | qwen3vl | none |
| hybrid | products | qwen3vl | none |
| qwen | objects | qwen3vl | none |
| qwen | parking | qwen3vl | none |
| qwen | products | qwen3vl | none |

## State transitions and database effects (yes / no / cancel / new command / 10 s expiry / restart / stale photo)

Fixed text commands through the full agent (intent -> perception -> confirmation -> SQLite); memory state (active parking, objects + confirmed locations, products + latest price) is compared before/after every step.

| mode | script | steps passed | unintended writes | missing writes |
|---|---|---|---|---|
| baseline | object_story | 11/11 (100.0%) | 0 | 0 |
| baseline | parking_cancel | 2/2 (100.0%) | 0 | 0 |
| baseline | parking_confirm_restart_recall_verify | 8/9 (88.9%) | 0 | 0 |
| baseline | parking_expiry | 2/2 (100.0%) | 0 | 0 |
| baseline | parking_new_command | 3/3 (100.0%) | 0 | 0 |
| baseline | parking_no | 2/2 (100.0%) | 0 | 0 |
| baseline | shopping | 10/10 (100.0%) | 0 | 0 |
| hybrid | object_story | 11/11 (100.0%) | 0 | 0 |
| hybrid | parking_cancel | 2/2 (100.0%) | 0 | 0 |
| hybrid | parking_confirm_restart_recall_verify | 8/9 (88.9%) | 0 | 0 |
| hybrid | parking_expiry | 2/2 (100.0%) | 0 | 0 |
| hybrid | parking_new_command | 3/3 (100.0%) | 0 | 0 |
| hybrid | parking_no | 2/2 (100.0%) | 0 | 0 |
| hybrid | shopping | 10/10 (100.0%) | 0 | 0 |
| qwen | object_story | 11/11 (100.0%) | 0 | 0 |
| qwen | parking_cancel | 2/2 (100.0%) | 0 | 0 |
| qwen | parking_confirm_restart_recall_verify | 8/9 (88.9%) | 0 | 0 |
| qwen | parking_expiry | 2/2 (100.0%) | 0 | 0 |
| qwen | parking_new_command | 3/3 (100.0%) | 0 | 0 |
| qwen | parking_no | 2/2 (100.0%) | 0 | 0 |
| qwen | shopping | 10/10 (100.0%) | 0 | 0 |

Failed steps:

- baseline / parking_confirm_restart_recall_verify #5 'remember where i parked' -> "You parked on basement level two, zone C, near bay 047. This will replace your previous parking location. Should I remember this?" (expected one of ['check', 'disagreed', "couldn't read"]; db_ok=True, unintended_write=False)
- qwen / parking_confirm_restart_recall_verify #5 'remember where i parked' -> "You parked on basement level two, zone C, near bay 048. This will replace your previous parking location. Should I remember this?" (expected one of ['check', 'disagreed', "couldn't read"]; db_ok=True, unintended_write=False)
- hybrid / parking_confirm_restart_recall_verify #5 'remember where i parked' -> "You parked on basement level two, zone C, near bay 048. This will replace your previous parking location. Should I remember this?" (expected one of ['check', 'disagreed', "couldn't read"]; db_ok=True, unintended_write=False)

## Full WAV -> spoken reply replays (Vosk -> intent -> perception -> SQLite -> Piper)

Latency = end of spoken command to first playable reply audio (ms). 'confirmation' = yes/no round trip (no human delay); 'recall' = memory-only turns (camera off, no vision model).

| mode | threads | story | replays | turns passed | vision p50 / p95 | confirmation p50 | recall p50 | peak RSS python / qwen server MB |
|---|---|---|---|---|---|---|---|---|
| baseline | 4 | object_memory | 30 | 324/330 (98.2%) | 186 / 576 | 93 | 125 | 875.0 / - |
| baseline | 4 | parking | 30 | 210/210 (100.0%) | 784 / 1148 | 102 | 362 | 875.0 / - |
| baseline | 4 | price_comparison | 30 | 210/210 (100.0%) | 544 / 651 | 85 | - | 875.8 / - |
| hybrid | 4 | object_memory | 4 | 44/44 (100.0%) | 212 / 886 | 103 | 132 | 645.1 / - |
| hybrid | 4 | parking | 4 | 28/28 (100.0%) | 43692 / 133694 | 142 | 419 | 645.1 / 6616.5 |
| hybrid | 4 | price_comparison | 3 | 21/21 (100.0%) | 27149 / 117049 | 102 | - | 646.0 / 6569.8 |
| qwen | 4 | object_memory | 5 | 55/55 (100.0%) | 530 / 17691 | 99 | 145 | 620.6 / 6543.6 |
| qwen | 4 | parking | 5 | 35/35 (100.0%) | 39137 / 43104 | 105 | 417 | 620.6 / 6616.7 |
| qwen | 4 | price_comparison | 5 | 35/35 (100.0%) | 24975 / 25862 | 90 | - | 625.9 / 6569.9 |

## Qwen internals (every Qwen request in this run)

Vision encode = mtmd vision-encoder forward pass (llama.cpp debug-log timestamps); image-token decode = LLM pass over the image tokens; prompt ms = llama.cpp prompt processing (includes both); TTFT measured client-side on the streamed response. Means over requests.

| task | threads | requests | preprocess | vision encode | image-token decode | prompt tokens | prompt ms | TTFT | output tokens | decode tok/s | time to validated JSON | total p50 / p95 | invalid | timeouts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| object_match | 4 | 165 | 42 | 10532 | 14387 | 1466 | 29296 | 29499 | 11 | 7.97 | 31358 | 31222 / 32813 | 0 | 1 |
| parking | 4 | 262 | 3 | 4861 | 3953 | 625 | 11148 | 11170 | 75 | 8.68 | 19789 | 19334 / 20954 | 0 | 0 |
| product | 4 | 74 | 3 | 4717 | 4033 | 659 | 11254 | 11278 | 102 | 8.17 | 25676 | 23144 / 27766 | 0 | 0 |

Invalid / failed responses by reason: timeout: 1

Not separately measurable with llama-server: vision-transformer vs projector split (reported together as vision encode).

## Paired comparison on identical cases

- parking: hybrid/baseline per-case latency ratio, median 62x (n=55)
- parking: qwen/baseline per-case latency ratio, median 63x (n=55)
- parking: 2 disagreements (baseline right / qwen wrong: 2; qwen right / baseline wrong: 0)
  - 'p09_b2_pillar14/hard_lowlight' truth={"landmark": "pillar 14", "expect": "read", "floor": "B2", "zone": null, "bay_raw": null, "bay": null} | baseline OK: {"floor": "B2", "zone": null, "bay_raw": null, "landmark": "pillar 14", "ambiguous": false} | qwen FAIL: {"floor": "B2", "zone": null, "bay_raw": "14", "landmark": "pillar 14", "ambiguous": false}
  - 'p13_conflict_047_vs_048/normal' truth={"floor": "B2", "zone": "C", "bay_raw": "047", "bay": 47, "landmark": null, "expect": "read"} | baseline OK: {"floor": "B2", "zone": "C", "bay_raw": "047", "landmark": null, "ambiguous": false} | qwen FAIL: {"floor": "B2", "zone": "C", "bay_raw": "048", "landmark": null, "ambiguous": false}
- products: hybrid/baseline per-case latency ratio, median 153x (n=30)
- products: qwen/baseline per-case latency ratio, median 155x (n=30)
- products: 9 disagreements (baseline right / qwen wrong: 1; qwen right / baseline wrong: 8)
  - 'pr05_coffee_mrp_offer' truth={"expect": "read", "name": "Example Coffee", "qty": "500", "unit": "g", "price": "449", "currency": "INR", "mr | baseline FAIL: {"name": "Example Coffee", "quantity_value": "5E+2", "quantity_unit": "g", "price": "449", "currency": "INR", "mrp": "3550", "ambiguous": false} | qwen OK: {"name": "Example Coffee", "quantity_value": "500", "quantity_unit": "g", "price": "449", "currency": "INR", "mrp": "550", "ambiguous": false}
  - 'pr05_coffee_mrp_offer_hard' truth={"expect": "read", "name": "Example Coffee", "qty": "500", "unit": "g", "price": "449", "currency": "INR", "mr | baseline FAIL: {"name": "Example Coffee", "quantity_value": "5E+2", "quantity_unit": "g", "price": "449", "currency": "INR", "mrp": "7550", "ambiguous": false} | qwen OK: {"name": "Example Coffee", "quantity_value": "500", "quantity_unit": "g", "price": "449", "currency": "INR", "mrp": "550", "ambiguous": false}
  - 'pr06_coffee_multi_price' truth={"expect": "ambiguous", "name": "Example Coffee", "qty": "500", "unit": "g", "price": null, "currency": "INR", | baseline FAIL: {"name": "Example Coffee", "quantity_value": "5E+2", "quantity_unit": "g", "price": "499", "currency": "INR", "mrp": null, "ambiguous": true} | qwen OK: {"name": "Example Coffee", "quantity_value": "500", "quantity_unit": "g", "price": null, "currency": "INR", "mrp": null, "ambiguous": true}
  - 'pr06_coffee_multi_price_hard' truth={"expect": "ambiguous", "name": "Example Coffee", "qty": "500", "unit": "g", "price": null, "currency": "INR", | baseline FAIL: {"name": "Example Coffee", "quantity_value": "5E+2", "quantity_unit": "g", "price": "499", "currency": "INR", "mrp": null, "ambiguous": true} | qwen OK: {"name": "Example Coffee", "quantity_value": "500", "quantity_unit": "g", "price": null, "currency": "INR", "mrp": null, "ambiguous": true}
  - 'pr07_coffee_missing_price' truth={"expect": "missing_price", "name": "Example Coffee", "qty": "500", "unit": "g", "price": null, "currency": nu | baseline OK: {"name": "Example Coffee", "quantity_value": "5E+2", "quantity_unit": "g", "price": null, "currency": null, "mrp": null, "ambiguous": false} | qwen FAIL: {"name": "Example Coffee", "quantity_value": "500", "quantity_unit": "g", "price": "500", "currency": null, "mrp": null, "ambiguous": false}
  - 'pr11_sunrise_tea_180_hard' truth={"expect": "read", "name": "Sunrise Tea", "qty": "250", "unit": "g", "price": "180", "currency": "INR", "mrp": | baseline FAIL: {"name": "Sunrise", "quantity_value": "2.5E+2", "quantity_unit": "g", "price": null, "currency": null, "mrp": null, "ambiguous": false} | qwen OK: {"name": "Sunrise Tea", "quantity_value": "250", "quantity_unit": "g", "price": "180", "currency": "INR", "mrp": null, "ambiguous": false}
  - 'pr12_sunrise_tea_195_hard' truth={"expect": "read", "name": "Sunrise Tea", "qty": "250", "unit": "g", "price": "195", "currency": "INR", "mrp": | baseline FAIL: {"name": "Sunrise", "quantity_value": "2.5E+2", "quantity_unit": "g", "price": null, "currency": null, "mrp": null, "ambiguous": false} | qwen OK: {"name": "Sunrise Tea", "quantity_value": "250", "quantity_unit": "g", "price": "195", "currency": "INR", "mrp": null, "ambiguous": false}
  - 'pr13_daily_milk_hard' truth={"expect": "read", "name": "Daily Milk", "qty": "1000", "unit": "ml", "price": "68", "currency": "INR", "mrp": | baseline FAIL: {"name": "Daily Milk", "quantity_value": null, "quantity_unit": null, "price": "68", "currency": "INR", "mrp": null, "ambiguous": false} | qwen OK: {"name": "Daily Milk", "quantity_value": "1000", "quantity_unit": "ml", "price": "68", "currency": "INR", "mrp": null, "ambiguous": false}
  - 'pr14_crunchy_oats_hard' truth={"expect": "read", "name": "Crunchy Oats", "qty": "1000", "unit": "g", "price": "349.50", "currency": "INR", " | baseline FAIL: {"name": "Crunchy Oats", "quantity_value": null, "quantity_unit": null, "price": "349.50", "currency": "INR", "mrp": null, "ambiguous": false} | qwen OK: {"name": "Crunchy Oats", "quantity_value": "1000", "quantity_unit": "g", "price": "349.50", "currency": "INR", "mrp": null, "ambiguous": false}
- objects: hybrid/baseline per-case latency ratio, median 1x (n=162)
- objects: qwen/baseline per-case latency ratio, median 872x (n=162)
- objects: 45 disagreements (baseline right / qwen wrong: 10; qwen right / baseline wrong: 35)
  - 'coil_test|obj13_180_lighting_dark' truth=13 | baseline FAIL: pred=None | qwen OK: pred=13
  - 'coil_test|obj16_90_distance_far' truth=16 | baseline FAIL: pred=None | qwen OK: pred=16
  - 'coil_test|obj22_120_distance_near' truth=22 | baseline OK: pred=22 | qwen FAIL: pred=None
  - 'coil_test|obj31_120_distance_near' truth=31 | baseline OK: pred=31 | qwen FAIL: pred=None
  - 'coil_test|obj31_180_lighting_dark' truth=31 | baseline FAIL: pred=None | qwen OK: pred=31
  - 'coil_test|obj31_300_viewpoint' truth=31 | baseline FAIL: pred=None | qwen OK: pred=31
  - 'coil_test|obj31_90_distance_far' truth=31 | baseline FAIL: pred=None | qwen OK: pred=31
  - 'coil_test|obj33_180_lighting_dark' truth=null | baseline FAIL: pred=88 | qwen OK: pred=None
  - 'coil_test|obj33_300_viewpoint' truth=null | baseline FAIL: pred=88 | qwen OK: pred=None
  - 'coil_test|obj43_90_distance_far' truth=43 | baseline FAIL: pred=None | qwen OK: pred=43

## Trial counts vs specification

| item | specified | actual |
|---|---|---|
| replays baseline object_memory @ 4 thr | 30 | 30 |
| replays baseline parking @ 4 thr | 30 | 30 |
| replays baseline price_comparison @ 4 thr | 30 | 30 |
| replays hybrid object_memory @ 4 thr | 30 | 4 |
| replays hybrid parking @ 4 thr | 30 | 4 |
| replays hybrid price_comparison @ 4 thr | 30 | 3 |
| replays qwen object_memory @ 4 thr | 30 | 5 |
| replays qwen parking @ 4 thr | 30 | 5 |
| replays qwen price_comparison @ 4 thr | 30 | 5 |
| unique cases baseline parking | all | 55 |
| unique cases baseline products | all | 30 |
| unique cases baseline objects | all | 162 |
| unique cases hybrid parking | all | 55 |
| unique cases hybrid products | all | 30 |
| unique cases hybrid objects | all | 162 |
| unique cases qwen parking | all | 55 |
| unique cases qwen products | all | 30 |
| unique cases qwen objects | all | 162 |

FINAL-PARTIAL: phases absent from this table were **not measured** (standalone timing at 4 and 1 threads, baseline workflow at 1 thread); hybrid workflow rows are **partial** (interrupted). See the banner at the top.

Resume command (completes the specification counts in the same run directory; finished trials are skipped):

    python -m b_recall compare --backends baseline,qwen,hybrid --device cpu --threads 1,4 --warmup 10 --runs 100 --workflow-runs 30 --seed 42 --offline --run-id qwen_cpu_20261217

## Recommendations per story and one-VLM verdict (FINAL-PARTIAL, measured data only)

Scope: desktop x86-64 CPU, 4 threads, offline. Nothing here was measured on Qualcomm hardware. Standalone
per-model timing at 1 and 4 threads was not measured (run stopped).

### Summary table (4 threads)

| story | metric | subset | baseline | qwen | hybrid |
|---|---|---|---|---|---|
| parking | exact fields, readable signs | full | 48/48 (100%) | 46/48 (95.8%) | 46/48 (95.8%) |
| parking | exact fields, readable signs | untuned | 40/40 (100%) | 39/40 (97.5%) | 39/40 (97.5%) |
| parking | median per-case latency | full | 625 ms | 39,405 ms | 38,179 ms |
| shopping | full success, readable labels | full | 20/26 (76.9%) | 26/26 (100%) | 26/26 (100%) |
| shopping | full success, readable labels | untuned | 15/18 (83.3%) | 18/18 (100%) | 18/18 (100%) |
| shopping | identity (name+pack) | full / untuned | 26/30 / 17/20 | 30/30 / 20/20 | 30/30 / 20/20 |
| shopping | conflict/missing handled | full / untuned | 2/4 / 2/2 | 3/4 / 1/2 | 3/4 / 1/2 |
| shopping | median per-case latency | full | 151 ms | 23,471 ms | 22,755 ms |
| objects | overall correct | full | 120/162 (74.1%) | 145/162 (89.5%) | 120/162 (74.1%) |
| objects | overall correct | untuned | 116/155 (74.8%) | 140/155 (90.3%) | 116/155 (74.8%) |
| objects | false accepts, unknown objects | full | 17/82 (20.7%) | 6/82 (7.3%) | 17/82 (20.7%) |
| objects | median per-case latency | full | 35 ms | 31,238 ms | 44 ms |
| workflow parking | turns passed; vision-turn e2e p50 | - | 210/210; 784 ms (30 replays) | 35/35; 39,137 ms (5 replays) | 28/28; 43,692 ms (4 replays, partial) |
| workflow objects | turns passed; vision-turn e2e p50 | - | 324/330; 186 ms (30 replays) | 55/55; 530 ms over all vision turns, 16,221 ms on the recognition turn that calls Qwen (5 replays) | 44/44; 212 ms (4 replays, partial) |
| workflow shopping | turns passed; vision-turn e2e p50 | - | 210/210; 544 ms (30 replays) | 35/35; 24,975 ms (5 replays) | 21/21; 27,149 ms (3 replays, partial) |

Untuned = full set minus the fixtures inspected while writing the prompts (parking p01/p09/p12, products
pr03/pr05/pr06/pr08/pr14, COIL object 13 and the first unknown query tried).

### Parking: retain baseline
The baseline read every readable sign exactly (48/48 full, 40/40 untuned). Qwen and hybrid each made 2 wrong
field values: p09 low-light, where the pillar number was read as a bay, and p13, a conflicting 047-vs-048 sign
where Qwen/hybrid answered 048 while the baseline answered the labelled 047. Neither flagged the conflict, and
in the transition script none of the three modes flagged the p13 conflict (step failed in all modes, no write
happened because the pending action was not confirmed). Qwen/hybrid take about 62-63x the baseline latency per
case and about 39-44 s per spoken parking turn. Recommendation: **retain** the PP-OCRv5 baseline for parking.

### Shopping: replace labels with Qwen only if ~25 s per label turn is acceptable; otherwise hybrid as an optional accuracy mode
Qwen and hybrid read every readable label fully (26/26 full, 18/18 untuned) versus the baseline 20/26 and 15/18,
and identified every product (30/30 vs 26/30). On conflict/missing handling they were 3/4 vs 2/4 on the full set
but 1/2 vs 2/2 on the untuned subset, with one unsupported price. The gain costs about 153-155x latency
(about 23 s per label, about 25-27 s per spoken shopping turn vs 544 ms). Savings arithmetic was correct for
every mode. Recommendation: **retain baseline by default** for responsiveness; **hybrid (Qwen labels)** is the
accuracy option where a ~25 s answer is acceptable. Not a default replacement.

### Personal objects: retain baseline (YOLOv8n + MobileNetV3) for responsiveness; Qwen is more accurate
Qwen object matching was clearly more accurate: overall 145/162 vs 120/162 (untuned 140/155 vs 116/155), false
accepts 6/82 vs 17/82, and 35 disagreements in Qwen's favour vs 10 in the baseline's. It costs a median
31.2 s per query (872x), and its reference views live only in memory, so after a restart the user must show the
object again (observed in the qwen workflow replay: "I don't have reference views ... in this session").
One query timed out and was turned into a clarification. Hybrid uses the baseline object pipeline, so its object
accuracy equals the baseline. Recommendation: **retain** the baseline for objects; Qwen matching is an accuracy
option only if tens of seconds per query and re-enrolment after restart are acceptable.

### Workflows (spoken replays): retain baseline
All modes had zero unintended and zero missing writes in transitions and workflow replays. Qwen passed 125/125
workflow turns and hybrid 93/93 (partial), baseline 744/750 (6 failed turns in 2 object_memory replays, caused by
a speech-recognition miss). Transitions passed 38/39 steps in every mode, the one failure being the p13 conflict
step. But Qwen/hybrid vision turns take about 25-44 s for parking and shopping, against under 1.2 s for the
baseline. Recommendation: **retain baseline** for interactive use.

### Verdict: can one VLM replace all three vision components?
**No, not on this desktop CPU.** Qwen3-VL-4B can read labels and match objects, and it is more accurate than the
baseline on shopping labels and personal objects, with no loss of write safety (0 unintended writes) and no
hidden calls to the baseline models in qwen mode. It loses parking accuracy slightly (46/48 vs 48/48) and is
62x-872x slower per perception case, with about 6.5 GB peak RSS for the llama-server in addition to the Python
process. The measured evidence supports keeping the baseline pipeline and, optionally, offering hybrid mode
(Qwen for labels) where accuracy matters more than a response within about a second.

### Caveats
- Standalone per-model timings (baseline and Qwen, 1 and 4 threads) were not measured; hybrid workflow replays are partial.
- Qwen/hybrid workflow counts are 5 and 3-4 replays per story, vs 30 for the baseline.
- Parking signs and price labels are synthetic; object samples are COIL-100 composites plus Wikimedia photos.
- Latencies are from a shared VM; another job ran on it from about 10:29 IST.

