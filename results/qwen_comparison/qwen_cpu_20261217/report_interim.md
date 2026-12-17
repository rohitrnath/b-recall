> **INTERIM REPORT - RUN INCOMPLETE** (built 2026-12-17 11:01 IST).
> Accuracy cases done: baseline 247/247, qwen 247/247, hybrid 40/247.
> Finished jobs: accuracy/baseline, accuracy/qwen. Transitions, workflow replays and standalone timing are not done yet.
> Tables below contain only measured rows; missing modes/phases are absent, not zero. Rebuild: `python -m b_recall compare --report-only --run-id qwen_cpu_20261217` (overwrites report.md and drops this banner while the run is incomplete).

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
| hybrid | full | 39/40 (97.5%) | 0/0 (n/a) | 0/0 (n/a) | 0/40 (0.0%) | 1 | 0 | 38481 |
| hybrid | untuned | 32/32 (100.0%) | 0/0 (n/a) | 0/0 (n/a) | 0/32 (0.0%) | 0 | 0 | 38512 |
| hybrid | original fixtures | 39/40 (97.5%) | 0/0 (n/a) | 0/0 (n/a) | 0/40 (0.0%) | 1 | 0 | 38481 |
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
| objects coil false accept | full | 23.6% |  | -18.1 pp |
| objects coil false accept | untuned | 23.6% |  | -18.1 pp |
| objects coil overall | full | 72.7% |  | +16.7 pp |
| objects coil overall | untuned | 73.6% |  | +16.8 pp |
| objects coil top-1 known | full | 68.3% |  | +15.0 pp |
| objects coil top-1 known | untuned | 69.8% |  | +15.1 pp |
| parking exact | added glare cases | 100.0% |  | +0.0 pp |
| parking exact | full | 100.0% | -2.5 pp | -4.2 pp |
| parking exact | original fixtures | 100.0% | -2.5 pp | -4.4 pp |
| parking exact | untuned | 100.0% | +0.0 pp | -2.5 pp |
| products success | added glare cases | 100.0% |  | +0.0 pp |
| products success | full | 76.9% |  | +23.1 pp |
| products success | original fixtures | 75.0% |  | +25.0 pp |
| products success | untuned | 83.3% |  | +16.7 pp |

### Models that actually ran (routing)

| mode | story | models invoked (union over cases) | forbidden-model attempts |
|---|---|---|---|
| baseline | objects | detector, embedder | none |
| baseline | parking | ocr_det, ocr_rec | none |
| baseline | products | embedder, ocr_det, ocr_rec | none |
| hybrid | parking | qwen3vl | none |
| qwen | objects | qwen3vl | none |
| qwen | parking | qwen3vl | none |
| qwen | products | qwen3vl | none |

## Qwen internals (every Qwen request in this run)

Vision encode = mtmd vision-encoder forward pass (llama.cpp debug-log timestamps); image-token decode = LLM pass over the image tokens; prompt ms = llama.cpp prompt processing (includes both); TTFT measured client-side on the streamed response. Means over requests.

| task | threads | requests | preprocess | vision encode | image-token decode | prompt tokens | prompt ms | TTFT | output tokens | decode tok/s | time to validated JSON | total p50 / p95 | invalid | timeouts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| object_match | 4 | 162 | 42 | 10628 | 14561 | 1480 | 29613 | 29816 | 11 | 7.95 | 31689 | 31228 / 32813 | 0 | 1 |
| parking | 4 | 196 | 3 | 4933 | 3955 | 625 | 10989 | 11011 | 74 | 8.71 | 19578 | 19375 / 20411 | 0 | 0 |
| product | 4 | 30 | 3 | 4727 | 4080 | 659 | 11290 | 11316 | 102 | 8.28 | 23789 | 23455 / 25014 | 0 | 0 |

Invalid / failed responses by reason: timeout: 1

Not separately measurable with llama-server: vision-transformer vs projector split (reported together as vision encode).

## Paired comparison on identical cases

- parking: hybrid/baseline per-case latency ratio, median 62x (n=40)
- parking: qwen/baseline per-case latency ratio, median 63x (n=55)
- parking: 2 disagreements (baseline right / qwen wrong: 2; qwen right / baseline wrong: 0)
  - 'p09_b2_pillar14/hard_lowlight' truth={"landmark": "pillar 14", "expect": "read", "floor": "B2", "zone": null, "bay_raw": null, "bay": null} | baseline OK: {"floor": "B2", "zone": null, "bay_raw": null, "landmark": "pillar 14", "ambiguous": false} | qwen FAIL: {"floor": "B2", "zone": null, "bay_raw": "14", "landmark": "pillar 14", "ambiguous": false}
  - 'p13_conflict_047_vs_048/normal' truth={"floor": "B2", "zone": "C", "bay_raw": "047", "bay": 47, "landmark": null, "expect": "read"} | baseline OK: {"floor": "B2", "zone": "C", "bay_raw": "047", "landmark": null, "ambiguous": false} | qwen FAIL: {"floor": "B2", "zone": "C", "bay_raw": "048", "landmark": null, "ambiguous": false}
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
| unique cases baseline parking | all | 55 |
| unique cases baseline products | all | 30 |
| unique cases baseline objects | all | 162 |
| unique cases hybrid parking | all | 40 |
| unique cases qwen parking | all | 55 |
| unique cases qwen products | all | 30 |
| unique cases qwen objects | all | 162 |

Resume command (completes the specification counts in the same run directory; finished trials are skipped):

    python -m b_recall compare --backends baseline,qwen,hybrid --device cpu --threads 1,4 --warmup 10 --runs 100 --workflow-runs 30 --seed 42 --offline --run-id qwen_cpu_20261217

