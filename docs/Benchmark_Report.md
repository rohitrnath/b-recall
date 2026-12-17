# B Recall — Benchmark Report

## Measurement conditions and caveats
- Hardware: Intel Xeon (8 physical / 8 logical cores), 16.8 GB RAM, Linux, Python 3.12.16. CPU only, batch size 1.
  Runtimes: ONNX Runtime 1.32.0 (CPU EP), ai-edge-litert 2.4.1 (XNNPACK), Vosk 0.3.45, piper-tts 1.9.2.
- **Shared VM caveat:** the box is shared with other workloads. The 1-minute load average recorded at benchmark
  start was 7.8 for the 1-thread run and 12.4 for the 4-thread run (reports/raw/environment_t*.json), and spot checks
  during the session showed 7.8–15.9. Latencies, especially p95 values, therefore include contention noise and
  should be read as indicative, not as clean isolated-CPU numbers. Each model was benchmarked in its own subprocess.
- Per-model: 10 warm-up + 100 timed runs (vision); 3 warm-up + 30 runs (speech). End-to-end: 3 warm-up + 30 runs per story.
- End-to-end time is measured from the end of the voice command (complete WAV available) to the first playable TTS
  chunk; human confirmation time is excluded because confirmations are separate turns.
- **Product accuracy caveat:** the price-extraction accuracy below was measured *after* two fixes (rupee-sign OCR
  repair and MRP→INR inference) that were designed while looking at the failures on this same 28-label test set.
  It is therefore tuned on the test set and optimistic. Before the fixes: price 75.0%, currency 62.5%.
- Test audio is Piper TTS output; parking signs and price labels are synthetic. No measurement was made on AR1.
- All table values come from reports/raw/*.json; reports/tables.md is regenerated from them by scripts/make_tables.py.
- **Follow-up (TinyCLIP / FunctionGemma):** see [Model_Comparison.md](Model_Comparison.md) and the section at the end.
  Peak RSS is now read from VmHWM (/proc/self/status): ru_maxrss survived fork+exec and made subprocess benchmarks
  report the parent's peak in peak_incremental_mb. The tables here use per-model latency and RSS-after-load, not that field;
  the end-to-end peak RAM figures were measured in-process and are unaffected.

## Table 1 — Model parameters and computational complexity
| Model | Parameters | MACs per inference | File size |
|---|---|---|---|
| YOLOv8n | 3,151,904 | 4,372.0 M (640×640) | 12.82 MB |
| MobileNetV3-small | 1,012,039 | 42.4 M (224×224) | 4.12 MB |
| PP-OCRv5 det | 1,171,745 | 2,934.9 M (544×960) | 4.82 MB |
| PP-OCRv5 rec | 1,941,669 | 660.5 M (48×320; 13 nodes unresolved) | 7.87 MB |
| Piper lessac medium | 15,650,556 | not measurable (dynamic shapes) | 63.2 MB |
| Vosk small-en-in 0.4 | not measurable (Kaldi nnet3) | not measurable | 56.7 MB |

![complexity](../reports/charts/model_complexity.png)

## Table 2 — Individual model runtime and memory consumption
| Model | Backend | Init ms | 1 thread mean / median / p95 (ms) | 4 threads mean / median / p95 (ms) | RSS added by load (MB) |
|---|---|---|---|---|---|
| YOLOv8n | ORT CPU | 73 | 76.16 / 70.30 / 132.14 | 31.28 / 26.40 / 54.82 | 83.4 |
| MobileNetV3-small | LiteRT CPU | 9 | 2.32 / 1.24 / 5.30 | 0.77 / 0.73 / 0.92 | 44.5 |
| PP-OCRv5 det | ORT CPU | 64 | 289.40 / 251.25 / 432.46 | 99.04 / 82.00 / 175.59 | 81.4 |
| PP-OCRv5 rec | ORT CPU | 50 | 7.59 / 7.56 / 7.83 | 5.17 / 5.14 / 5.32 | 86.8 |
| Vosk (restricted grammar) | Kaldi | 257 | 66.39 / 60.41 / 100.11 | 57.41 / 57.30 / 58.09 | 99.2 |
| Vosk (unrestricted) | Kaldi | 234 | 333.55 / 317.55 / 403.94 | 304.62 / 299.99 / 324.77 | 98.9 |
| Piper lessac medium | piper/ORT CPU | 379 | 267.46 / 241.81 / 360.44 | 281.31 / 254.53 / 446.39 | 118.2 |

Note: an earlier 4-thread run in this session gave higher 4-thread numbers (e.g. YOLOv8n 47.33 ms mean, PP-OCRv5 det
134.44 ms); the table uses the latest saved run (reports/raw/bench_models_t4.json). The difference is consistent with
varying load on the shared VM.

![model latency](../reports/charts/model_latency.png)
![model memory](../reports/charts/model_memory.png)

## Table 3 — End-to-end latency for each user story (ms, 30 runs)
| Story | Models invoked | 1 thread median / mean / p95 | 1 thread incl. full TTS median | 4 threads median / mean / p95 | 4 threads incl. full TTS median |
|---|---|---|---|---|---|
| Remember parking | embedder, OCR det, OCR rec | 1854 / 1901 / 2095 | 2041 | 854 / 871 / 951 | 936 |
| Recall parking | none (DB only) | 449 / 458 / 657 | 450 | 166 / 180 / 263 | 167 |
| Verify parking | OCR det, OCR rec | 1915 / 1961 / 2596 | 2172 | 763 / 773 / 875 | 838 |
| Register object | detector, embedder | 710 / 712 / 956 | 1173 | 339 / 346 / 398 | 487 |
| Recognize object | detector, embedder | 253 / 249 / 292 | 253 | 172 / 176 / 209 | 173 |
| Recall object | none (DB only) | 335 / 344 / 584 | 335 | 188 / 191 / 243 | 188 |
| Remember product price | embedder, OCR det, OCR rec | 642 / 686 / 1014 | 735 | 349 / 361 / 423 | 400 |
| Compare product price | embedder, OCR det, OCR rec | 579 / 563 / 660 | 783 | 324 / 337 / 425 | 503 |

Peak RSS of the end-to-end benchmark process: 946 MB (1 thread), 986 MB (4 threads). Demo runs peaked at 795–840 MB.

Largest stages at 4 threads (mean ms): remember parking — OCR detection 514, TTS 181, OCR recognition 128, ASR 70;
verify parking — OCR detection 513, TTS 158, ASR 69, OCR recognition 66; register object — TTS 259, ASR 94,
detection 86; compare price — TTS 277, OCR detection 102, ASR 78. Recall turns are ASR + TTS only.

![e2e](../reports/charts/e2e_latency.png)
![stages](../reports/charts/e2e_stage_breakdown.png)

## Table 4 — Accuracy and functional test results
| Metric | Split / condition | n | Result |
|---|---|---|---|
| Speech WER | restricted grammar, all | 310 utterances (1,397 words) | 4.8% |
| Speech WER | restricted, held-out phrases | 135 | 7.6% |
| Speech WER | restricted, SNR 10 dB | 70 | 7.7% |
| Intent accuracy | restricted, all / held-out | 310 / 135 | 91.0% / 83.7% |
| Entity accuracy | restricted, all / held-out | 124 / 54 entity utterances | 91.1% / 81.5% |
| Parking exact accuracy | multi-frame consensus | 52 cases | 92.3% (field CER 1.0%) |
| Parking exact accuracy | single frame (first) | 52 cases | 94.2% (field CER 1.5%) |
| Parking exact accuracy | single frame, all frames | 260 frames | 86.5% |
| Parking multiple numbers | ambiguity cases | 4 | 4/4 flagged |
| Product price accuracy | all (tuned, see caveat) | 28 labels | 92.9% |
| Product currency accuracy | all (tuned) | 28 | 91.7% |
| Product name / quantity / MRP accuracy | all | 28 | 92.9% / 92.9% / 92.9% |
| Product price accuracy | normal / hard (blur, dark) | 14 / 14 | 100.0% / 85.7% |
| Object recognition (known objects) | test split, YOLO crop, 3 refs | 132 queries (60 known, 72 unknown) | 68.3% |
| Object false acceptance rate | test split | 72 unknown | 23.6% |
| Object false rejection rate | test split | 60 known | 31.7% |
| Object overall accuracy / wrong identity | test split | 132 | 72.7% / 2 |
| Object FAR on similar-bottle distractors | distractors | 24 unknown | 20.8% |
| Object recognition, real photos, other view | real photos | 8 (3 known, 5 unknown) | 33.3% known recognition, FAR 0.0%, FRR 66.7% |
| Object recognition, real photos, augmented | real photos | 22 (17 known, 5 unknown) | 76.5% known recognition, FAR 0.0%, FRR 23.5% |
| Object recognition by condition | far / near | 22 / 22 | 10.0% / 80.0% known recognition |
| Object recognition by condition | bright / dark / viewpoint | 22 / 22 / 44 | 80.0% / 70.0% / 85.0% known recognition |
| Object calibration | calibration split | 108 queries (48 known, 60 unknown), 8 gallery objects | min_similarity 0.54, margin 0.0: FAR 0.0%, FRR 43.8%, accuracy 80.6% |
| Incorrect memory updates | demos (DB checks) | 7 DB checks | 0 |
| End-to-end task success | 3 demos | 25 turns | 100% (parking 7/7, object memory 11/11, price comparison 7/7) |
| pytest | full suite | 48 tests | 48 passed, 0 failed |

Object thresholds were selected on the disjoint calibration split and then applied unchanged to the test split.
The calibration split showed FAR 0.0%, but the test split showed FAR 23.6%: the threshold does not transfer well
to the test objects, which is a real weakness.

## Table 5 — Ablation experiment results
**Exp 1 — single-frame vs multi-frame OCR (parking, 52 cases)**
| Variant | Exact accuracy |
|---|---|
| Single frame (first frame) | 94.2% |
| Multi-frame consensus | 92.3% |
| Single frame over all 260 frames | 86.5% |

Consensus did not beat the first frame of each case on these synthetic signs (the reason was not investigated).
Multi-frame reading is kept because it flags conflicting frames and ambiguous multiple numbers.

**Exp 2 & 3 — cropping method and number of reference embeddings (object test split, 132 queries, threshold 0.54)**
| Configuration | Known recognition | FAR | FRR | Wrong identity | Overall |
|---|---|---|---|---|---|
| YOLO crop, 3 refs (default) | 68.3% | 23.6% | 31.7% | 2 | 72.7% |
| Guided centre crop, 3 refs | 28.3% | 1.4% | 71.7% | 0 | 66.7% |
| YOLO crop, 1 ref | 51.7% | 18.1% | 48.3% | 5 | 68.2% |
| Guided centre crop, 1 ref | 10.0% | 0.0% | 90.0% | 0 | 59.1% |

YOLO-based cropping and 3 reference views give the best known-object recognition; centre crops reject most known objects.

![object ablation](../reports/charts/object_ablation.png)

**Exp 4 — unrestricted vs restricted speech recognition (310 utterances)**
| Mode | WER | Intent accuracy | Entity accuracy | Mean latency |
|---|---|---|---|---|
| Restricted grammar | 4.8% | 91.0% | 91.1% | 59 ms |
| Unrestricted | 16.5% | 81.3% | 53.2% | 348 ms |

On held-out phrases intent accuracy is 83.7% restricted vs 88.1% unrestricted: the grammar helps overall but can
force unseen phrasings onto known phrases.

![speech](../reports/charts/speech_modes.png)

**Exp 5 — 1 vs 4 threads (model mean ms)**
| Model | 1 thread | 4 threads |
|---|---|---|
| YOLOv8n | 76.16 | 31.28 |
| MobileNetV3-small | 2.32 | 0.77 |
| PP-OCRv5 det | 289.40 | 99.04 |
| PP-OCRv5 rec | 7.59 | 5.17 |
| Vosk restricted | 66.39 | 57.41 |
| Vosk unrestricted | 333.55 | 304.62 |
| Piper | 267.46 | 281.31 |

End-to-end medians improved for every story from 1 to 4 threads (Table 3), e.g. remember parking 1854 → 854 ms.
Piper itself did not benefit from 4 threads in this run.

**Exp 6 — cosine similarity thresholds (test split, 3 refs; for illustration)**
| min_similarity | margin | FAR | FRR | Accuracy |
|---|---|---|---|---|
| 0.45 | 0.00 | 52.8% | 25.0% | 59.8% |
| 0.50 | 0.08 | 5.6% | 38.3% | 79.5% |
| 0.54 (calibrated; not a sweep point, nearest 0.55) | 0.00 | 23.6% (Table 4) | 31.7% (Table 4) | 72.7% (Table 4) |
| 0.55 | 0.00 | 22.2% | 31.7% | 73.5% |
| 0.60 | 0.00 | 9.7% | 33.3% | 79.5% |
| 0.60 | 0.08 | 0.0% | 45.0% | 79.5% |
| 0.65 | 0.00 | 2.8% | 43.3% | 78.8% |

The calibrated operating point (0.54, margin 0.0) favours not rejecting known objects on the calibration split, but on
the test split a higher threshold or a non-zero margin reduces false accepts at some cost in false rejects.
Because the selection criterion was fixed in advance on the calibration split, the deployed value remains 0.54.

![thresholds](../reports/charts/threshold_sweep.png)

**Exp 7 — memory database size (synthetic random 1024-d embeddings, 3 per object, 4-thread run)**
| Objects | Embeddings | Search median | SQLite index load | Index size |
|---|---|---|---|---|
| 10 | 30 | 0.016 ms | 0.4 ms | 0.12 MB |
| 100 | 300 | 0.050 ms | 2.3 ms | 1.23 MB |
| 1,000 | 3,000 | 4.066 ms | 58.1 ms | 12.29 MB |
| 10,000 | 30,000 | 4.296 ms | 494.1 ms | 122.88 MB |

Search is negligible compared with model inference; loading the index from SQLite at start-up is the cost that grows.

![db](../reports/charts/db_scale.png)

**Best balance:** 4 threads, restricted ASR grammar, YOLO object crop with 3 reference views, min_similarity 0.54 —
the configuration used by the demos. It gives the lowest end-to-end times of the measured options; object accuracy
remains the weakest point.

## Table 6 — CPU, GPU and HTP deployment recommendations
No GPU or HTP execution was performed in this project. AR1/HTP figures in this table are **published reference
numbers from the qdrant-glasses README (commit a5c0327), not measured here**.

| Model | Desktop CPU (measured, 4 threads) | GPU (Adreno / LiteRT GPU) | HTP (QNN) | Recommendation |
|---|---|---|---|---|
| YOLOv8n | 31.28 ms mean, FP32 | not measured | qdrant-glasses reports int8 YOLOv8n on Hexagon HTP at ~8 ms (published reference, different model build and device measurement) | Quantise to INT8 and try HTP first; keep CPU fallback. |
| MobileNetV3-small | 0.77 ms mean | not measured | not measured | Keep on CPU; already negligible. |
| PP-OCRv5 det | 99.04 ms mean; dominant stage | not measured | not measured | Fix input shape, INT8, evaluate HTP; reduce frames / resolution. |
| PP-OCRv5 rec | 5.17 ms mean | not measured | not measured | CPU is sufficient. |
| Vosk | 57.41 ms restricted | n/a | n/a | CPU; consider the platform's own ASR if available. |
| Piper | 281.31 ms mean | not measured | unlikely (dynamic graph) | CPU; cache common prompts / stream first chunk. |
| TinyCLIP ViT-8M vision (optional, measured follow-up) | 10.82 ms mean, FP32 ONNX (MobileNet same session: 0.94 ms) | qdrant-glasses: Adreno GPU delegate takes 198/490 ViT nodes (published reference) | qdrant-glasses: ViT on CPU ~200 ms; HTP takes 44/490 ViT nodes (published reference) | Not the default (same overall accuracy, ~11x latency); expect CPU execution on AR1. |

## Bottlenecks
1. PP-OCRv5 text detection on multi-frame parking captures (~0.5 s at 4 threads, ~1.4–1.6 s at 1 thread).
2. Piper synthesis (0.08–0.28 s of the time to first audio at 4 threads, more for long answers).
3. YOLOv8n (~86 ms in registration at 4 threads).
4. Cold-start model loading (Piper init 379 ms, Vosk 257 ms).

## Recommended optimisations
- OCR: run detection on the best-quality frame first and add frames only when confidence is low; lower the detector
  input resolution for close-up labels; INT8 quantisation.
- TTS: pre-synthesise fixed prompts ("Okay, I saved…") and stream the first sentence chunk.
- Objects: TinyCLIP was evaluated (Model_Comparison.md): same overall accuracy, lower FAR, higher FRR, ~11x latency at 4 threads.
  Next: instance-trained or fine-tuned embeddings, add a margin check; capture closer views (far objects: 10% known recognition).
- Load models at start-up in the background to hide init time.

## Limitations
Shared-VM latency noise; synthetic signs/labels and TTS audio; product accuracy tuned on the test set; object FAR/FRR
high; TinyCLIP and FunctionGemma evaluated in the follow-up (Model_Comparison.md); no AR1/GPU/HTP measurements.

## Follow-up — optional TinyCLIP and FunctionGemma (summary)
Full tables, caveats and the AR1 recommendation: [Model_Comparison.md](Model_Comparison.md).

| Item | Existing pipeline | Alternative |
|---|---|---|
| Object test split overall accuracy (YOLO crop, 3 refs) | MobileNetV3-small 72.7% | TinyCLIP 72.7% |
| Known recognition / FAR / FRR | 68.3% / 23.6% / 31.7% | 51.7% / 9.7% / 48.3% |
| Far objects: known recognition | 10% | 20% |
| Embedder latency, 4 threads, mean (same session) | 0.94 ms | 10.82 ms |
| Embedder RSS added | 45 MB | 102 MB |
| End-to-end register / recognize, 4 threads median | 294 / 173 ms | 347 / 181 ms |
| Intent accuracy, restricted ASR held-out | rules 83.7% | FunctionGemma 36.3%, hybrid 88.9% |
| Parser model size / RSS added | rules ~0 | FunctionGemma 291.56 MB / 441 MB |
| FunctionGemma tool call, 4 threads | — | 154 ms warm, 1245 ms cold (mean) |

![alt object accuracy](../reports/charts/alt_object_accuracy.png)
![alt parser accuracy](../reports/charts/alt_parser_accuracy.png)

## Follow-up — alternative object detectors (summary)
Full tables, caveats and recommendation: [Detector_Comparison.md](Detector_Comparison.md). YOLO27 is not released (Ultralytics:
"coming soon", early 2027), so YOLO26 is the newest YOLO used.

| Detector | COCO-subset mAP50-95 | Own-sample recall (IoU≥0.5) | Object memory overall (recalibrated) | 4-thread mean ms | 1-thread mean ms | RSS added MB | Licence |
|---|---|---|---|---|---|---|---|
| yolov8n (default) | 39.5% | 77.1% | 72.7% | 25.5 | 69.4 | 84 | AGPL-3.0 |
| yolo11n | 41.8% | 80.1% | 77.3% | 22.8 | 58.2 | 85 | AGPL-3.0 |
| yolo26n | 44.3% | 71.4% | 67.4% | 16.7 | 47.7 | 83 | AGPL-3.0 |
| yolo26s | 50.0% | 65.4% | 73.5% | 48.1 | 150.0 | 137 | AGPL-3.0 |
| dfine-n | 45.1% | 100.0% | 84.8% | 40.8 | 97.2 | 109 | Apache-2.0 |
| rtdetrv2-s | 50.1% | 100.0% | 85.6% | 118.4 | 409.7 | 241 | Apache-2.0 |
| rtdetr-l | 55.1% | 93.4% | 74.2% | 203.6 | 726.5 | 284 | AGPL-3.0 (Ultralytics weights) |

![detector accuracy](../reports/charts/det_accuracy.png)
![detector latency](../reports/charts/det_latency_memory.png)
