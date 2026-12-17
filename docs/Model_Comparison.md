# B Recall — Optional models compared with the existing pipeline

Follow-up to the delivered baseline: the optional models from spec §10, **TinyCLIP** as an alternative crop
embedder and **FunctionGemma** as an alternative intent / tool-call parser, measured against the existing
pipeline (MobileNetV3-small embedder, deterministic rules parser). Every number below comes from
\`reports/raw/*.json\`; nothing is estimated. The existing pipeline remains the default
(\`embedder.type: mobilenet_v3_small\`, \`agent.intent_parser: rules\`).

## Models and how they were obtained
| Role | Model | Source | Format / runtime | Licence |
|---|---|---|---|---|
| Baseline embedder (default) | MobileNetV3-small image embedder, 1024-d | MediaPipe model (manifest) | TFLite FP32, LiteRT / XNNPACK CPU | Apache-2.0 |
| Alternative embedder | TinyCLIP ViT-8M/16 image tower (8,276,992 params) + 3M-class text tower (15,169,024 params), 512-d | \`wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M\`, the smallest public TinyCLIP | ONNX FP32 opset 17 exported by \`scripts/export_tinyclip.py\` (33.22 MB vision, 60.72 MB text), ONNX Runtime CPU | MIT |
| Baseline parser (default) | deterministic rules over the 15 tools | this repo | Python | — |
| Alternative parser | FunctionGemma 270M IT (268,098,176 params) | official \`google/functiongemma-270m-it\` is **gated** (manual approval); used the ungated mirror \`ggml-org/functiongemma-270m-it-GGUF\`, file \`functiongemma-270m-it-q8_0.gguf\` (sha256 \`83940d4d…de5270\`) | GGUF Q8_0, 291.56 MB, llama-cpp-python 0.3.38 CPU | Gemma Terms of Use |

- TinyCLIP export parity vs PyTorch: max abs diff 1.8e-7 (vision), 2.4e-7 (text). Preprocessing: square pad → bicubic
  resize to 224 → CLIP mean/std. Complexity: vision 38.5 MMACs, text 171.1 MMACs (\`reports/raw/complexity_alt.json\`;
  MACs of attention/LayerNorm nodes are not counted: 81 and 7 unresolved nodes).
- Optional weights are re-downloadable: \`venv/bin/python -m b_recall setup --optional\` (URLs and SHA-256 in
  \`b_recall/config/models.json\` → \`optional_models\`), then export TinyCLIP with the export venv.
- FunctionGemma prompt: the GGUF's own chat template, developer turn with the 15 tool declarations (~787 tokens);
  the output \`call:NAME{arg:<escape>v<escape>}\` is parsed into an intent. The hybrid parser runs the rules first and
  calls FunctionGemma only when the rules return \`unknown\` (loaded lazily on the first such call).

## Measurement caveats
- Same shared VM as the baseline, but the alternative-model runs saw a **lower load average (about 1.4–7.3)** than the
  earlier baseline runs (about 7.8–15.9). For fairness the MobileNet embedder and the MobileNet end-to-end stories were
  re-measured in the same session ("same run"). Compare alternative vs baseline within these tables, not against the
  earlier tables in Benchmark_Report.
- Peak RSS is now read from \`VmHWM\` in \`/proc/self/status\`. The earlier \`ru_maxrss\` value survived fork+exec and reported
  the parent's peak in subprocess benchmarks.
- In the alternative end-to-end runs four configurations share one process, so the process peak is cumulative
  (TinyCLIP 905 MB, MobileNet 904 MB, FunctionGemma parser 1514 MB, hybrid 1513 MB at 4 threads). Use the isolated
  per-model RSS in the latency table for RAM comparisons.
- The rules parser was written for this command set, which is why it scores 100% on the reference text.
- Object samples: COIL-100 photos composited on backgrounds plus Wikimedia Commons photos; test audio is Piper TTS.

## 1. TinyCLIP vs MobileNetV3-small — object identification
Thresholds were recalibrated per encoder on the calibration split (min balanced error): MobileNetV3-small
min_similarity 0.54, margin 0.0; TinyCLIP min_similarity 0.81, margin 0.04 (calibration split: FAR 5.0%, FRR 37.5%,
accuracy 80.6%).

### Object identification accuracy (thresholds from the calibration split)

Each cell group: known-object recognition / FAR (unknown accepted) / FRR (known rejected) / overall accuracy / wrong identity.

| Setting | MN known | MN FAR | MN FRR | MN overall | MN wrong ID | TC known | TC FAR | TC FRR | TC overall | TC wrong ID |
|---|---|---|---|---|---|---|---|---|---|---|
| Test split, YOLO crop, 3 refs (default) (n=132) | 68.3% | 23.6% | 31.7% | 72.7% | 2 | 51.7% | 9.7% | 48.3% | 72.7% | 1 |
| Centre crop, 3 refs (n=132) | 28.3% | 1.4% | 71.7% | 66.7% | 0 | 55.0% | 8.3% | 45.0% | 75.0% | 0 |
| YOLO crop, 1 ref (n=132) | 51.7% | 18.1% | 48.3% | 68.2% | 5 | 43.3% | 16.7% | 56.7% | 65.2% | 4 |
| Centre crop, 1 ref (n=132) | 10.0% | 0.0% | 90.0% | 59.1% | 0 | 53.3% | 6.9% | 46.7% | 75.0% | 0 |
| Condition distance_far (n=22) | 10.0% | 16.7% | 90.0% | 50.0% | 0 | 20.0% | 0.0% | 80.0% | 63.6% | 1 |
| Condition distance_near (n=22) | 80.0% | 25.0% | 20.0% | 77.3% | 1 | 50.0% | 16.7% | 50.0% | 68.2% | 0 |
| Condition lighting_bright (n=22) | 80.0% | 8.3% | 20.0% | 86.4% | 0 | 50.0% | 16.7% | 50.0% | 68.2% | 0 |
| Condition lighting_dark (n=22) | 70.0% | 41.7% | 30.0% | 63.6% | 1 | 60.0% | 8.3% | 40.0% | 77.3% | 0 |
| Condition viewpoint (n=44) | 85.0% | 25.0% | 15.0% | 79.5% | 0 | 65.0% | 8.3% | 35.0% | 79.5% | 0 |
| Similar-bottle distractors (unknown only) (n=24) | 0.0% | 20.8% | 0.0% | 79.2% | 0 | 0.0% | 8.3% | 0.0% | 91.7% | 0 |
| Real photos, other view / unknown (n=8) | 33.3% | 0.0% | 66.7% | 75.0% | 0 | 0.0% | 20.0% | 100.0% | 50.0% | 0 |
| Real photos, augmented queries (n=22) | 76.5% | 0.0% | 23.5% | 81.8% | 0 | 82.4% | 20.0% | 17.6% | 81.8% | 1 |

Zero-shot text matching (TinyCLIP text tower only, bonus):
| Task | n | Accuracy |
|---|---|---|
| Category classification of test queries, 6 categories ("a photo of a {category}") | 132 | 61.4% |
| Text → instance retrieval over the 10 test gallery objects ("my {name}") | 10 | 50% (chance 10%) |
| Category classification of real photos, 5 categories | 44 | 79.5% |

Reading: with the default setting (YOLO crop, 3 refs) both encoders reach **72.7% overall**, but they trade errors
differently. TinyCLIP is more conservative: FAR 9.7% vs 23.6% (fewer unknown objects accepted as a registered one),
and it is better on far objects (known recognition 20% vs 10%, FAR 0% vs 16.7%) and dark lighting (overall 77.3% vs
63.6%). It rejects more known objects (FRR 48.3% vs 31.7%) and is weaker on near, bright and real other-view photos.
With guided centre crops TinyCLIP is clearly better (75.0% vs 66.7% / 59.1%), i.e. it tolerates background in the crop.

![object accuracy](../reports/charts/alt_object_accuracy.png)
![by condition](../reports/charts/alt_object_by_condition.png)

## 2. Runtime, size and memory (isolated process per model)
| Model | Threads | Mean ms | Median ms | p95 ms | RSS added by load MB | Peak RSS (VmHWM) MB | Init ms |
|---|---|---|---|---|---|---|---|
| mobilenet_v3_small | 1 | 1.26 | 1.23 | 1.43 | 45 | 78 | 9 |
| tinyclip_vision | 1 | 26.71 | 26.72 | 27.42 | 107 | 142 | 135 |
| tinyclip_text | 1 | 3.46 | 3.45 | 3.53 | 141 | 195 | 240 |
| FunctionGemma-270M Q8_0, cold | 1 | 4710.3 | 4684.0 | 4954.5 | 441 | 564 | 499 |
| FunctionGemma-270M Q8_0, warm | 1 | 665.5 | 622.2 | 843.2 | 441 | 564 | 499 |
| mobilenet_v3_small | 4 | 0.94 | 0.71 | 2.39 | 45 | 79 | 13 |
| tinyclip_vision | 4 | 10.82 | 10.10 | 13.72 | 102 | 137 | 121 |
| tinyclip_text | 4 | 1.69 | 1.66 | 1.87 | 141 | 195 | 226 |
| FunctionGemma-270M Q8_0, cold | 4 | 1244.7 | 1240.5 | 1333.3 | 441 | 564 | 475 |
| FunctionGemma-270M Q8_0, warm | 4 | 154.4 | 143.4 | 197.7 | 441 | 564 | 475 |

- 1 thread cold: prompt eval 4121 ms for 787.4 tokens (191 tok/s); generation 574 ms for 10.4 tokens (18.1 tok/s)
- 1 thread warm: prompt eval 109 ms for 10.4 tokens (95 tok/s); generation 545 ms for 10.4 tokens (19.1 tok/s)
- 4 thread cold: prompt eval 1097 ms for 787.4 tokens (718 tok/s); generation 137 ms for 10.4 tokens (76.0 tok/s)
- 4 thread warm: prompt eval 28 ms for 10.4 tokens (370 tok/s); generation 117 ms for 10.4 tokens (88.6 tok/s)

- TinyCLIP vision is about 21× (1 thread) / 11.5× (4 threads) slower than MobileNetV3-small per embedding and adds
  about 102–107 MB RSS vs 45 MB.
- FunctionGemma "warm" reuses the KV cache of the shared tool-declaration prefix (the realistic case when the model
  stays loaded); "cold" evaluates the full ~787-token prompt. During the intent evaluation (184 unique texts, 4 threads)
  FunctionGemma took a mean of 232.7 ms and a median of 157 ms per text.

![latency and memory](../reports/charts/alt_encoder_latency_memory.png)
![FunctionGemma latency](../reports/charts/alt_functiongemma_latency.png)

### End-to-end (end of voice command → first playable audio, median / p95 ms)
| Threads | Configuration | register object | recognize object | recall object |
|---|---|---|---|---|
| 1 | MobileNetV3-small (same run) (10 runs) | 417 / 433 | 188 / 196 | 144 / 157 |
| 1 | TinyCLIP (10 runs) | 543 / 595 | 218 / 223 | 151 / 167 |
| 4 | MobileNetV3-small (same run) (30 runs) | 294 / 334 | 173 / 211 | 147 / 157 |
| 4 | TinyCLIP (30 runs) | 347 / 372 | 181 / 190 | 147 / 200 |

Embedding stage (mean): 4 threads register 36.5 ms (TinyCLIP) vs 2.9 ms (MobileNet), recognize 12.2 vs 1.2 ms;
1 thread register 95.3 vs 5.5 ms, recognize 29.6 vs 1.8 ms. Recall object does not embed (database lookup only), so
it is unchanged.

Parser impact on end-to-end (median ms):
| Threads | Parser | recall parking | register object | compare price | agent_decision stage (mean, all stories) |
|---|---|---|---|---|---|
| 4 | FunctionGemma | 296 | 588 | 479 | 105–171 ms |
| 4 | Hybrid | 206 | 343 | 313 | 0.1–0.3 ms (rules handled all demo commands) |
| 1 | FunctionGemma | 630 | 1303 | 1020 | 347–572 ms |
| 1 | Hybrid | 199 | 409 | 461 | 0.1–0.2 ms |

The FunctionGemma parser misrouted several demo commands (register object → price reading, recognize → confirm,
recall object → clear parking, remember price → compare), so its per-story totals reflect the wrong tool as well as
the LLM time; the added \`agent_decision\` time is the reliable cost figure. The hybrid did not call the LLM on the
demo WAVs, so it adds no latency there, but it would add ~150–230 ms (4 threads, warm) on a command the rules cannot parse,
plus ~441 MB RSS once FunctionGemma is loaded.

## 3. FunctionGemma vs rules — intent and argument parsing
310 utterances per source; "heldout" = phrasings not used while writing the rules/grammar. Entity accuracy is
computed over utterances with object/location arguments.
| Source / split | n | Intent: rules | Intent: FunctionGemma | Intent: hybrid | Entity: rules | Entity: FunctionGemma | Entity: hybrid | Hybrid LLM call rate |
|---|---|---|---|---|---|---|---|---|
| reference text/all | 310 | 100.0% | 41.6% | 100.0% | 100.0% | 37.1% | 100.0% | 0.0% |
| reference text/dev | 175 | 100.0% | 48.0% | 100.0% | 100.0% | 40.0% | 100.0% | 0.0% |
| reference text/heldout | 135 | 100.0% | 33.3% | 100.0% | 100.0% | 33.3% | 100.0% | 0.0% |
| asr restricted/all | 310 | 91.0% | 42.9% | 93.2% | 91.1% | 36.3% | 96.8% | 9.0% |
| asr restricted/dev | 175 | 96.6% | 48.0% | 96.6% | 98.6% | 40.0% | 98.6% | 3.4% |
| asr restricted/heldout | 135 | 83.7% | 36.3% | 88.9% | 81.5% | 31.5% | 94.4% | 16.3% |
| asr unrestricted/all | 310 | 81.3% | 34.5% | 82.6% | 53.2% | 24.2% | 54.8% | 17.4% |
| asr unrestricted/dev | 175 | 76.0% | 34.9% | 78.3% | 50.0% | 22.9% | 52.9% | 22.9% |
| asr unrestricted/heldout | 135 | 88.1% | 34.1% | 88.1% | 57.4% | 25.9% | 57.4% | 10.4% |

Top FunctionGemma confusions on the reference text: register_object→remember_product_price (23),
recognize_object→confirm (23), recall_object→clear_parking (16), list_memories→remember_product_price (16),
remember_product_price→compare_product_price (16), confirm→unknown (16), cancel→confirm (16). FunctionGemma was used
zero-shot, without fine-tuning on this command set.

![parser accuracy](../reports/charts/alt_parser_accuracy.png)

## 4. Recommendation for AR1 (Snapdragon AR1 Gen 1, CPU; HTP availability not measured here)
- **Keep MobileNetV3-small as the default embedder.** Same overall accuracy as TinyCLIP on the default setting,
  better known-object recognition, ~11× lower latency at 4 threads and about half the added RAM. TinyCLIP is worth
  offering as an option (\`embedder.type: tinyclip\`) when false accepts matter more than missed recognitions
  (lower FAR, better far-object and dark-lighting results), when crops include background, or when text-to-image
  retrieval is wanted. On AR1 the CPU is slower than this Xeon and ViT graphs are poorly supported by the HTP
  (qdrant-glasses published reference: HTP takes 44/490 ViT nodes — not measured here), so TinyCLIP's latency gap
  would likely be larger on device.
- **Keep the rules parser as the default.** FunctionGemma alone reached only 33–48% intent accuracy and costs
  291.56 MB storage, ~441 MB RAM and 154 ms (4 threads, warm) to 665 ms (1 thread) per call. If an LLM fallback is
  wanted for freer phrasing, the **hybrid** is the best option measured: +5.2 points intent and +12.9 points entity
  accuracy over rules on held-out restricted-ASR phrasings, LLM invoked on 9–17% of utterances, no change on the
  reference text. Its memory cost and per-call latency make it a stretch for AR1 glasses; fine-tuning FunctionGemma
  on the command set would be needed before using it alone.

## 5. Object detectors
The detector comparison (YOLOv8n vs YOLO11n, YOLO26n/s, D-FINE-N, RT-DETRv2-S, RT-DETR-L) is in
[Detector_Comparison.md](Detector_Comparison.md).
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


## Reproducing
\`\`\`bash
venv/bin/python -m b_recall setup --optional            # TinyCLIP source + FunctionGemma GGUF (SHA-256 verified)
venv-export/bin/python scripts/export_tinyclip.py        # TinyCLIP ONNX + parity check (torch/transformers venv)
venv/bin/python -m b_recall calibrate --encoder tinyclip
venv/bin/python -m b_recall evaluate --encoder tinyclip
venv/bin/python -m b_recall evaluate --only intents
venv/bin/python -m b_recall benchmark --threads 4 --only alt e2e_alt
venv/bin/python scripts/make_charts.py
\`\`\`
Raw files: \`eval_objects.json\` (MobileNet), \`eval_objects_tinyclip.json\`, \`eval_intents.json\`, \`bench_alt_t{1,4}.json\`,
\`bench_e2e_alt_t{1,4}.json\`, \`complexity_alt.json\`, \`calibration_sweep_tinyclip.json\`.
