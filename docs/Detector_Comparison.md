# B Recall — Detector comparison (YOLOv8n vs YOLO11n, YOLO26n/s, D-FINE-N, RT-DETRv2-S, RT-DETR-L)

Follow-up to "Instead of YOLOv8 try better object detectors such as RT-DETR or YOLO27 and compare." Every number below
is measured on this machine and comes from `reports/raw/` (eval_detectors_coco.json, eval_detectors_samples.json,
bench_det_t{1,4}.json, bench_e2e_det_t{1,4}.json, complexity_det.json, flops_detr_torch.json). **YOLOv8n stays the default**
(`detector.type: yolov8n`); the others are selectable with `detector.type`.

## What exists today (checked 17 Dec 2026)
- **YOLO27 does not exist yet.** Ultralytics' own page (docs.ultralytics.com/models/yolo27) says "YOLO27 is coming soon …
  weights, code, and package support are unavailable. Launch is anticipated in early 2027". No other vendor's "YOLO27" was found.
- **Newest real Ultralytics release: YOLO26** (January 2026): DFL-free box regression and an end-to-end one-to-one
  head that runs without NMS. Used: YOLO26n (and YOLO26s as a larger variant), exported with the NMS-free head.
- **YOLO11n** as the previous-generation reference.
- **RT-DETR family:** Ultralytics RT-DETR-L (the smallest Ultralytics RT-DETR; "larger variant" here), RT-DETRv2-S (r18vd,
  Hugging Face transformers port) and **D-FINE-N** (nano; transformers port). DEIM was not added (D-FINE-N already covers
  the nano DETR point; DEIM checkpoints are not in transformers).

| Detector | Source | Licence | Source weights SHA-256 | Export |
|---|---|---|---|---|
| yolov8n | existing pipeline (b_recall/config/models.json, webml/yolov8n ONNX) | AGPL-3.0 (Ultralytics) | see models.json | existing ONNX |
| yolo11n | Ultralytics 8.4.244 asset yolo11n.pt (github.com/ultralytics/assets releases) | AGPL-3.0 (Ultralytics; commercial licence needed for closed-source use) | 0ebbc80d4a7680d1… | ONNX opset 17, 10.74 MB, raw head + NMS in our code |
| yolo26n | Ultralytics 8.4.244 asset yolo26n.pt (github.com/ultralytics/assets releases) | AGPL-3.0 (Ultralytics; commercial licence needed for closed-source use) | 9b09cc8bf347f0fc… | ONNX opset 17, 9.94 MB, NMS-free end-to-end output |
| yolo26s | Ultralytics 8.4.244 asset yolo26s.pt (github.com/ultralytics/assets releases) | AGPL-3.0 (Ultralytics; commercial licence needed for closed-source use) | 646f8bc3fe0a6568… | ONNX opset 17, 38.29 MB, NMS-free end-to-end output |
| dfine-n | huggingface.co/ustc-community/dfine-nano-coco (transformers 5.27.1) | Apache-2.0 | HF snapshot (transformers from_pretrained)… | ONNX opset 17, 15.45 MB, PyTorch parity max abs diff 2.2e-04 |
| rtdetrv2-s | huggingface.co/PekingU/rtdetr_v2_r18vd (transformers 5.27.1) | Apache-2.0 | HF snapshot (transformers from_pretrained)… | ONNX opset 17, 80.99 MB, PyTorch parity max abs diff 6.2e-05 |
| rtdetr-l | Ultralytics 8.4.244 asset rtdetr-l.pt (github.com/ultralytics/assets releases) | AGPL-3.0 (Ultralytics; commercial licence needed for closed-source use) | 6de60b10d4bc566f… | ONNX opset 17, 131.66 MB, NMS-free end-to-end output |

All models run on ONNX Runtime 1.32 CPU through `b_recall/vision/detector.py` (`make_detector`), alongside the YOLOv8n backend:
| Kind | Models | Pre-processing | Post-processing |
|---|---|---|---|
| yolo_raw | yolov8n, yolo11n | letterbox 640, RGB/255 | [1,84,8400] → class-wise NMS (IoU 0.45) |
| ultra_e2e | yolo26n, yolo26s | letterbox 640, RGB/255 | [1,1000,6] x1y1x2y2 score class → threshold only (NMS-free) |
| ultra_rtdetr | rtdetr-l | stretch resize 640 (Ultralytics scaleFill), RGB/255 | [1,300,6] normalised cxcywh, score, class → threshold only |
| hf_detr | dfine-n, rtdetrv2-s | bilinear stretch 640, RGB/255, no mean/std (RTDetrImageProcessor config) | sigmoid logits, top-300 over queries×classes, normalised cxcywh → threshold only |

Export: `venv-export/bin/python scripts/export_detectors.py` (opset 17; ultralytics 8.4.244, transformers 5.27.1, torch 2.16 CPU).
Each backend was checked on the shelf scene against exact ground-truth boxes (IoU 0.96–0.99 for all seven).

## Measurement caveats
- **COCO:** images.cocodataset.org was not reachable from this box (HTTP empty reply / TLS name mismatch), so COCO val2017 was
  taken from the Hugging Face mirror `detection-datasets/coco` (val shard 0). Subset = the first 500 image ids of that
  shard (same 500 images for every model), boxes converted to COCO format; the mirror has no `iscrowd` flag, so all boxes
  are scored as non-crowd. Settings: conf 0.001, max 300 detections, NMS IoU 0.7 for the NMS models. Absolute values
  therefore differ from official full-val numbers; the ranking between models is the meaningful part.
- **Own samples:** ground-truth boxes are recomputed exactly from the deterministic sample generator (COIL-100 object mask,
  scale and paste position), 301 boxes over 299 synthetic images. Real Wikimedia photos have no boxes and are not scored.
  Samples are synthetic composites, so the downstream gain may not transfer one-to-one to real glasses footage.
- **Latency:** shared VM. Load average 8.8 at the start of the 4-thread isolated run (decaying from the previous evaluation),
  1.1–9.0 during the 4-thread end-to-end run and 7.3→2.7 during the 1-thread end-to-end run. Each model was benchmarked in its own
  subprocess (10 warm-up + 100 runs; inference only, 640×640). Peak RSS from VmHWM.
- **GFLOPs:** from ONNX shape inference (2 × MACs). ONNX shape inference cannot resolve the deformable-attention graphs of
  the transformers exports (148 / 64 unresolved nodes), so D-FINE-N and RT-DETRv2-S GFLOPs come from torch.utils.flop_counter.

## 1. COCO val2017 subset (500 images, pycocotools)
| Detector | mAP50-95 | mAP50 | mAP75 | AP small | AP medium | AP large | AR@100 |
|---|---|---|---|---|---|---|---|
| yolov8n | 39.5% | 54.5% | 43.3% | 21.1% | 43.5% | 53.1% | 59.0% |
| yolo11n | 41.8% | 56.7% | 46.3% | 21.9% | 45.9% | 57.3% | 58.2% |
| yolo26n | 44.3% | 60.5% | 47.7% | 22.5% | 49.6% | 59.2% | 64.4% |
| yolo26s | 50.0% | 66.6% | 55.3% | 33.1% | 55.4% | 63.5% | 70.8% |
| dfine-n | 45.1% | 61.7% | 48.5% | 25.3% | 50.1% | 59.9% | 64.8% |
| rtdetrv2-s | 50.1% | 66.4% | 54.3% | 33.1% | 52.7% | 64.6% | 72.3% |
| rtdetr-l | 55.1% | 72.8% | 60.1% | 39.5% | 58.2% | 70.2% | 73.6% |

![accuracy](../reports/charts/det_accuracy.png)

## 2. Detection recall on our own object samples (operating threshold 0.25)
"Selected target" = the box the pipeline actually crops (`select_target`, ignoring person/furniture classes) has IoU ≥ 0.5 with the object.
| Detector | Recall (any box IoU≥0.5) | Selected target IoU≥0.5 | Mean best IoU | Far-object recall | Near | Dark | Bright | Viewpoint | Gallery views | Story scenes |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8n | 77.1% | 70.1% | 0.752 | 57.5% | 85.0% | 70.0% | 77.5% | 73.8% | 92.6% | 100.0% (n=7) |
| yolo11n | 80.1% | 75.2% | 0.783 | 70.0% | 82.5% | 82.5% | 92.5% | 81.2% | 74.1% | 71.4% (n=7) |
| yolo26n | 71.4% | 69.1% | 0.696 | 55.0% | 85.0% | 80.0% | 75.0% | 66.2% | 68.5% | 100.0% (n=7) |
| yolo26s | 65.4% | 63.8% | 0.642 | 50.0% | 67.5% | 72.5% | 72.5% | 66.2% | 61.1% | 85.7% (n=7) |
| dfine-n | 100.0% | 98.0% | 0.975 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% (n=7) |
| rtdetrv2-s | 100.0% | 98.0% | 0.982 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% (n=7) |
| rtdetr-l | 93.4% | 88.9% | 0.923 | 95.0% | 97.5% | 97.5% | 97.5% | 96.2% | 77.8% | 100.0% (n=7) |

The CNN detectors miss many COIL objects on plain backgrounds (they are often confident about no COCO class), especially far
ones; the pipeline then falls back to a guided centre crop. The DETR-family models find every object.

## 3. Downstream: object memory (MobileNetV3-small embeddings on each detector's crops, test split 132 queries, 3 refs)
Two threshold settings: the existing YOLOv8n-calibrated thresholds, and thresholds recalibrated on the calibration split for
each detector (same min balanced-error criterion; test split untouched).
| Detector | Thresholds | Known recognition | FAR | FRR | Overall | Wrong ID | Far: known / FAR / FRR | Crops from detector box |
|---|---|---|---|---|---|---|---|---|
| yolov8n | YOLOv8n-calibrated 0.54 / 0.0 | 68.3% | 23.6% | 31.7% | **72.7%** | 2 | 10.0% / 16.7% / 90.0% | 101/132 |
| yolov8n | recal. 0.54 / 0.0 | 68.3% | 23.6% | 31.7% | **72.7%** | 2 | 10.0% / 16.7% / 90.0% | 101/132 |
| yolo11n | YOLOv8n-calibrated 0.54 / 0.0 | 70.0% | 19.4% | 30.0% | **75.8%** | 2 | 20.0% / 16.7% / 80.0% | 115/132 |
| yolo11n | recal. 0.55 / 0.0 | 70.0% | 16.7% | 30.0% | **77.3%** | 2 | 20.0% / 16.7% / 80.0% | 115/132 |
| yolo26n | YOLOv8n-calibrated 0.54 / 0.0 | 61.7% | 19.4% | 38.3% | **72.0%** | 7 | 10.0% / 16.7% / 90.0% | 104/132 |
| yolo26n | recal. 0.45 / 0.04 | 66.7% | 31.9% | 33.3% | **67.4%** | 7 | 20.0% / 16.7% / 80.0% | 104/132 |
| yolo26s | YOLOv8n-calibrated 0.54 / 0.0 | 58.3% | 9.7% | 41.7% | **75.8%** | 1 | 10.0% / 8.3% / 90.0% | 90/132 |
| yolo26s | recal. 0.51 / 0.04 | 56.7% | 12.5% | 43.3% | **73.5%** | 0 | 10.0% / 16.7% / 90.0% | 90/132 |
| dfine-n | YOLOv8n-calibrated 0.54 / 0.0 | 83.3% | 23.6% | 16.7% | **79.5%** | 2 | 40.0% / 16.7% / 60.0% | 132/132 |
| dfine-n | recal. 0.57 / 0.0 | 83.3% | 13.9% | 16.7% | **84.8%** | 2 | 40.0% / 16.7% / 60.0% | 132/132 |
| rtdetrv2-s | YOLOv8n-calibrated 0.54 / 0.0 | 83.3% | 22.2% | 16.7% | **80.3%** | 2 | 40.0% / 16.7% / 60.0% | 132/132 |
| rtdetrv2-s | recal. 0.55 / 0.06 | 78.3% | 8.3% | 21.7% | **85.6%** | 0 | 30.0% / 8.3% / 70.0% | 132/132 |
| rtdetr-l | YOLOv8n-calibrated 0.54 / 0.0 | 68.3% | 20.8% | 31.7% | **74.2%** | 6 | 30.0% / 8.3% / 70.0% | 128/132 |
| rtdetr-l | recal. 0.53 / 0.02 | 70.0% | 22.2% | 30.0% | **74.2%** | 6 | 30.0% / 16.7% / 70.0% | 128/132 |

## 4. Size, complexity, CPU latency and memory (isolated process, inference only)
| Detector | Architecture / head | Params (ONNX) | GFLOPs @640 | ONNX MB | 1 thread mean / p95 ms | 4 threads mean / p95 ms | RSS added MB | Peak RSS MB | Init ms (4t) |
|---|---|---|---|---|---|---|---|---|---|
| yolov8n | CNN, anchor-free + DFL, NMS | 3.15 M | 8.74 | 12.82 | 69.4 / 72.4 | 25.5 / 28.2 | 84 | 167 | 84 |
| yolo11n | CNN (C3k2/C2PSA), DFL, NMS | 2.66 M | 6.54 | 10.74 | 58.2 / 61.6 | 22.8 / 24.6 | 85 | 184 | 105 |
| yolo26n | CNN, DFL-free, end-to-end one-to-one head (NMS-free) | 2.45 M | 5.48 | 9.94 | 47.7 / 49.9 | 16.7 / 17.5 | 83 | 177 | 102 |
| yolo26s | as YOLO26n, S scale | 9.54 M | 20.93 | 38.29 | 150.0 / 153.7 | 48.1 / 56.1 | 137 | 274 | 170 |
| dfine-n | HGNetv2 + hybrid encoder + deformable decoder, NMS-free | 3.75 M | 7.43 (torch counter) | 15.45 | 97.2 / 100.8 | 40.8 / 45.0 | 109 | 206 | 292 |
| rtdetrv2-s | ResNet18-vd + hybrid encoder + deformable decoder, NMS-free | 20.16 M | 61.51 (torch counter) | 80.99 | 409.7 / 418.9 | 118.4 / 123.4 | 241 | 358 | 392 |
| rtdetr-l | HGNetv2-L + hybrid encoder + deformable decoder, NMS-free | 32.83 M | 105.6 | 131.66 | 726.5 / 747.4 | 203.6 / 212.2 | 284 | 458 | 511 |

![latency](../reports/charts/det_latency_memory.png)
![pareto](../reports/charts/det_pareto.png)

## 5. End-to-end latency (end of voice command → first playable audio, ms)
Stories that use the detector (register: 3 frames, recognize: 1 frame) plus verify-parking as a control (OCR only, no detector).
| Detector | Threads (runs) | register object median / p95 | detection stage, register (3 frames, mean) | recognize object median / p95 | detection stage, recognize | verify parking median / p95 (no detector; control) |
|---|---|---|---|---|---|---|
| yolov8n | 4 (30) | 328 / 374 | 83 | 178 / 210 | 28 | 704 / 728 |
| yolo11n | 4 (30) | 303 / 324 | 72 | 168 / 180 | 25 | 715 / 766 |
| yolo26n | 4 (30) | 269 / 291 | 54 | 152 / 160 | 18 | 704 / 745 |
| yolo26s | 4 (30) | 354 / 372 | 137 | 185 / 202 | 47 | 673 / 708 |
| dfine-n | 4 (30) | 302 / 356 | 128 | 178 / 204 | 42 | 691 / 707 |
| rtdetrv2-s | 4 (30) | 590 / 721 | 369 | 281 / 360 | 127 | 748 / 894 |
| rtdetr-l | 4 (30) | 800 / 836 | 621 | 358 / 379 | 212 | 746 / 882 |
| yolov8n | 1 (10) | 439 / 478 | 209 | 187 / 205 | 70 | 1532 / 1538 |
| yolo11n | 1 (10) | 397 / 443 | 182 | 186 / 193 | 62 | 1512 / 1576 |
| yolo26n | 1 (10) | 348 / 381 | 147 | 161 / 188 | 50 | 1521 / 1562 |
| yolo26s | 1 (10) | 698 / 711 | 460 | 283 / 297 | 156 | 1475 / 1507 |
| dfine-n | 1 (10) | 452 / 456 | 284 | 212 / 227 | 95 | 1489 / 1524 |
| rtdetrv2-s | 1 (10) | 1454 / 1478 | 1231 | 569 / 591 | 420 | 1493 / 1518 |
| rtdetr-l | 1 (10) | 2317 / 2361 | 2137 | 836 / 850 | 718 | 1526 / 1547 |

## 6. INT8 / HTP friendliness for Snapdragon AR1 (analysis, not measured on device)
| Detector | Notes for QNN / HTP INT8 |
|---|---|
| YOLOv8n / YOLO11n | Plain conv + SiLU graph, well supported on HTP. DFL head and NMS stay on CPU; INT8 of the box branch needs care. YOLO11 adds a small attention block (C2PSA). |
| YOLO26n / YOLO26s | Conv graph, **DFL-free and NMS-free**: the whole network including the top-k one-to-one head can be exported as one fixed-shape graph, the most HTP- and INT8-friendly option here. |
| D-FINE-N, RT-DETRv2-S, RT-DETR-L | CNN backbone + transformer encoder/decoder with **multi-scale deformable attention** (grid_sample / gather with data-dependent sampling locations) and top-k query selection. Deformable sampling is generally not accelerated on HTP and falls back to CPU, splitting the graph; attention softmax and LayerNorm are INT8-sensitive. Expect backbone on HTP, decoder on CPU, unless a deformable-free variant is used. |

## 7. Recommendation
- **Accuracy:** D-FINE-N is the clear accuracy winner for our use: 100% recall on our object samples (YOLOv8n 77.1%),
  object-memory overall accuracy 79.5% with the existing thresholds and 84.8% recalibrated (YOLOv8n 72.7%), far-object known
  recognition 40% vs 10%, COCO-subset mAP50-95 45.1% vs 39.5%, Apache-2.0 instead of AGPL-3.0, at 40.8 ms vs 25.5 ms per
  inference (4 threads) and +25 MB RSS. End-to-end register/recognize medians stay in the same range (302 / 178 ms vs 328 / 178 ms
  at 4 threads; the remaining stages dominate). RT-DETRv2-S is equally strong on our samples but 4.6× slower than YOLOv8n.
- **Speed / AR1 deployability:** YOLO26n is the fastest (16.7 ms at 4 threads, 47.7 ms at 1 thread), +4.8 points COCO mAP over
  YOLOv8n and the most HTP-friendly (NMS-free, DFL-free), but on our synthetic samples it finds fewer objects (71.4% recall)
  and downstream accuracy does not improve (72.0%).
- **Default:** kept **YOLOv8n** in this commit. The downstream data favours D-FINE-N, but switching the default also needs:
  recalibrating the MobileNet thresholds on D-FINE crops (0.57 / 0.0), re-running the demos and their expected responses, and
  confirming on real glasses images, because the gain is measured on synthetic composites. On AR1 its deformable decoder
  would likely run on CPU. Suggested path: make D-FINE-N the default for the CPU build after a check on real captures, and keep
  YOLO26n as the HTP/INT8 candidate. RT-DETR-L (105.6 GFLOPs, 204 ms at 4 threads) is not suitable for AR1.

## Reproducing
~~~bash
venv-export/bin/python scripts/export_detectors.py                       # ONNX exports into models/detectors/
venv/bin/python -m b_recall.benchmarks.detectors --only coco --out eval_detectors_coco.json
venv/bin/python -m b_recall.benchmarks.detectors --only samples --out eval_detectors_samples.json
venv/bin/python -m b_recall benchmark --threads 4 --only det e2e_det      # and --threads 1 (--e2e-runs 10)
venv-export/bin/python scripts/torch_flops_detr.py reports/raw/flops_detr_torch.json
venv/bin/python scripts/make_charts.py && venv/bin/python scripts/make_detector_grids.py
~~~
Side-by-side overlays: reports/visual_eval/detectors/index.html (24 grids, gitignored); previews in reports/detector_preview/.
