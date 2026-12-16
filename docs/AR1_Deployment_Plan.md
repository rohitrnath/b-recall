# B Recall — Qualcomm Snapdragon AR1 Gen 1 Deployment Plan

Status: **plan only.** Nothing in this project has been executed on AR1, Hexagon HTP or Adreno hardware.
All measured numbers quoted here are desktop x86 CPU measurements. AR1 figures are **published reference numbers
from the qdrant-glasses README (commit a5c0327), not measured by us**, and any other AR1 figure is an
**unverified estimate**.

## 1. Target
- Device: Lenskart B glasses, Snapdragon AR1 Gen 1 (Hexagon HTP, Adreno GPU, ARM CPU), Android-based.
- Constraints: offline, batch 1, low power, camera and microphone privacy, small RAM budget.
- Desktop baseline: peak RSS 986 MB with all models loaded in the benchmark process; model files ~187 MB.

## 2. Runtime options (backend abstraction already in b_recall/runtime)
| Backend | Status in repo | Intended use on AR1 |
|---|---|---|
| ONNX Runtime CPU | implemented, measured on x86 | baseline / fallback on ARM CPU (needs ARM64 build) |
| LiteRT CPU (XNNPACK) | implemented, measured on x86 | MobileNetV3 embedder |
| ONNX Runtime QNN EP (HTP) | placeholder, raises BackendUnavailable, loud fallback | INT8 YOLOv8n, possibly OCR detector |
| ONNX Runtime QNN EP (GPU backend, Adreno) | placeholder | experiment only |
| LiteRT GPU delegate | placeholder | experiment only |

Reference: https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html

## 3. Per-model plan
| Model | Current contract | Proposed AR1 contract | HTP suitability | Risks |
|---|---|---|---|---|
| YOLOv8n | ONNX FP32, static [1,3,640,640] | INT8 QDQ ONNX, static shape | Good: CNN, static. qdrant-glasses reports int8 YOLOv8n ~8 ms on HTP (published reference) | QDQ export and calibration set needed; decode/NMS on CPU |
| MobileNetV3-small | TFLite FP32, [1,224,224,3] | keep FP32 on CPU, or INT8 TFLite | Possible; little to gain (0.77 ms desktop) | INT8 may shift cosine similarities → recalibrate threshold |
| PP-OCRv5 det | ONNX FP32, dynamic H/W | fixed shape (e.g. 544×960 or smaller), INT8 | Moderate: Resize/ConvTranspose in DB head | dynamic shapes prevent HTP compilation; CPU fallback partitions |
| PP-OCRv5 rec | ONNX FP32, dynamic width | width buckets (e.g. 320), INT8 or FP16 | Moderate: attention neck | many short crops → per-call overhead |
| Piper | ONNX FP32, dynamic length | CPU | Poor: 2,755 nodes, dynamic, sampling ops | graph partitioning overhead |
| Vosk | Kaldi | ARM64 CPU build of Vosk | n/a | memory of decoding graphs |

Published reference context (qdrant-glasses README): the CLIP/ViT embedder runs on the AR1 CPU at ~200 ms per crop,
and the HTP takes only 44 of a ViT's 490 graph nodes, so transformer embedders such as TinyCLIP should be planned
for CPU execution on AR1.

## 4. Steps
1. **Port runtime to Android/ARM64.** Build ONNX Runtime with QNN EP and LiteRT for arm64-v8a; package Python via
   a native app shell or port the pipeline (Kotlin/C++) — the Python pipeline is the reference implementation.
   Verify numerical parity of every model on ARM CPU against desktop outputs (same inputs → same outputs within tolerance).
2. **Inspect contracts.** For each model record input names, shapes, dtypes, and for quantised models scales and
   zero points before inference (TensorInfo in backend_interface.py already carries scale / zero point).
   Keep desktop FP32 contracts separate from quantised QDQ contracts.
3. **Quantise.** Produce INT8 QDQ YOLOv8n with a calibration set of glasses-camera frames; evaluate detection and
   downstream object matching accuracy versus FP32. Then try PP-OCRv5 det with fixed shapes.
4. **HTP bring-up.** Run with QNN HTP; log which nodes land on HTP vs CPU (partitioning); cache the compiled
   HTP context (qdrant-glasses reports ~9 s first-run compile, then cached — published reference).
5. **Benchmark on device** with the same harness (benchmarks/model_bench.py, run.py) at 1 and the available thread
   counts; record latency, RAM, thermals and battery; compare with desktop Tables 2–3.
6. **Memory.** Load models lazily (already), release rarely used models, use memory-mapped model files, and keep
   the SQLite index small (10,000 objects → 122.88 MB index on desktop).
7. **Camera / audio integration.** Replace ReplayCamera with the glasses camera (QCarCam or Android Camera2) and
   microphone capture; keep camera-off-by-default behaviour.
8. **Recalibrate** object thresholds on device captures, because camera optics and any INT8 embedding change similarities.

## 5. Readiness assessment
- Ready: modular pipeline, backend interface, model manifest with hashes, offline operation, SQLite memory,
  reproducible demos and benchmarks.
- Not ready: no ARM64 / Android build, no quantised models, no QNN/HTP/GPU execution, no on-device accuracy or
  power measurements, Python runtime not suitable for a production glasses app without a port.
