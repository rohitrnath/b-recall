# B Recall — Model Analysis

All figures below are measured on the desktop x86 CPU unless marked otherwise. Graph facts (input shapes,
dtypes, opset, operator lists) were read from the actual model files with onnx / tflite.

## 1. Models used
| Model | Task | Runtime | Format / precision | Version | Licence |
|---|---|---|---|---|---|
| vosk-model-small-en-in-0.4 | speech → text | Vosk 0.3.45 (Kaldi), 8 kHz features | Kaldi nnet3 | 0.4 (Indian English, small) | Apache-2.0 |
| yolov8n | object detection (COCO-80) | ONNX Runtime 1.32.0 CPU EP | ONNX, FP32, opset 17, static input images [1,3,640,640] float32 | Ultralytics 8.2.66 export | AGPL-3.0 (Ultralytics) |
| MobileNetV3-small image embedder | 1024-d crop embedding | ai-edge-litert 2.4.1 (XNNPACK) | TFLite, FP32, input [1,224,224,3] float32 | MediaPipe image_embedder float32 v1 | Apache-2.0 |
| PP-OCRv5_mobile_det | text detection | ONNX Runtime CPU EP | ONNX, FP32, opset 14, dynamic H/W | PaddleOCR PP-OCRv5 mobile, RapidOCR 3.10.1 conversion | Apache-2.0 |
| en_PP-OCRv5_mobile_rec | text recognition (CTC) | ONNX Runtime CPU EP | ONNX, FP32, opset 14, dynamic batch/width | PaddleOCR en_PP-OCRv5 mobile | Apache-2.0 |
| Piper en_US-lessac-medium | text → speech (VITS) | piper-tts 1.9.2 (ONNX Runtime) | ONNX, FP32, opset 15, dynamic phoneme length | piper-voices lessac medium, 22.05 kHz | MIT (piper); voice dataset per MODEL_CARD (research) |

URLs and SHA-256 hashes: b_recall/config/models.json. Total model storage on disk: 187,112,872 bytes (~187 MB unpacked, du).

## 2. Size and complexity (reports/raw/complexity.json)
| Model | Parameters | MACs / inference | File size |
|---|---|---|---|
| YOLOv8n | 3,151,904 | 4,372.0 M at 640×640 | 12.82 MB |
| MobileNetV3-small | 1,012,039 | 42.4 M at 224×224 | 4.12 MB |
| PP-OCRv5 det | 1,171,745 | 2,934.9 M at 544×960 | 4.82 MB |
| PP-OCRv5 rec | 1,941,669 | 660.5 M at 48×320 (13 nodes unresolved) | 7.87 MB |
| Piper lessac medium | 15,650,556 | not measurable (158 conv/matmul nodes with dynamic shapes) | 63.2 MB |
| Vosk small-en-in | not measurable through the Vosk API | not measurable | 56.7 MB (am/final.mdl 13.8 MB) |

Parameter counts are sums of initializer / constant-buffer elements; MACs count Conv, ConvTranspose, MatMul and Gemm.

## 3. Desktop runtime (4 threads, reports/raw/bench_models_t4.json)
| Model | Mean ms | Median ms | p95 ms | RSS added by load |
|---|---|---|---|---|
| YOLOv8n | 31.28 | 26.40 | 54.82 | 83.4 MB |
| MobileNetV3-small | 0.77 | 0.73 | 0.92 | 44.5 MB |
| PP-OCRv5 det | 99.04 | 82.00 | 175.59 | 81.4 MB |
| PP-OCRv5 rec | 5.17 | 5.14 | 5.32 | 86.8 MB |
| Vosk restricted | 57.41 | 57.30 | 58.09 | 99.2 MB |
| Vosk unrestricted | 304.62 | 299.99 | 324.77 | 98.9 MB |
| Piper | 281.31 | 254.53 | 446.39 | 118.2 MB |

## 4. Design choices
- **Detector**: YOLOv8n is used only to locate the object in front of the wearer; its COCO class label is not
  trusted for identity (it labelled the work bottle "cell phone"). The response says so explicitly.
- **Embedder**: MobileNetV3-small is a generic ImageNet feature extractor (42.4 MMACs, <1 ms at 4 threads).
  It separates instances moderately well; object matching is the weakest accuracy area (see Benchmark_Report).
- **Cropping**: embeddings use the detector box shrunk inward (object_crop) to remove background; the guided
  centre crop is used only when nothing is detected. GrabCut was measured at ~6 s per crop and rejected.
- **OCR**: PP-OCRv5 mobile det+rec; multi-frame consensus for parking. Observed recogniser artefacts: the rupee
  sign read as "F" or a digit, "R.S.", "INR O". The first three are normalised; a rupee sign read as a digit cannot be.
- **ASR**: the restricted grammar (753 phrase entries built from the command templates × known objects/locations)
  cut WER from 16.5% to 4.8% and latency from 348 ms to 59 ms versus unrestricted decoding (310 utterances).
- **Agent**: deterministic rules, no LLM (spec: "Do not require an LLM for the baseline").

## 5. Optional advanced models — evaluated (follow-up)
See [Model_Comparison.md](Model_Comparison.md) for all tables.
- **TinyCLIP** (wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M, MIT, the smallest public TinyCLIP): exported to ONNX FP32
  (vision 33.22 MB, 8.28M params; text 60.72 MB, 15.17M params) and run on ONNX Runtime CPU as an alternative crop
  embedder (embedder.type: tinyclip). Test split, default crop/refs: overall 72.7% (same as MobileNetV3-small),
  known recognition 51.7% vs 68.3%, FAR 9.7% vs 23.6%, FRR 48.3% vs 31.7%. 10.82 ms vs 0.94 ms mean at 4 threads.
  Zero-shot: text→instance top-1 50% over 10 objects (chance 10%). Not the default.
- **FunctionGemma** (google/functiongemma-270m-it, gated; ungated GGUF mirror ggml-org/functiongemma-270m-it-GGUF,
  Q8_0, 291.56 MB, Gemma licence) via llama-cpp-python: zero-shot intent accuracy 33–48% across sources vs 81–100% for the
  rules parser; 154 ms mean per call at 4 threads with the tool prefix cached (1245 ms cold); +441 MB RSS. The hybrid
  (rules first, FunctionGemma only when rules return unknown) improves held-out restricted-ASR intent accuracy from
  83.7% to 88.9%. Rules remain the default (agent.intent_parser: rules | functiongemma | hybrid).

## 6. Precision and quantisation outlook (analysis, not measured on AR1)
| Model | INT8 feasibility | FP16 | Shapes | Notes for accelerators |
|---|---|---|---|---|
| YOLOv8n | Good candidate: pure CNN (Conv/Sigmoid/Mul/Concat/MaxPool/Resize), static 640×640. Current file has no Q/DQ nodes. | Possible | Static | Needs calibration data and a re-export; NMS/decode runs on CPU after the head. |
| MobileNetV3-small | Good candidate (depthwise CNN); current TFLite is FP32 (quantization scale 0.0). | Possible | Static | Small; CPU is already <1 ms on desktop. |
| PP-OCRv5 det | Moderate: DB head with Resize/ConvTranspose; dynamic input size must be fixed for HTP. | Possible | Dynamic | Fix to e.g. 544×960 or smaller. |
| PP-OCRv5 rec | Moderate: SVTR attention neck (MatMul/Softmax), dynamic width. | Possible | Dynamic | Fix width buckets (e.g. 320). |
| Piper VITS | Poor: 2,755 nodes, dynamic length, flow/decoder with random sampling (RandomNormalLike), many shape ops. | Possible | Dynamic | Expect CPU execution. |
| Vosk | Kaldi nnet3, not ONNX/TFLite | – | – | CPU only in this stack. |

No quantised models were produced or measured in this project.
