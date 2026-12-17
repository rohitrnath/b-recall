# B Recall on Qualcomm AI Hub: profiling report (PROXY devices, not AR1)

Generated 2026-12-17 18:34 IST. **Every device result below is from a proxy device, not AR1.** Qualcomm AI Hub hosts no AR1 (smart-glasses) device, so three devices of a similar class were used: Dragonwing RB3 Gen 2 Vision Kit (QCS6490, Hexagon v68), Dragonwing Q-6690 MTP (QCM6690, Hexagon v73) and Snapdragon 7 Gen 4 QRD (SM7750, Hexagon v73).

Qwen3-VL is excluded, as requested. All numbers come from AI Hub jobs, and each row links its profile job. Nothing is estimated or taken from published data. A blank value means the job is pending or failed.

Row status counts (model x device x precision = 72 rows): failed 10, n/a 3, ok 59.

## Method and runtime notes

- **Target runtime.** Compiles were submitted with the option target_runtime=precompiled_qnn_onnx, which produces a precompiled QNN model (QNN HTP context binary) inside an ONNX wrapper. This client (qai-hub 0.61.0) does not accept qnn_context_binary as a target runtime.
- **Float (FP16) on QNN was rejected for every ONNX model** on all three devices: "Tensor ... has a floating-point type which is not supported by the targeted device ... Please quantize the model including its I/O". So there is no FP16 QNN number. As a float reference, the same source model was compiled to target_runtime=tflite and profiled through the TFLite runtime with the QNN delegate. Those rows are labelled **float (fp16/fp32, TFLite)**, and the QNN float compile failure is recorded in the CSV/JSON (qnn_compile_job_failed). AI Hub does not say whether TFLite ran fp16 or fp32 internally.
- **INT8 (w8a8):** an AI Hub quantize job with 100 calibration samples per model, built from the repo's own samples (parking, products, object queries, commons) using the app's own preprocessing, then compiled to precompiled QNN. Where that QNN compile failed, the quantized model was compiled to TFLite instead (see the runtime column).
- **Input shapes** follow the app: detectors 1x3x640x640 (YOLOv8n/YOLO11n/YOLO26n letterbox; D-FINE-N/RT-DETRv2-S/RT-DETR-L stretch); MobileNetV3-small 1x224x224x3; TinyCLIP vision 1x3x224x224; TinyCLIP text 1x77 ids; PP-OCRv5 det 1x3x544x960 (1280x720 frame resized with limit_side 960); PP-OCRv5 rec 1x3x48x320 (fixed width); Piper 128 phoneme ids.
- **Latency** is AI Hub's estimated_inference_time. **Peak memory** is estimated_inference_peak_memory. **Compute units** are layer counts from the profile's per-layer compute_unit.
- **Sanity check** (not an accuracy eval): 4 sample inputs ran on the device and were compared with local CPU outputs (ONNX Runtime / LiteRT). Cosine is over the full output tensor. For YOLO raw heads the score channels are also compared separately, because box coordinates (0-640) dominate the full-tensor cosine.

## Results: model x device x precision (all devices: proxy, not AR1)

| Model | Device (proxy, not AR1) | Precision | Runtime | Status | Latency ms | Peak mem MB | Compute units | Sanity cosine | Sanity agreement | Profile job |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8n | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 39.311 | 33.5 | NPU 0 / GPU 244 / CPU 9 (0.0% NPU) | 1.0 (scores 0.9988) | 1.0 top-1 class agreement | [jpxwdyej5](https://workbench.aihub.qualcomm.com/jobs/jpxwdyej5/) |
| yolov8n | Dragonwing RB3 Gen 2 Vision Kit | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 5.169 | 18.0 | NPU 249 / GPU 0 / CPU 0 (100.0% NPU) | 0.9795 (scores 0.0) | 0.25 top-1 class agreement | [j57q7lqvp](https://workbench.aihub.qualcomm.com/jobs/j57q7lqvp/) |
| yolov8n | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 162.334 | 191.9 | NPU 0 / GPU 244 / CPU 9 (0.0% NPU) | 1.0 (scores 0.9995) | 1.0 top-1 class agreement | [jgnj73xvp](https://workbench.aihub.qualcomm.com/jobs/jgnj73xvp/) |
| yolov8n | Dragonwing Q-6690 MTP | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 10.16 | 157.1 | NPU 249 / GPU 0 / CPU 0 (100.0% NPU) | 0.9785 (scores 0.0) | 0.25 top-1 class agreement | [jgkj9qjwp](https://workbench.aihub.qualcomm.com/jobs/jgkj9qjwp/) |
| yolov8n | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 29.022 | 159.8 | NPU 10 / GPU 227 / CPU 16 (4.0% NPU) | 1.0 (scores 0.9993) | 1.0 top-1 class agreement | [jp22vljxp](https://workbench.aihub.qualcomm.com/jobs/jp22vljxp/) |
| yolov8n | Snapdragon 7 Gen 4 QRD | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 2.113 | 155.6 | NPU 249 / GPU 0 / CPU 0 (100.0% NPU) | 0.9785 (scores 0.0) | 0.25 top-1 class agreement | [jp1rvw085](https://workbench.aihub.qualcomm.com/jobs/jp1rvw085/) |
| yolo11n | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | ok | 137.319 | 64.7 | NPU 19 / GPU 164 / CPU 152 (5.7% NPU) | 1.0 (scores 1.0) | 1.0 top-1 class agreement | [jgjjwe4eg](https://workbench.aihub.qualcomm.com/jobs/jgjjwe4eg/) |
| yolo11n | Dragonwing RB3 Gen 2 Vision Kit | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 4.906 | 18.0 | NPU 333 / GPU 0 / CPU 0 (100.0% NPU) | 0.9888 (scores 0.0) | 0.0 top-1 class agreement | [j5wj1qnmg](https://workbench.aihub.qualcomm.com/jobs/j5wj1qnmg/) |
| yolo11n | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | ok | 121.293 | 213.2 | NPU 19 / GPU 164 / CPU 152 (5.7% NPU) | 1.0 (scores 1.0) | 1.0 top-1 class agreement | [jp1rvex75](https://workbench.aihub.qualcomm.com/jobs/jp1rvex75/) |
| yolo11n | Dragonwing Q-6690 MTP | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 10.667 | 158.2 | NPU 333 / GPU 0 / CPU 0 (100.0% NPU) | 0.99 (scores 0.0) | 0.0 top-1 class agreement | [j57q7x39p](https://workbench.aihub.qualcomm.com/jobs/j57q7x39p/) |
| yolo11n | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | ok | 55.006 | 248.0 | NPU 19 / GPU 164 / CPU 152 (5.7% NPU) | 1.0 (scores 1.0) | 1.0 top-1 class agreement | [j5mjd3y95](https://workbench.aihub.qualcomm.com/jobs/j5mjd3y95/) |
| yolo11n | Snapdragon 7 Gen 4 QRD | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 2.227 | 155.3 | NPU 333 / GPU 0 / CPU 0 (100.0% NPU) | 0.99 (scores 0.0) | 0.0 top-1 class agreement | [jp0nvl7n5](https://workbench.aihub.qualcomm.com/jobs/jp0nvl7n5/) |
| yolo26n | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | ok | 35.608 | 37.4 | NPU 0 / GPU 376 / CPU 31 (0.0% NPU) | 0.9038 | 0.5 top-1 class agreement | [jglj1kmm5](https://workbench.aihub.qualcomm.com/jobs/jglj1kmm5/) |
| yolo26n | Dragonwing RB3 Gen 2 Vision Kit | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 13.549 | 15.7 | NPU 428 / GPU 0 / CPU 3 (99.3% NPU) | 0.8935 | 0.0 top-1 class agreement | [jpvj9wrzp](https://workbench.aihub.qualcomm.com/jobs/jpvj9wrzp/) |
| yolo26n | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | ok | 124.841 | 204.3 | NPU 0 / GPU 376 / CPU 31 (0.0% NPU) | 0.9041 | 0.5 top-1 class agreement | [jgoj4v6k5](https://workbench.aihub.qualcomm.com/jobs/jgoj4v6k5/) |
| yolo26n | Dragonwing Q-6690 MTP | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 15.564 | 151.8 | NPU 428 / GPU 0 / CPU 3 (99.3% NPU) | 0.893 | 0.0 top-1 class agreement | [jgz147j4p](https://workbench.aihub.qualcomm.com/jobs/jgz147j4p/) |
| yolo26n | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | ok | 57.468 | 169.8 | NPU 36 / GPU 175 / CPU 196 (8.8% NPU) | 0.8983 | 1.0 top-1 class agreement | [jg96x4n8g](https://workbench.aihub.qualcomm.com/jobs/jg96x4n8g/) |
| yolo26n | Snapdragon 7 Gen 4 QRD | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 6.272 | 189.3 | NPU 428 / GPU 0 / CPU 3 (99.3% NPU) | 0.893 | 0.0 top-1 class agreement | [j57q7dlnp](https://workbench.aihub.qualcomm.com/jobs/j57q7dlnp/) |
| dfine-n | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 204.023 | 95.6 | NPU 186 / GPU 105 / CPU 748 (17.9% NPU) | [0.9824, 0.8519] | 1.0 top-1 class agreement | [jgkj93dyp](https://workbench.aihub.qualcomm.com/jobs/jgkj93dyp/) |
| dfine-n | Dragonwing RB3 Gen 2 Vision Kit | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 92.983 | 37.2 | NPU 923 / GPU 0 / CPU 352 (72.4% NPU) | [0.9745, 0.6928] | 0.0 top-1 class agreement | [jgkj9ydyp](https://workbench.aihub.qualcomm.com/jobs/jgkj9ydyp/) |
| dfine-n | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 167.944 | 251.5 | NPU 186 / GPU 105 / CPU 748 (17.9% NPU) | [0.982, 0.8504] | 1.0 top-1 class agreement | [jp1rve3l5](https://workbench.aihub.qualcomm.com/jobs/jp1rve3l5/) |
| dfine-n | Dragonwing Q-6690 MTP | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 104.067 | 179.8 | NPU 923 / GPU 0 / CPU 352 (72.4% NPU) | [0.978, 0.7025] | 0.0 top-1 class agreement | [jp3ywm8xg](https://workbench.aihub.qualcomm.com/jobs/jp3ywm8xg/) |
| dfine-n | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 115.271 | 256.9 | NPU 186 / GPU 105 / CPU 748 (17.9% NPU) | [0.9824, 0.8519] | 1.0 top-1 class agreement | [jp4z9vmlg](https://workbench.aihub.qualcomm.com/jobs/jp4z9vmlg/) |
| dfine-n | Snapdragon 7 Gen 4 QRD | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 43.01 | 170.7 | NPU 923 / GPU 0 / CPU 352 (72.4% NPU) |  |  | [jg96x48qg](https://workbench.aihub.qualcomm.com/jobs/jg96x48qg/) |
| rtdetrv2-s | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 553.391 | 222.5 | NPU 0 / GPU 174 / CPU 852 (0.0% NPU) | [0.9933, 0.9213] | 1.0 top-1 class agreement | [jpy976q45](https://workbench.aihub.qualcomm.com/jobs/jpy976q45/) |
| rtdetrv2-s | Dragonwing RB3 Gen 2 Vision Kit | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 36.813 | 17.4 | NPU 615 / GPU 0 / CPU 0 (100.0% NPU) | [0.9859, 0.8778] | 0.0 top-1 class agreement | [jp22v98qp](https://workbench.aihub.qualcomm.com/jobs/jp22v98qp/) |
| rtdetrv2-s | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 730.531 | 325.4 | NPU 0 / GPU 174 / CPU 852 (0.0% NPU) | [0.9938, 0.9261] | 1.0 top-1 class agreement | [jglj13ol5](https://workbench.aihub.qualcomm.com/jobs/jglj13ol5/) |
| rtdetrv2-s | Dragonwing Q-6690 MTP | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 81.404 | 176.6 | NPU 615 / GPU 0 / CPU 0 (100.0% NPU) | [0.9864, 0.8796] | 0.0 top-1 class agreement | [jgjjw2meg](https://workbench.aihub.qualcomm.com/jobs/jgjjw2meg/) |
| rtdetrv2-s | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 455.486 | 327.0 | NPU 0 / GPU 174 / CPU 852 (0.0% NPU) | [0.9933, 0.9213] | 1.0 top-1 class agreement | [jpxwdyd95](https://workbench.aihub.qualcomm.com/jobs/jpxwdyd95/) |
| rtdetrv2-s | Snapdragon 7 Gen 4 QRD | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 15.076 | 177.5 | NPU 615 / GPU 0 / CPU 0 (100.0% NPU) | [0.9864, 0.8796] | 0.0 top-1 class agreement | [jgdjzorkg](https://workbench.aihub.qualcomm.com/jobs/jgdjzorkg/) |
| rtdetr-l | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 961.287 | 314.6 | NPU 0 / GPU 183 / CPU 1632 (0.0% NPU) | 0.7266 | 0.75 top-1 class agreement | [j56kdnd7g](https://workbench.aihub.qualcomm.com/jobs/j56kdnd7g/) |
| rtdetr-l | Dragonwing RB3 Gen 2 Vision Kit | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 368.868 | 123.6 | NPU 1214 / GPU 0 / CPU 869 (58.3% NPU) | 0.6343 | 0.0 top-1 class agreement | [jpxwd1ol5](https://workbench.aihub.qualcomm.com/jobs/jpxwd1ol5/) |
| rtdetr-l | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 1359.001 | 403.5 | NPU 0 / GPU 183 / CPU 1632 (0.0% NPU) | 0.7197 | 0.75 top-1 class agreement | [jgoj434d5](https://workbench.aihub.qualcomm.com/jobs/jgoj434d5/) |
| rtdetr-l | Dragonwing Q-6690 MTP | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 484.916 | 334.1 | NPU 1214 / GPU 0 / CPU 869 (58.3% NPU) | 0.6035 | 0.0 top-1 class agreement | [jp3ywmjng](https://workbench.aihub.qualcomm.com/jobs/jp3ywmjng/) |
| rtdetr-l | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 656.539 | 404.4 | NPU 0 / GPU 183 / CPU 1632 (0.0% NPU) | 0.7266 | 0.75 top-1 class agreement | [jprznewe5](https://workbench.aihub.qualcomm.com/jobs/jprznewe5/) |
| rtdetr-l | Snapdragon 7 Gen 4 QRD | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 132.43 | 271.2 | NPU 1214 / GPU 0 / CPU 869 (58.3% NPU) | 0.6035 | 0.0 top-1 class agreement | [j57q7dy9p](https://workbench.aihub.qualcomm.com/jobs/j57q7dy9p/) |
| mobilenetv3_small | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (QNN delegate) | ok | 2.595 | 19.4 | NPU 1 / GPU 109 / CPU 0 (0.9% NPU) | 0.9946 |  | [j5mjd6ld5](https://workbench.aihub.qualcomm.com/jobs/j5mjd6ld5/) |
| mobilenetv3_small | Dragonwing RB3 Gen 2 Vision Kit | int8 |  | n/a |  |  |  |  |  |  |
| mobilenetv3_small | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (QNN delegate) | ok | 6.419 | 116.3 | NPU 1 / GPU 109 / CPU 0 (0.9% NPU) | 0.9947 |  | [jgkj9qkwp](https://workbench.aihub.qualcomm.com/jobs/jgkj9qkwp/) |
| mobilenetv3_small | Dragonwing Q-6690 MTP | int8 |  | n/a |  |  |  |  |  |  |
| mobilenetv3_small | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (QNN delegate) | ok | 1.501 | 181.0 | NPU 1 / GPU 109 / CPU 0 (0.9% NPU) | 0.9946 |  | [jglj12qj5](https://workbench.aihub.qualcomm.com/jobs/jglj12qj5/) |
| mobilenetv3_small | Snapdragon 7 Gen 4 QRD | int8 |  | n/a |  |  |  |  |  |  |
| tinyclip_vision | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | failed |  |  |  |  |  | [jp0nvl6e5](https://workbench.aihub.qualcomm.com/jobs/jp0nvl6e5/) |
| tinyclip_vision | Dragonwing RB3 Gen 2 Vision Kit | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 8.156 | 17.3 | NPU 334 / GPU 0 / CPU 0 (100.0% NPU) | 0.8863 |  | [jpy976vr5](https://workbench.aihub.qualcomm.com/jobs/jpy976vr5/) |
| tinyclip_vision | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 47.531 | 178.7 | NPU 83 / GPU 0 / CPU 369 (18.4% NPU) | 1.0 |  | [j5qjm3vmg](https://workbench.aihub.qualcomm.com/jobs/j5qjm3vmg/) |
| tinyclip_vision | Dragonwing Q-6690 MTP | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 16.771 | 158.3 | NPU 334 / GPU 0 / CPU 0 (100.0% NPU) | 0.8807 |  | [j5qjm397g](https://workbench.aihub.qualcomm.com/jobs/j5qjm397g/) |
| tinyclip_vision | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 39.965 | 207.8 | NPU 83 / GPU 0 / CPU 369 (18.4% NPU) | 1.0 |  | [jgjjweq8g](https://workbench.aihub.qualcomm.com/jobs/jgjjweq8g/) |
| tinyclip_vision | Snapdragon 7 Gen 4 QRD | int8 | precompiled_qnn_onnx (QNN HTP context binary) | ok | 1.773 | 159.7 | NPU 334 / GPU 0 / CPU 0 (100.0% NPU) | 0.8807 |  | [j5wj1994g](https://workbench.aihub.qualcomm.com/jobs/j5wj1994g/) |
| tinyclip_text | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 18.278 | 24.7 | NPU 32 / GPU 30 / CPU 101 (19.6% NPU) | 1.0 |  | [jglj1kyl5](https://workbench.aihub.qualcomm.com/jobs/jglj1kyl5/) |
| tinyclip_text | Dragonwing RB3 Gen 2 Vision Kit | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 14.963 | 30.7 | NPU 125 / GPU 20 / CPU 118 (47.5% NPU) | 0.5189 |  | [jp3ywmzzg](https://workbench.aihub.qualcomm.com/jobs/jp3ywmzzg/) |
| tinyclip_text | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 11.026 | 185.0 | NPU 32 / GPU 30 / CPU 101 (19.6% NPU) | 1.0 |  | [jp4z9wevg](https://workbench.aihub.qualcomm.com/jobs/jp4z9wevg/) |
| tinyclip_text | Dragonwing Q-6690 MTP | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 8.858 | 121.4 | NPU 125 / GPU 20 / CPU 118 (47.5% NPU) | 0.5189 |  | [jpvj9w2jp](https://workbench.aihub.qualcomm.com/jobs/jpvj9w2jp/) |
| tinyclip_text | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 4.467 | 181.0 | NPU 32 / GPU 30 / CPU 101 (19.6% NPU) | 1.0 |  | [jg96x42lg](https://workbench.aihub.qualcomm.com/jobs/jg96x42lg/) |
| tinyclip_text | Snapdragon 7 Gen 4 QRD | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 3.82 | 191.0 | NPU 125 / GPU 20 / CPU 118 (47.5% NPU) | 0.5189 |  | [j57q7d8lp](https://workbench.aihub.qualcomm.com/jobs/j57q7d8lp/) |
| ppocrv5_det | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 53.954 | 53.3 | NPU 2 / GPU 167 / CPU 3 (1.2% NPU) | 0.9945 | 0.947 text-mask IoU @0.3 | [jgz14rn6p](https://workbench.aihub.qualcomm.com/jobs/jgz14rn6p/) |
| ppocrv5_det | Dragonwing RB3 Gen 2 Vision Kit | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 35.66 | 60.8 | NPU 322 / GPU 2 / CPU 2 (98.8% NPU) | 0.4707 | 0.435 text-mask IoU @0.3 | [j5mjdze75](https://workbench.aihub.qualcomm.com/jobs/j5mjdze75/) |
| ppocrv5_det | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 130.153 | 161.2 | NPU 2 / GPU 167 / CPU 3 (1.2% NPU) | 0.9992 | 0.98 text-mask IoU @0.3 | [jg96xwdvg](https://workbench.aihub.qualcomm.com/jobs/jg96xwdvg/) |
| ppocrv5_det | Dragonwing Q-6690 MTP | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 38.881 | 204.1 | NPU 322 / GPU 2 / CPU 2 (98.8% NPU) | 0.4705 | 0.435 text-mask IoU @0.3 | [jp1rv8yn5](https://workbench.aihub.qualcomm.com/jobs/jp1rv8yn5/) |
| ppocrv5_det | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 27.71 | 180.4 | NPU 2 / GPU 167 / CPU 3 (1.2% NPU) | 0.9945 | 0.947 text-mask IoU @0.3 | [j5mjd3mq5](https://workbench.aihub.qualcomm.com/jobs/j5mjd3mq5/) |
| ppocrv5_det | Snapdragon 7 Gen 4 QRD | int8 | tflite (fallback after precompiled QNN compile failed) | ok | 15.338 | 211.3 | NPU 322 / GPU 2 / CPU 2 (98.8% NPU) | 0.4705 | 0.435 text-mask IoU @0.3 | [jglj1k225](https://workbench.aihub.qualcomm.com/jobs/jglj1k225/) |
| ppocrv5_rec | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 11.893 | 21.5 | NPU 18 / GPU 111 / CPU 92 (8.1% NPU) | 1.0 | 1.0 timestep argmax agreement | [jprzne0e5](https://workbench.aihub.qualcomm.com/jobs/jprzne0e5/) |
| ppocrv5_rec | Dragonwing RB3 Gen 2 Vision Kit | int8 | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [jg96xw6wg](https://workbench.aihub.qualcomm.com/jobs/jg96xw6wg/) |
| ppocrv5_rec | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 33.191 | 154.1 | NPU 18 / GPU 111 / CPU 92 (8.1% NPU) | 1.0 | 1.0 timestep argmax agreement | [jp0nvlje5](https://workbench.aihub.qualcomm.com/jobs/jp0nvlje5/) |
| ppocrv5_rec | Dragonwing Q-6690 MTP | int8 | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [jpy976wl5](https://workbench.aihub.qualcomm.com/jobs/jpy976wl5/) |
| ppocrv5_rec | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback: precompiled QNN rejected float I/O) | ok | 5.617 | 190.4 | NPU 18 / GPU 111 / CPU 92 (8.1% NPU) | 1.0 | 1.0 timestep argmax agreement | [jgjjwe78g](https://workbench.aihub.qualcomm.com/jobs/jgjjwe78g/) |
| ppocrv5_rec | Snapdragon 7 Gen 4 QRD | int8 | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [jp0nvlqn5](https://workbench.aihub.qualcomm.com/jobs/jp0nvlqn5/) |
| piper_lessac_medium | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [jpxwd17j5](https://workbench.aihub.qualcomm.com/jobs/jpxwd17j5/) |
| piper_lessac_medium | Dragonwing RB3 Gen 2 Vision Kit | int8 | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [jpy97dvr5](https://workbench.aihub.qualcomm.com/jobs/jpy97dvr5/) |
| piper_lessac_medium | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [j5qjm297g](https://workbench.aihub.qualcomm.com/jobs/j5qjm297g/) |
| piper_lessac_medium | Dragonwing Q-6690 MTP | int8 | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [j56kd1qvg](https://workbench.aihub.qualcomm.com/jobs/j56kd1qvg/) |
| piper_lessac_medium | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [jp3ywmqxg](https://workbench.aihub.qualcomm.com/jobs/jp3ywmqxg/) |
| piper_lessac_medium | Snapdragon 7 Gen 4 QRD | int8 | tflite (fallback after precompiled QNN compile failed) | failed |  |  |  |  |  | [jpvj9wz7p](https://workbench.aihub.qualcomm.com/jobs/jpvj9wz7p/) |

![latency](latency_chart.png)

## Sanity-check findings (broken quantization)

- **YOLOv8n INT8 on QNN HTP: class scores are all zero on the device** (max device score 0.0 vs 0.755 locally; score-channel cosine 0.0; top-1 agreement 1/4). The full-tensor cosine of about 0.98 hides this because the box coordinates match. A likely cause is one output tensor quantized with a single scale dominated by the box values (0-640) while scores are 0-1; that is an inference from the outputs, not confirmed inside the compiler. **The INT8 YOLOv8n latencies are valid timings, but this build is not usable for detection unless the head outputs are split or dequantized separately.** The float TFLite builds match local output (cosine 1.0, score cosine >= 0.9988, top-1 4/4).
- **RT-DETRv2-S INT8 on QNN HTP: the box output is (almost) constant** (about 0.0039) and the logits are all negative (max about -2.6 vs +2.1 locally). Top-1 class agreement is 0/4 although logits cosine is about 0.986. Treat INT8 RT-DETRv2-S as broken until checked. The float TFLite builds agree (top-1 4/4).
- **TinyCLIP vision INT8:** embedding cosine about 0.88 vs local, a noticeable drop. Check before use.
- D-FINE-N float: top-1 4/4. MobileNetV3-small float: embedding cosine about 0.995.

## Failures

| Model | Device (proxy, not AR1) | Precision | Status | Error | Job |
|---|---|---|---|---|---|
| mobilenetv3_small | Dragonwing RB3 Gen 2 Vision Kit | int8 | n/a | compile: TFLite source: AI Hub quantize jobs accept ONNX only; no INT8 path without converting the model |  |
| mobilenetv3_small | Dragonwing Q-6690 MTP | int8 | n/a | compile: TFLite source: AI Hub quantize jobs accept ONNX only; no INT8 path without converting the model |  |
| mobilenetv3_small | Snapdragon 7 Gen 4 QRD | int8 | n/a | compile: TFLite source: AI Hub quantize jobs accept ONNX only; no INT8 path without converting the model |  |
| tinyclip_vision | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | failed | profile: The process ended because it exceeded the maximum execution time. Consult the runtime log for more details. | [jpy97j0l5](https://workbench.aihub.qualcomm.com/jobs/jpy97j0l5/) |
| ppocrv5_rec | Dragonwing RB3 Gen 2 Vision Kit | int8 | failed | TFLite INT8 compile: 'tfl.concatenation' op quantization parameters violate the same scale constraint | [jg96xw6wg](https://workbench.aihub.qualcomm.com/jobs/jg96xw6wg/) |
| ppocrv5_rec | Dragonwing Q-6690 MTP | int8 | failed | TFLite INT8 compile: 'tfl.concatenation' op quantization parameters violate the same scale constraint | [jpy976wl5](https://workbench.aihub.qualcomm.com/jobs/jpy976wl5/) |
| ppocrv5_rec | Snapdragon 7 Gen 4 QRD | int8 | failed | TFLite INT8 compile: 'tfl.concatenation' op quantization parameters violate the same scale constraint | [jp0nvlqn5](https://workbench.aihub.qualcomm.com/jobs/jp0nvlqn5/) |
| piper_lessac_medium | Dragonwing RB3 Gen 2 Vision Kit | float (fp16/fp32, TFLite) | failed | compile: Cannot convert a partially known TensorShape (1, None, 192) to a Tensor. | [jpxwd17j5](https://workbench.aihub.qualcomm.com/jobs/jpxwd17j5/) |
| piper_lessac_medium | Dragonwing RB3 Gen 2 Vision Kit | int8 | failed | compile: Cannot convert a partially known TensorShape (1, None, 192) to a Tensor. | [jpy97dvr5](https://workbench.aihub.qualcomm.com/jobs/jpy97dvr5/) |
| piper_lessac_medium | Dragonwing Q-6690 MTP | float (fp16/fp32, TFLite) | failed | compile: Cannot convert a partially known TensorShape (1, None, 192) to a Tensor. | [j5qjm297g](https://workbench.aihub.qualcomm.com/jobs/j5qjm297g/) |
| piper_lessac_medium | Dragonwing Q-6690 MTP | int8 | failed | compile: Cannot convert a partially known TensorShape (1, None, 192) to a Tensor. | [j56kd1qvg](https://workbench.aihub.qualcomm.com/jobs/j56kd1qvg/) |
| piper_lessac_medium | Snapdragon 7 Gen 4 QRD | float (fp16/fp32, TFLite) | failed | compile: Cannot convert a partially known TensorShape (1, None, 192) to a Tensor. | [jp3ywmqxg](https://workbench.aihub.qualcomm.com/jobs/jp3ywmqxg/) |
| piper_lessac_medium | Snapdragon 7 Gen 4 QRD | int8 | failed | compile: Cannot convert a partially known TensorShape (1, None, 192) to a Tensor. | [jpvj9wz7p](https://workbench.aihub.qualcomm.com/jobs/jpvj9wz7p/) |

Earlier failures that were retried (recorded in state.json / run.log):
- YOLO11n and YOLO26n: first upload rejected (Tensors {'output0'} occur in value_info but also in model IO). Fixed by stripping the duplicate value_info entries; weights and graph unchanged.
- D-FINE-N INT8, RT-DETR-L INT8, TinyCLIP text INT8 and PP-OCRv5 det INT8: the precompiled QNN compile failed (cannot capture the entire model, got N QNN-compatible subgraphs). PP-OCRv5 rec INT8: a float tensor remained after quantization. These were retried as TFLite.
- TinyCLIP text, D-FINE-N INT8 and Piper TFLite compiles failed with "Must use --truncate_64bit_tensors". Retried once with --truncate_64bit_tensors.
- Piper: the precompiled QNN compile crashed (QNN ONNX EP converter terminated by signal 11), and the TFLite retry failed on a dynamic shape (Cannot convert a partially known TensorShape (1, None, 192)). Not retried further, because Piper's output length is dynamic.
- TinyCLIP vision INT8 profile on Snapdragon 7 Gen 4 failed once with "An internal error occurred" and was retried once.
- MobileNetV3-small is a TFLite file. The compile job rejects it ("Input model type cannot be compiled"), so it was profiled directly as TFLite. INT8 is n/a because AI Hub quantize jobs accept ONNX only.
- **Vosk (Kaldi) and FunctionGemma (GGUF)** are not formats AI Hub accepts, so they were **not profiled**.
- dfine-n int8 on Snapdragon 7 Gen 4 QRD (proxy, not AR1): the profile succeeded (latency above is valid), but the sanity-check inference job failed: inference job failed: An internal error occurred. ([jp1rv83k5](https://workbench.aihub.qualcomm.com/jobs/jp1rv83k5/)). Not retried; the sanity check is blank for this row.

## End-to-end pipeline estimate (parking and recall flows)

Method: sum the measured per-model AI Hub latencies, multiplied by how many times each model runs in the story. Call counts come from the local 4-thread end-to-end benchmark (reports/raw/bench_e2e_t4.json): remember parking uses 5 frames, so PP-OCRv5 det runs 5 times, plus 1 MobileNet scene embedding, and OCR rec runs once per detected text crop. Pre/post-processing, image decoding, ASR and DB time are **not** included, because they were not measured on these devices. If any required model has no finished measurement, the total is reported as **incomplete**.

| Flow | Device (proxy, not AR1) | Estimate |
|---|---|---|
| Remember parking | Dragonwing RB3 Gen 2 Vision Kit | incomplete (ppocrv5_det float: 53.954; ppocrv5_det INT8: 35.66; ppocrv5_rec float: 11.893; ppocrv5_rec INT8: not available). MobileNet scene embedding (float TFLite): 2.595 ms |
| Recall parking | Dragonwing RB3 Gen 2 Vision Kit | not computable on AI Hub: the flow is ASR (Vosk, not AI Hub-compatible) + TTS (Piper, compile failed) + DB read; no vision model runs |
| Remember parking | Dragonwing Q-6690 MTP | incomplete (ppocrv5_det float: 130.153; ppocrv5_det INT8: 38.881; ppocrv5_rec float: 33.191; ppocrv5_rec INT8: not available). MobileNet scene embedding (float TFLite): 6.419 ms |
| Recall parking | Dragonwing Q-6690 MTP | not computable on AI Hub: the flow is ASR (Vosk, not AI Hub-compatible) + TTS (Piper, compile failed) + DB read; no vision model runs |
| Remember parking | Snapdragon 7 Gen 4 QRD | incomplete (ppocrv5_det float: 27.71; ppocrv5_det INT8: 15.338; ppocrv5_rec float: 5.617; ppocrv5_rec INT8: not available). MobileNet scene embedding (float TFLite): 1.501 ms |
| Recall parking | Snapdragon 7 Gen 4 QRD | not computable on AI Hub: the flow is ASR (Vosk, not AI Hub-compatible) + TTS (Piper, compile failed) + DB read; no vision model runs |

## Comparison with local 8-core Xeon CPU latency

Local numbers are means from docs/Benchmark_Report.md (Table 2) and docs/Detector_Comparison.md, measured on a shared VM, CPU only.

| Model | Xeon 1 thread mean ms | Xeon 4 threads mean ms | Dragonwing RB3 Gen 2 Vision Kit ms (proxy, not AR1) | Dragonwing Q-6690 MTP ms (proxy, not AR1) | Snapdragon 7 Gen 4 QRD ms (proxy, not AR1) |
|---|---|---|---|---|---|
| yolov8n | 69.4 | 25.5 (Detector_Comparison) / 31.28 (Benchmark_Report) | float TFLite 39.311; INT8 5.169 | float TFLite 162.334; INT8 10.16 | float TFLite 29.022; INT8 2.113 |
| yolo11n | 58.2 | 22.8 | float TFLite 137.319; INT8 4.906 | float TFLite 121.293; INT8 10.667 | float TFLite 55.006; INT8 2.227 |
| yolo26n | 47.7 | 16.7 | float TFLite 35.608; INT8 13.549 | float TFLite 124.841; INT8 15.564 | float TFLite 57.468; INT8 6.272 |
| dfine-n | 97.2 | 40.8 | float TFLite 204.023; INT8 92.983 | float TFLite 167.944; INT8 104.067 | float TFLite 115.271; INT8 43.01 |
| rtdetrv2-s | 409.7 | 118.4 | float TFLite 553.391; INT8 36.813 | float TFLite 730.531; INT8 81.404 | float TFLite 455.486; INT8 15.076 |
| rtdetr-l | 726.5 | 203.6 | float TFLite 961.287; INT8 368.868 | float TFLite 1359.001; INT8 484.916 | float TFLite 656.539; INT8 132.43 |
| mobilenetv3_small | 2.32 | 0.77 | float TFLite 2.595 | float TFLite 6.419 | float TFLite 1.501 |
| tinyclip_vision | n/a | 10.82 (Benchmark_Report / Model_Comparison) | INT8 8.156 | float TFLite 47.531; INT8 16.771 | float TFLite 39.965; INT8 1.773 |
| tinyclip_text | n/a | n/a | float TFLite 18.278; INT8 14.963 | float TFLite 11.026; INT8 8.858 | float TFLite 4.467; INT8 3.82 |
| ppocrv5_det | 289.40 | 99.04 | float TFLite 53.954; INT8 35.66 | float TFLite 130.153; INT8 38.881 | float TFLite 27.71; INT8 15.338 |
| ppocrv5_rec | 7.59 | 5.17 | float TFLite 11.893 | float TFLite 33.191 | float TFLite 5.617 |
| piper_lessac_medium | 267.46 | 281.31 | failed / not available | failed / not available | failed / not available |

Local end-to-end medians at 4 threads (Benchmark_Report Table 3): remember parking 854 ms, recall parking 166 ms, verify parking 763 ms, register object 339 ms, recognize object 172 ms.

## Caveats: proxy devices vs AR1

- None of these numbers was measured on AR1. They show how these models behave on QCS6490 / QCM6690 / SM7750 class chips (Hexagon v68/v73) in AI Hub's hosted devices, and they are only a rough guide for AR1.
- AI Hub profile latency is the on-device inference estimate for the compiled model. It excludes pre/post-processing, the camera pipeline and IPC.
- The float rows ran through the TFLite runtime with the QNN delegate, and most layers landed on GPU or CPU (see compute units). They are **not** FP16 HTP measurements. Only the INT8 precompiled-QNN rows ran fully on the NPU.
- Peak memory reported by AI Hub differs a lot between devices. It is the runtime's reported peak, not process RSS.
- The sanity checks use 4 samples and only catch gross breakage. They are not accuracy evaluations.

## Files

- results.csv, results.json (with job URLs), latency_chart.png, state.json (all job IDs), run.log
- Resume / refresh: hub_run.py is resumable and never resubmits existing jobs; then run collect.py, chart.py and report.py.
