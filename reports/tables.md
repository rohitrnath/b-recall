### Table 1 data — parameters and complexity

| Model | Architecture | Parameters | MACs per inference | File size (MB) |
|---|---|---|---|---|
| yolov8n | YOLOv8n (CSPDarknet-P5 + PAN, anchor-free head) | 3,151,904 | 4,372.0 M ({'images': [1, 3, 640, 640]}) | 12.82 |
| mobilenet_v3_small | MobileNetV3-Small feature extractor (MediaPipe) | 1,012,039 | 42.4 M (1x224x224x3) | 4.12 |
| ppocrv5_det | PP-OCRv5 mobile DB text detector (PP-LCNetV3 backbone) | 1,171,745 | 2,934.9 M ({'x': [1, 3, 544, 960]}) | 4.82 |
| ppocrv5_rec | en_PP-OCRv5 mobile recogniser (PP-LCNetV3 + SVTR neck, CTC) | 1,941,669 | 660.5 M ({'x': [1, 3, 48, 320]}); 13 nodes unresolved | 7.87 |
| piper | Piper VITS (medium) | 15,650,556 | not measurable | 63.2 |
| vosk | Kaldi nnet3 TDNN-F acoustic model + HCLr/Gr graphs | not measurable | not measurable | 56.7 |

### Table 2 data — individual model runtime and memory

| Model | Backend | Precision | Input | Init ms (1t) | 1t mean | 1t median | 1t p95 | 4t mean | 4t median | 4t p95 | RSS +load MB (4t) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8n | onnxruntime-cpu | fp32 | [1, 3, 640, 640] | 73 | 76.16 | 70.30 | 132.14 | 31.28 | 26.40 | 54.82 | 83.4 |
| mobilenet_v3_small | litert-cpu | fp32 | [1, 224, 224, 3] | 9 | 2.32 | 1.24 | 5.30 | 0.77 | 0.73 | 0.92 | 44.5 |
| ppocrv5_det | onnxruntime-cpu | fp32 | [1, 3, 544, 960] | 64 | 289.40 | 251.25 | 432.46 | 99.04 | 82.00 | 175.59 | 81.4 |
| ppocrv5_rec | onnxruntime-cpu | fp32 | [1, 3, 48, 146] | 50 | 7.59 | 7.56 | 7.83 | 5.17 | 5.14 | 5.32 | 86.8 |
| vosk-small-en-in-0.4 (restricted) | vosk/kaldi | fp32 (Kaldi nnet3) | PCM16 mono 8000 Hz | 257 | 66.39 | 60.41 | 100.11 | 57.41 | 57.30 | 58.09 | 99.2 |
| vosk-small-en-in-0.4 (unrestricted) | vosk/kaldi | fp32 (Kaldi nnet3) | PCM16 mono 8000 Hz | 234 | 333.55 | 317.55 | 403.94 | 304.62 | 299.99 | 324.77 | 98.9 |
| piper en_US-lessac-medium | piper-tts/onnxruntime | fp32 | phoneme ids [1, T] | 379 | 267.46 | 241.81 | 360.44 | 281.31 | 254.53 | 446.39 | 118.2 |

Threads 1: load average at start [7.79150390625, 4.12255859375, 2.51513671875]

Threads 4: load average at start [12.4189453125, 11.17138671875, 6.03271484375]

### Table 3 data — end-to-end latency (ms, end of voice command to first playable audio)

runs: 30 per story; measurement: perf_counter_ns from end of voice command (complete WAV available) to first playable TTS chunk; human confirmation time excluded (separate turns).

| Story | Models invoked | 1t median | 1t mean | 1t p95 | 1t full TTS median | 4t median | 4t mean | 4t p95 | 4t full TTS median |
|---|---|---|---|---|---|---|---|---|---|
| remember_parking | embedder, ocr_det, ocr_rec | 1854 | 1901 | 2095 | 2041 | 854 | 871 | 951 | 936 |
| recall_parking | none (DB only) | 449 | 458 | 657 | 450 | 166 | 180 | 263 | 167 |
| verify_parking | ocr_det, ocr_rec | 1915 | 1961 | 2596 | 2172 | 763 | 773 | 875 | 838 |
| register_object | detector, embedder | 710 | 712 | 956 | 1173 | 339 | 346 | 398 | 487 |
| recognize_object | detector, embedder | 253 | 249 | 292 | 253 | 172 | 176 | 209 | 173 |
| recall_object | none (DB only) | 335 | 344 | 584 | 335 | 188 | 191 | 243 | 188 |
| remember_product_price | embedder, ocr_det, ocr_rec | 642 | 686 | 1014 | 735 | 349 | 361 | 423 | 400 |
| compare_product_price | embedder, ocr_det, ocr_rec | 579 | 563 | 660 | 783 | 324 | 337 | 425 | 503 |

Peak RSS of benchmark process: 1 thread 946 MB, 4 threads 986 MB

4-thread stage means (ms):

- remember_parking: ocr_text_detection 514, speech_synthesis 181, ocr_text_recognition 128, speech_recognition 70, camera_capture 19, image_decoding 18
- recall_parking: speech_synthesis 112, speech_recognition 69, sqlite_read 0, agent_decision 0
- verify_parking: ocr_text_detection 513, speech_synthesis 158, speech_recognition 69, ocr_text_recognition 66, camera_capture 19, image_decoding 18
- register_object: speech_synthesis 259, speech_recognition 94, object_detection 86, camera_capture 14, image_decoding 14, det_preprocess 9
- recognize_object: speech_synthesis 77, speech_recognition 60, object_detection 27, camera_capture 5, image_decoding 4, det_preprocess 3
- recall_object: speech_synthesis 116, speech_recognition 75, agent_decision 0, sqlite_read 0
- remember_product_price: speech_synthesis 183, ocr_text_detection 96, speech_recognition 77, ocr_text_recognition 38, camera_capture 10, image_decoding 9
- compare_product_price: speech_synthesis 277, ocr_text_detection 102, speech_recognition 78, ocr_text_recognition 38, camera_capture 9, image_decoding 9

### Table 4 data — accuracy

| Metric | Mode / split | n | Value |
|---|---|---|---|
| Speech WER / intent acc / entity acc | restricted, all | 310 utt | 4.8% / 91.0% / 91.1% (entities n=124); latency 59 ms, RTF 0.030 |
| Speech WER / intent acc / entity acc | restricted, dev | 175 utt | 2.4% / 96.6% / 98.6% (entities n=70); latency 59 ms, RTF 0.029 |
| Speech WER / intent acc / entity acc | restricted, heldout | 135 utt | 7.6% / 83.7% / 81.5% (entities n=54); latency 59 ms, RTF 0.030 |
| Speech WER / intent acc / entity acc | restricted, snr_clean | 120 utt | 4.1% / 91.7% / 93.8% (entities n=48); latency 59 ms, RTF 0.029 |
| Speech WER / intent acc / entity acc | restricted, snr_20 | 120 utt | 3.7% / 92.5% / 93.8% (entities n=48); latency 59 ms, RTF 0.030 |
| Speech WER / intent acc / entity acc | restricted, snr_10 | 70 utt | 7.7% / 87.1% / 82.1% (entities n=28); latency 59 ms, RTF 0.030 |
| Speech WER / intent acc / entity acc | unrestricted, all | 310 utt | 16.5% / 81.3% / 53.2% (entities n=124); latency 348 ms, RTF 0.172 |
| Speech WER / intent acc / entity acc | unrestricted, dev | 175 utt | 17.1% / 76.0% / 50.0% (entities n=70); latency 343 ms, RTF 0.170 |
| Speech WER / intent acc / entity acc | unrestricted, heldout | 135 utt | 15.7% / 88.1% / 57.4% (entities n=54); latency 354 ms, RTF 0.176 |
| Speech WER / intent acc / entity acc | unrestricted, snr_clean | 120 utt | 12.7% / 84.2% / 66.7% (entities n=48); latency 340 ms, RTF 0.169 |
| Speech WER / intent acc / entity acc | unrestricted, snr_20 | 120 utt | 14.2% / 84.2% / 56.2% (entities n=48); latency 335 ms, RTF 0.165 |
| Speech WER / intent acc / entity acc | unrestricted, snr_10 | 70 utt | 26.6% / 71.4% / 25.0% (entities n=28); latency 381 ms, RTF 0.189 |
| Parking exact accuracy / field CER | multi_frame | 52 cases | 92.3% / 1.0% |
| Parking exact accuracy / field CER | single_frame_first | 52 cases | 94.2% / 1.5% |
| Parking exact accuracy | single_frame_all_frames | 260 frames | 86.5% |
| Parking multiple numbers flagged | - | 4 | 4 flagged |
| Parking exact accuracy | normal: multi / single-first | 12 | 91.7% / 91.7% |
| Parking exact accuracy | hard_blur: multi / single-first | 12 | 91.7% / 100.0% |
| Parking exact accuracy | hard_lowlight: multi / single-first | 12 | 91.7% / 91.7% |
| Parking exact accuracy | hard_perspective: multi / single-first | 12 | 91.7% / 91.7% |
| Parking exact accuracy | conflicting_frames: multi / single-first | 1 | 100.0% / 100.0% |
| Parking exact accuracy | negative: multi / single-first | 3 | 100.0% / 100.0% |
| Product price / currency / name / quantity / MRP accuracy | all | 28 labels | 92.9% / 91.7% / 92.9% / 92.9% / 92.9% |
| Product price / currency / name / quantity / MRP accuracy | normal | 14 labels | 100.0% / 100.0% / 100.0% / 100.0% / 92.9% |
| Product price / currency / name / quantity / MRP accuracy | hard_blur_dark | 14 labels | 85.7% / 83.3% / 85.7% / 85.7% / 92.9% |
| Object recognition known / FAR / FRR / overall | test_yolo_3refs | 132 (known 60, unknown 72) | 68.3% / 23.6% / 31.7% / 72.7%; wrong identity 2 |
| Object recognition known / FAR / FRR / overall | similar_bottle_distractors | 24 (known 0, unknown 24) | 0.0% / 20.8% / 0.0% / 79.2%; wrong identity 0 |
| Object recognition known / FAR / FRR / overall | real_photos_other_view_or_unknown | 8 (known 3, unknown 5) | 33.3% / 0.0% / 66.7% / 75.0%; wrong identity 0 |
| Object recognition known / FAR / FRR / overall | real_photos_augmented_queries | 22 (known 17, unknown 5) | 76.5% / 0.0% / 23.5% / 81.8%; wrong identity 0 |
| Object recognition known / FAR / FRR | distance_far | 22 | 10.0% / 16.7% / 90.0% |
| Object recognition known / FAR / FRR | distance_near | 22 | 80.0% / 25.0% / 20.0% |
| Object recognition known / FAR / FRR | lighting_bright | 22 | 80.0% / 8.3% / 20.0% |
| Object recognition known / FAR / FRR | lighting_dark | 22 | 70.0% / 41.7% / 30.0% |
| Object recognition known / FAR / FRR | viewpoint | 44 | 85.0% / 25.0% / 15.0% |
| Demo turns passed / incorrect memory updates | object_memory | 11 turns, 3 DB checks | 11/11 / 0 |
| Demo turns passed / incorrect memory updates | parking | 7 turns, 2 DB checks | 7/7 / 0 |
| Demo turns passed / incorrect memory updates | price_comparison | 7 turns, 2 DB checks | 7/7 / 0 |
| End-to-end task success | all demos | 25 turns | 100.0% |

### Table 5 data — ablations

Exp1 single vs multi-frame OCR: single-first 94.2% (n=52), multi-frame 92.3% (n=52), single over all frames 86.5% (n=260 frames)

| Config | n | known recognition | FAR | FRR | wrong identity | overall |
|---|---|---|---|---|---|---|
| test_yolo_3refs | 132 | 68.3% | 23.6% | 31.7% | 2 | 72.7% |
| exp2_center_crop_3refs | 132 | 28.3% | 1.4% | 71.7% | 0 | 66.7% |
| exp3_yolo_1ref | 132 | 51.7% | 18.1% | 48.3% | 5 | 68.2% |
| exp3_center_1ref | 132 | 10.0% | 0.0% | 90.0% | 0 | 59.1% |

Threshold sweep (test split, 3 refs): min_sim / margin / FAR / FRR / accuracy
- 0.45 / 0.0 / 52.8% / 25.0% / 59.8%
- 0.45 / 0.04 / 31.9% / 31.7% / 68.2%
- 0.45 / 0.08 / 9.7% / 36.7% / 78.0%
- 0.5 / 0.0 / 36.1% / 26.7% / 68.2%
- 0.5 / 0.04 / 23.6% / 33.3% / 72.0%
- 0.5 / 0.08 / 5.6% / 38.3% / 79.5%
- 0.55 / 0.0 / 22.2% / 31.7% / 73.5%
- 0.55 / 0.04 / 18.1% / 38.3% / 72.7%
- 0.55 / 0.08 / 2.8% / 43.3% / 78.8%
- 0.6 / 0.0 / 9.7% / 33.3% / 79.5%
- 0.6 / 0.04 / 6.9% / 40.0% / 78.0%
- 0.6 / 0.08 / 0.0% / 45.0% / 79.5%
- 0.65 / 0.0 / 2.8% / 43.3% / 78.8%
- 0.65 / 0.04 / 1.4% / 46.7% / 78.0%
- 0.65 / 0.08 / 0.0% / 50.0% / 77.3%

Calibration split best rows: 0.52/0.0: FAR 0.0%, FRR 43.8%, acc 80.6%; 0.52/0.02: FAR 0.0%, FRR 43.8%, acc 80.6%; 0.52/0.04: FAR 0.0%, FRR 43.8%, acc 80.6%

Exp5 threads (model mean ms 1t -> 4t): yolov8n 76.2 -> 31.3; mobilenet_v3_small 2.3 -> 0.8; ppocrv5_det 289.4 -> 99.0; ppocrv5_rec 7.6 -> 5.2; vosk-small-en-in-0.4 (restricted) 66.4 -> 57.4; vosk-small-en-in-0.4 (unrestricted) 333.6 -> 304.6; piper en_US-lessac-medium 267.5 -> 281.3

Exp7 DB scale (4 threads run):

| objects | embeddings | search median ms | SQLite load ms | index MB |
|---|---|---|---|---|
| 10 | 30 | 0.016 | 0.4 | 0.12 |
| 100 | 300 | 0.050 | 2.3 | 1.23 |
| 1000 | 3000 | 4.066 | 58.1 | 12.29 |
| 10000 | 30000 | 4.296 | 494.1 | 122.88 |
