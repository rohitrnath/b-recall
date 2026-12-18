# YOLOX for B Recall on real photographs

The default detector is **YOLOX-S at 0.35**. At comparable precision it found 190 more ground-truth objects on the 400 held-out photos. YOLOv8n remains a faster optional alternative. Both models use 640 × 640 input. The extra detector latency matters most during multi-frame registration.

## Try it

With the [desktop environment](../README.md#install-once) active, run normal setup to install the official [Megvii YOLOX-S ONNX model](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/demo/ONNXRuntime/README.md) and verify its SHA-256.

~~~bash
python -m b_recall setup --models-only --no-samples
python -m b_recall live --gui --pipeline lightweight --offline --push-to-talk --warmup
~~~

Keep the local Qwen3.5 server running for open questions and empty detector output. The detector itself runs offline without that server. For the previous detector, install it with `python -m b_recall setup --backend yolov8n` and add `--detector yolov8n`. The other model names are `yolox-tiny` and `yolox-nano`. Both `live` and `ask` accept these options. For a persistent configuration, set `detector.type` and `detector.conf_threshold` in [default.yaml](../b_recall/config/default.yaml).

In lightweight mode, “What can you see?” uses this detector. In generic mode, Qwen still answers that question directly. Both profiles use the configured detector for ordinary object registration and recognition. Changing detectors does not change OCR, transcription, language routing or the embedding model. When comparing object memories use separate databases, since the detector can change the crop used for an embedding.

## The comparison

The main experiment used **600 distinct, unmodified photographs** and 4,727 annotated objects from [COCO validation](https://huggingface.co/datasets/detection-datasets/coco). There were 300 random scenes and 300 additional scenes with 30 per requested category. The test also used 22 [original Wikimedia photographs](../samples/objects/real/ATTRIBUTION.json) as a separate check. Synthetic shelf images, composed scenes and augmented variants contributed no scores to the tables.

### Same settings on all 600 photos

All models used confidence 0.25, class-wise NMS at 0.45 and up to 50 detections per frame. A match requires the correct class and a box IoU of at least 0.50. Scores are micro-averaged at this operating point. Small objects have an annotated area below 1,024 square pixels.

| Detector | Input | Precision | Recall | F1 | Small-object recall | Correct selections / 300 | Median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 640 | 72.8% | 49.3% | 58.8% | 21.3% | 136 | 86.9 / 229.3 |
| YOLOX-Nano | 416 | 64.8% | 41.3% | 50.5% | 11.6% | 112 | 14.2 / 22.3 |
| YOLOX-Tiny | 416 | 66.4% | 50.1% | 57.1% | 19.7% | 146 | 43.3 / 55.8 |
| YOLOX-S | 640 | 65.3% | 59.3% | 62.2% | 34.6% | 175 | 162.7 / 205.3 |

YOLOX-S found 2,803 true positives versus 2,330 with YOLOv8n. It also produced 1,490 false positives versus 870. YOLOX-Tiny was fast but lost precision. Nano traded away too much small-object recall for this use case. The smaller variants also missed the right-hand cup in the legacy synthetic shelf regression at 0.25. Those two specific misses are marked as expected failures. All three YOLOX versions found a cup in the independent real mug smoke test.

### Selecting the object a person names

This uses B Recall's [target selector](../b_recall/skills/object_memory.py) before image-quality gates. A selection counts only if it matches a box of the requested class. If several such objects appear, any matching instance counts. This tests localization, not ownership or identity.

| Requested object | YOLOv8n | YOLOX-Nano | YOLOX-Tiny | YOLOX-S |
|---|---:|---:|---:|---:|
| Bottle | 14 | 11 | 14 | 21 |
| Cup | 17 | 15 | 17 | 23 |
| Cell phone | 13 | 13 | 16 | 17 |
| Laptop | 20 | 18 | 18 | 22 |
| Keyboard | 20 | 15 | 21 | 18 |
| Mouse | 19 | 18 | 23 | 24 |
| Remote | 6 | 5 | 10 | 8 |
| Backpack | 6 | 4 | 5 | 9 |
| Handbag | 5 | 1 | 7 | 11 |
| Suitcase | 16 | 12 | 15 | 22 |

YOLOX-S gained 49 correct selections and lost 10 compared with YOLOv8n. Examples include a phone held in front of a person eating a hot dog (COCO 334309, YOLOX-S found the phone at 0.85) and a keyboard partly covered by a cat (311789, YOLOv8n found the keyboard at 0.71, YOLOX-S only reported the cat). In a bathroom scene (241319), YOLOX-S found the soap bottle at 0.28. Raising the threshold to 0.35 drops that detection.

On the 300 random scenes alone, YOLOX-S recall rose to 60.3% from 50.8%, with precision falling to 65.5% from 74.1%. The separate Wikimedia check asked whether the principal class appeared anywhere among detections. Of 16 photos with a supported subject, the counts were 9 for YOLOv8n, 6 for Nano, 11 for Tiny and 10 for S. Six wallet images were out of vocabulary. COCO-trained detectors have no dedicated wallet or key class. A small set of close-ups can rank the models differently from cluttered scenes.

## Choosing the threshold

Every third image within each randomized group went to calibration (200 images). The remaining 400 images, including 200 named-object cases, were held out. We chose the lowest threshold in 0.10–0.50 at increments of 0.05 that reached YOLOv8n's calibration precision at 0.25. At **0.35**, YOLOX-S maintained similar precision on the held-out split and improved recall by 5.9 percentage points. The alternative 0.30 maximized calibration F1 for YOLOX-S.

| Held-out operating point | Precision | Recall | F1 | Small-object recall | Named selections / 200 | False positives |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n 0.25 | 73.3% | 48.9% | 58.7% | 21.8% | 92 | 577 |
| YOLOX-S 0.25 | 65.5% | 58.7% | 61.9% | 34.4% | 117 | 1,001 |
| YOLOX-S 0.30 | 69.6% | 56.6% | 62.4% | 31.9% | 110 | 800 |
| YOLOX-S 0.35 | 73.7% | 54.8% | 62.8% | 29.3% | 109 | 632 |

## What reaches the registration prompt

We replayed “Remember my [object]” through the live orchestrator, with one original image per turn. That exercises the quality checks, named object selection, embedding and confirmation prompt. We declined each pending save. A success requires a correctly localized detector selection to reach the prompt. These counts measure readiness to register a target. They do not measure later identity recognition.

| Configuration | Correct prompts / 300 | Held-out correct prompts / 200 | Crop rejected / 300 | Full frame rejected / 300 |
|---|---:|---:|---:|---:|
| YOLOv8n 0.25 | 60 | 38 | 98 | 5 |
| YOLOX-S 0.25 | 83 | 57 | 124 | 5 |
| YOLOX-S 0.30 | 79 | 53 | 119 | 5 |
| YOLOX-S 0.35 | 79 | 53 | 112 | 5 |

On the complete set, YOLOX-S at 0.35 gained 28 correct prompts and lost nine relative to YOLOv8n. At 0.25, 88 of the 175 correctly selected YOLOX-S targets were subsequently rejected by the crop-quality check and four more by frame quality. In photo 334309, YOLOX-S detected the phone but the cropped view failed quality checks. In 22623, YOLOX-S at 0.35 correctly proposed saving the phone while YOLOv8n fell back to a centre crop. A practical next experiment is to request a closer view when the selected target fails quality checks. Leave the confirmation gate in place.

An empty scene detector result can invoke Qwen for a lightweight object-list question. In the 300 targeted scenes YOLOX-S always returned at least one label at 0.25, including 125 cases without a correctly selected target. A nonempty list alone is weak evidence that the desired item was found. For named registration, a guided centre crop can still be useful, but we give it no detector credit.

## Reproduce and inspect

Use the same environment with PyArrow. The preparation step needs about 807 MB of downloads if the two validation shards are missing. Cached inputs are verified against pinned SHA-256 values. The remaining steps can run offline. Use a lower worker count on memory-constrained hosts.

~~~bash
python -m pip install pyarrow==26.0.1
python -m b_recall setup --backend yolov8n
python -m b_recall setup --backend yolox
python -m b_recall.benchmarks.real_detectors prepare --fetch
python -m b_recall.benchmarks.real_detectors infer --workers 7
python -m b_recall.benchmarks.real_detectors evaluate
python -m b_recall.benchmarks.real_detectors timing --threads 4
python -m b_recall.benchmarks.real_detectors replay

python -m b_recall ask --offline --no-tts --db data/check.db --detector yolox-s --detector-conf 0.35 --frames outputs/real_detectors/photos/000000334309.jpg --text "What can you see?"
~~~

Open `outputs/real_detectors/review.html` locally after evaluation for side-by-side ground truth and model selections on all 59 disagreements. Keep the adjacent photos directory. The repository contains [case scores](../results/real_detectors/cases.csv), [thresholds and class metrics](../results/real_detectors/metrics.json), [latency samples](../results/real_detectors/timing.json) and [registration outputs](../results/real_detectors/registration.csv).

The image sampler uses seed 42, excludes scenes with long group annotation IDs because the source mirror omits the crowd flag, and draws without replacement. The group counts intentionally emphasize daily-use objects. Confidence sweeps filter predictions cached from 0.10, with a fixed NMS and box limit. YOLOX uses its own BGR pixel range, top-left placement, stride decoder and objectness times class probability. YOLOv8n retains its RGB normalization and centred letterbox.

Latency covers preprocessing, ONNX Runtime CPU inference and postprocessing on one image with four inference threads. Models ran separately on a shared x86 host with five warm-ups and the same 50 timed images. Times exclude file decode, camera, speech, Qwen and database operations. The shared host showed substantial timing variation. These are still photographs from public datasets. Neither head-mounted motion, low-light video nor Snapdragon AR1 performance was measured.
