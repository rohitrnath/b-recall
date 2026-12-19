# Full-frame replay and validation

## What was tested

Both profiles processed the same **27 real inputs**. There were 33 scored checks per profile because some images support more than one question. These were development checks used to inspect and improve the pipeline. They are correlated and too small to estimate deployment accuracy.

| Input | Count | Source and framing |
|---|---:|---|
| Kitchen | 6 | [Project Aria Gen 2](https://www.projectaria.com/async/sample/download/?bucket=core&filename=aria_gen2_sample_data_1.vrs) RGB, 2,560 × 1,920. Natural hand motion, appliances, countertop clutter and peripheral objects. |
| Living room | 8 | [Project Aria Gen 1 MPS recording](https://github.com/facebookresearch/projectaria_tools/tree/8db1ea8e0a6b8820a26d949078c9cbfedb7d7c94/data/gen1/mps_sample) RGB, 1,408 × 1,408. Fisheye image rotated upright, with a head turn across seating, a coffee table and wall clock. |
| Indian street and vehicle photos | 11 | [DataCluster Labs](https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset). Different vehicle types, distance, glare, nearby traffic, competing signs and two-line plates. |
| Garage | 2 | [Underground parking collection](https://huggingface.co/datasets/shangzx/Underground-Parking-Lot-Empty-Slot-Detection-Dataset). Adjacent painted numbers and an aisle with no readable bay. |

Only the Aria recordings are glasses captures. The street and garage photographs test framing and clutter. They do not establish a particular optical field of view or performance on Lenskart B. No object boxes, ground-truth crops, overlays, generated backgrounds or known target coordinates were supplied to inference. Model preprocessing still resizes inputs. The GUI and replay use the same profile settings and quality gates.

## Results

The test host ran Python 3.12 on an x86-64 CPU, with four model threads, a local llama.cpp b13401 server, Qwen3.5-0.8B Q4_0, the F16 projector and YOLOX-S at 0.35. The text router used the default rules. Replay used typed requests and an isolated database per profile.

| Check | Lightweight | Generic | Scoring |
|---|---:|---:|---|
| Scene target mentioned | 10/12 | 9/12 | One specified object appeared in the detector labels or spoken caption, including alternate names. |
| Spatial or color question | 3/3 | 3/3 | The short answer contained the correct color or side. Both called Qwen. |
| Same clock after head movement | 3/3 | 3/3 | Register in frame 90, confirm, then recognize in 84, 78 and 72. One physical object. |
| Single-target plate recall | 8/10 | 8/10 | Exact normalized OCR text after capture, confirmation, listing photos and disconnecting replay input. Two abstentions and no incorrect number returned. |
| Ambiguous or missing target | 5/5 | 5/5 | Multiple plates, adjacent bays, blank garage aisle, two bottles, absent backpack. No unsupported selection. |

**Scene response time** across the 11 requests that reached a visual model had a median of 208 ms for lightweight and 3,801 ms for generic. The one quality rejection is excluded from latency and counted as a miss in coverage. These are single-run, mixed cold and warm replay timings including image decode, routing and inference. They exclude speech, physical camera acquisition and server startup. Use them to choose a demo profile. They are not FPS, wearable latency or a controlled hardware benchmark.

### Objects in the Aria frames

| Input frame | Target | Lightweight | Generic |
|---|---|---|---|
| Kitchen 40 | Soap bottle beside tap | Found two bottles | Mentioned bottles |
| Kitchen 80 | Refrigerator on the left | Found | Mentioned |
| Kitchen 120 | Bowl on counter | Found | Mentioned |
| Kitchen 180 | Sink below window | Found | Mentioned |
| Kitchen 340 | Knife near lower edge | Found | Described cutting, omitted knife |
| Kitchen 380 | Toaster on right | Reported only a person, so no Qwen fallback | Mentioned toaster |
| Room 12 | Sofa at left | Found | Mentioned |
| Room 48 | Chair | Frame quality rejected | Frame quality rejected |
| Room 78 | Book on coffee table | Found | Reply reached the 96-token limit and was rejected |
| Room 84 | Wall clock | Found | Mentioned |
| Room 90 | Wall clock near upper right | Found | Mentioned |
| Room 102 | Chair near edge | Found | Mentioned |

Object mentions measure coverage only. A caption can name the clock and still invent other details. In room 90, Qwen also mentioned a stove and sink that were not evident in the view. YOLOX-S can also overcount furniture. Prefer a targeted question when the answer matters.

### Examples and failure analysis

- “Look now, what color is the chair on the far right?” returned “yellow” in room 42. “Which side is the refrigerator on?” returned “left” in kitchen 80. Both profiles also answered “right” for the clock in room 90.
- For the clock, the detector center moved from about 74% of frame width at enrollment to 14% in room 72. The tool answered “Yes, this looks like your clock.” The workflow checks viewpoint change. It does not establish discrimination between similar clocks.
- Single-vehicle reads were exact for road 30, 35, 36, 37, 40, 41, 43 and 46. The truck in road 34 was too uncertain. The plate near the right edge in road 44 had a letter O in a digit position. Both triggered a closer-view request. Road 27 had several vehicles. A weaker second reading now vetoes selection of the strongest plate.
- “Remember my parking” on the two-bay garage frame returned “I can see 8F-165, 8F-166. Show just one parking number before saving.” Neither parking case demonstrates a successful single-bay save. Test that separately at the venue.
- The 48-token generic response limit cut off three busy room views. Increasing the limit to 96 recovered two of those answers, improving scene target coverage from 7/12 to 9/12 on this development set. A trial prompt asking for a comma-separated list made completion worse and was discarded.

### Other checks

A clean checkout with dependencies, models and optional frames passed **101 tests**. Two Tk tests were skipped because no display server was available. Without the optional data or models, 88 tests passed and 15 were skipped. Both terminal profiles started and handled a parking recall. The local vision endpoint, one-shot WAV output and the fallback from an ungrounded Qwen text classification were checked.

A separate six-command Piper-to-Vosk audio check routed five commands correctly. One synthesized “What can you see?” became “scan you see” and selected scene scanning. This is a diagnostic, not a live microphone accuracy measurement. Verify the microphone, speaker, camera, GUI and single-bay parking in the actual demonstration setting. Have typed input available.

## Reproduce the checks

1. Install the runtime as described in the [README](../README.md). Fetching the optional data needs internet access and several hundred MB of local storage. Check the source terms before downloading. The image collection is excluded from Git. The [source manifest](../tests/field_sources.json) contains exact URLs, file hashes, frame indices and reference plate digests.
2. Use a separate environment for VRS decoding to avoid mixing desktop and headless OpenCV packages.

```bash
python3.12 -m venv .venv-field
.venv-field/bin/python -m pip install projectaria-tools==2.4.1 opencv-python-headless==5.1.0.95
.venv-field/bin/python tests/fetch_views.py
```

3. Start the server in a separate terminal. From the root of the checkout, run the paired evaluation and regression tests.

```bash
source .venv/bin/activate
python -m pip install pytest
python -m b_recall doctor --server
python tests/field_replay.py
python -m pytest -q
```

The replay writes `outputs/field/replay.csv` with each target, pass flag, route, elapsed milliseconds and result. It omits raw plate values. Scores are descriptive, so inspect the CSV even when the script completes. Test assets and reports remain under the ignored `outputs/field/` directory.

4. On a graphical desktop, run the display checks and try the same full frame in the GUI.

```bash
B_RECALL_GUI_TEST=1 python -m pytest -q tests/test_live_gui.py
python -m b_recall live --gui --pipeline lightweight --preview-file outputs/field/sample-90.png --db data/preview.db
```

Use `--pipeline generic` on the same image for comparison. Try “What can you see?” followed by “Look now, which side of the room has the clock, left or right?”
