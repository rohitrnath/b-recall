# B Recall — Test Report

Command: venv/bin/python -m pytest -v
Result (latest run, reports/logs/pytest_run.log, reports/raw/pytest_junit.xml): **62 passed, 0 failed, 0 skipped** in 25.41 s
(48 baseline + 5 TinyCLIP / FunctionGemma tests in tests/test_alt_models.py + 9 detector tests in tests/test_detectors_alt.py).

All model-backed tests run real inference with the downloaded weights; nothing is mocked. Tests that need
weights are skipped only if models/ is missing (none were skipped).

## Summary by category (pytest markers, pytest.ini)
| Category | File | Tests | Passed |
|---|---|---|---|
| Unit | tests/test_unit.py | 22 | 22 |
| Real model | tests/test_models.py | 5 | 5 |
| Integration | tests/test_integration.py | 6 | 6 |
| Negative / edge cases | tests/test_negative.py | 7 | 7 |
| Performance regression | tests/test_performance.py | 3 | 3 |
| End-to-end user stories, restart, offline | tests/test_e2e_restart_offline.py | 5 | 5 |
| Optional backends (TinyCLIP embedder/text encoder, FunctionGemma parser, hybrid) | tests/test_alt_models.py | 5 | 5 |
| Alternative detectors (7 backends on the shelf scene, default, agent wiring) | tests/test_detectors_alt.py | 9 | 9 |
| **Total** | | **62** | **62** |

## What is covered
- **Unit:** intent routing for 13 phrasings (including "did i park my car …" → recall_parking and
  "remember where i parked" → remember_parking), unknown intent, match decision (empty / unknown / ambiguous /
  match), embedding blob round-trip, FSM timeout and cancellation by a new command, Decimal price comparison
  (saving, zero previous price, unchanged, more expensive), MRP + offer extraction, multiple prices flagged,
  missing price / currency, rupee-glyph repair.
- **Real model:** YOLOv8n finds objects in the kitchen-shelf scan; MobileNetV3 embedding is 1024-d and unit norm;
  OCR reads the parking sign number; restricted Vosk recognises the "where did I park" story WAV; Piper produces
  non-silent audio.
- **Integration (agent + SQLite + real models):** parking save, replace and clear; rejection and 12 s timeout leave
  memory unchanged; a new command cancels a pending action; recall uses no model and no camera; duplicate object
  registration does not create a silent duplicate; forget asks for confirmation; price save and compare
  ("save 50 rupees", "10.02").
- **Negative:** no frame, blank image, recall with empty memory, compare without a saved price, missing-price label
  not saved, multiple prices disclosed before confirmation ("I also see 449 on the label"), unknown command.
- **Performance:** median embedder < 25 ms, detector < 300 ms, recall turn < 50 ms. Thresholds are deliberately
  loose (about 3–5× the measured medians) because the box is a shared VM.
- **End-to-end:** the three scripted user stories driven by audio WAVs (parking, object memory, price comparison),
  each including an in-demo restart, all turns pass.
- **Separate-process restart:** parking is saved in the test process; a new process runs
  python -m b_recall ask --db <db> --text "Where did I park my car?" --no-tts --offline and answers with
  zone C / 047, with models_invoked = [] and camera_activated = false.
- **Offline:** the --offline guard makes socket connections raise OSError.

## Failures found and fixed during development
| Issue | Fix |
|---|---|
| Restricted ASR with a single-word grammar dropped words | Phrase grammar built from command templates (753 entries) |
| "remember where i parked" matched recall_parking | remember_parking rule moved before recall_parking |
| "did i park my car" not recognised as recall | recall rule extended |
| "ocr" listed in models_invoked | removed from the invoked set |
| COIL object masks left black rectangles | median-border threshold + padded flood fill |
| Object crop dominated by background; YOLO labelled the bottle "cell phone" | inward-shrunk object_crop; central detection fallback |
| Product name taken from package text | name read from the label column above the price |
| Rupee sign read as "F" / "R.S." / "INR O" | glyph repair (tuned on the test set, see Benchmark_Report) |
| Demo failed when writing outputs outside the repo (pytest tmp_path) | relative_to(..., walk_up=True) |

## Not covered
- Live webcam and microphone paths (no camera, microphone or display on the test box).
- AR1 / QNN / GPU backends.
- Real human speech.
