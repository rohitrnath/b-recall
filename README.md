# B Recall — offline visual memory agent for smart glasses

B Recall is a fully offline, CPU-only (batch size 1) Python 3.12 agent that lets a wearer of smart glasses
**remember where they parked**, **remember personal objects and where they were last seen**, and
**remember and compare product prices** — by voice, with spoken answers, and with explicit confirmation
before anything is written to memory.

Eventual target device: Lenskart B on Qualcomm Snapdragon AR1 Gen 1. Everything in this repository was
measured on a desktop x86 CPU; nothing has been run on AR1 hardware (see [docs/AR1_Deployment_Plan.md](docs/AR1_Deployment_Plan.md)).

## Features
- Voice commands → Vosk speech recognition (restricted command grammar by default) → deterministic intent parser → agent state machine with 10 s confirmation timeout → tools → Piper text-to-speech.
- Parking: multi-frame PP-OCRv5 reading of floor / zone / bay with consensus, recall without camera, "is this where I parked" verification, replace and clear (both confirmed).
- Objects: YOLOv8n target selection, MobileNetV3-small 1024-d embeddings, cosine matching with a calibrated threshold, registration, scene scan, recognition, recall, list, last-seen, forget (confirmed).
- Prices: PP-OCRv5 reading of name / quantity / price / MRP / currency, Decimal comparison, package-size normalisation (per 100 g), ambiguity disclosure for multiple prices.
- Memory: SQLite (WAL, transactional) + exact NumPy cosine search; embeddings stored with encoder id, version and dimension.
- Ordinary location recall uses only the database. Saved-photo questions can run local vision on a confirmed snapshot with the camera off.
- Replay (headless) camera and live webcam / push-to-talk modes; HUD overlay, annotated images, demo videos, WAV answers, JSONL execution log.
- The offline flag blocks socket connections for the process.

## Ask about an earlier photo

[Local photo memory, setup, privacy and results](docs/Photo_Agent.md) covers “Capture an image”, “Yes” and “What was the vehicle number in that photo?”.
The agent can also read text, list objects, select named photos and optionally answer open-ended questions with Qwen3.5-0.8B vision. Confirmed photos persist in the local SQLite database until deleted.

## Live demo and Qwen3.5-0.8B

See the [desktop setup, measurements and demo script](docs/Live_Demo.md) and [per-case results](results/live/).
Use a separate environment with requirements-live.txt for GUI OpenCV and microphone support.
Start with `python -m b_recall live --offline --push-to-talk --warmup`.
For optional local routing, add `--orchestrator rules-qwen35` after starting the text server.
The existing `--backend qwen` selects a different model for vision.

## Setup
~~~bash
cd b-recall
uv venv --python 3.12 venv            # or: python3.12 -m venv venv
uv pip install --python venv/bin/python -r requirements.txt
venv/bin/python -m b_recall setup     # downloads models, verifies SHA-256 (b_recall/config/models.json)
venv/bin/python -m b_recall setup --optional   # optional: TinyCLIP source + FunctionGemma GGUF; then export TinyCLIP:
#   venv-export/bin/python scripts/export_tinyclip.py
# optional parsers/embedders: set embedder.type: tinyclip or agent.intent_parser: functiongemma|hybrid in a config override
venv-export/bin/python scripts/export_detectors.py   # optional: alternative detectors -> models/detectors/ (needs ultralytics + transformers in venv-export)
venv/bin/python scripts/make_detector_grids.py   # detector side-by-side overlays -> reports/visual_eval/detectors/
venv/bin/python scripts/make_visual_eval.py   # overlay visual evaluation -> reports/visual_eval/index.html (gitignored; shipped as b-recall-visual-eval.zip); small contact sheets: reports/visual_eval_preview/
venv/bin/python -m b_recall doctor    # checks runtimes, model files, hashes
~~~
Weights live in models/ (gitignored, ~187 MB unpacked) and can always be re-downloaded with setup.
COIL-100 and Wikimedia photos used for generating samples are cached in data_cache/; the generated
samples themselves (647 images, 325 WAVs, ground truth) are committed under samples/.

## Commands
~~~bash
venv/bin/python -m b_recall demo --all --headless --offline
venv/bin/python -m b_recall demo --scenario parking
venv/bin/python -m b_recall demo --scenario object_memory
venv/bin/python -m b_recall demo --scenario price_comparison
venv/bin/python -m b_recall ask --db outputs/demo/parking/demo.db --text "Where did I park my car?" --offline
venv/bin/python -m b_recall live --camera 0 --push-to-talk --threads 4
venv/bin/python -m b_recall benchmark --device cpu --threads 1 --warmup 10 --runs 100
venv/bin/python -m b_recall benchmark --device cpu --threads 4 --warmup 10 --runs 100
venv/bin/python -m b_recall calibrate
venv/bin/python -m b_recall evaluate
venv/bin/python -m pytest -q
venv/bin/python scripts/make_tables.py    # regenerates reports/tables.md from reports/raw
venv/bin/python scripts/make_charts.py    # regenerates reports/charts/*.png from reports/raw
venv/bin/python scripts/generate_samples.py   # regenerates samples (needs data_cache; --skip-audio keeps audio)
~~~
Demo outputs go to outputs/demo/<scenario>/ (result.json, annotated/, wav/, execution_log.jsonl, <scenario>_demo.mp4).
A copy of the demo outputs is committed in reports/demo_outputs/.

## Optional Qwen3-VL perception backend (experiment)
~~~bash
bash scripts/build_llama_cpp.sh                       # pinned llama.cpp b13401, CPU only, no curl/ssl
venv/bin/python -m b_recall setup --backend all       # + Qwen3-VL-4B Q4_K_M + mmproj F16, SHA-256 + licence check
venv/bin/python -m b_recall doctor --backend all      # hashes, pinned version, CPU-only placement
venv/bin/python -m b_recall demo --all --headless --offline --backend qwen     # or: hybrid
venv/bin/python -m b_recall compare --backends baseline,qwen,hybrid --device cpu --threads 1,4 --warmup 10 --runs 100 --workflow-runs 30 --seed 42 --offline
venv/bin/python -m b_recall compare --run-id <run_id> --report-only            # rebuild report.md from raw rows
~~~
perception.mode: baseline (default) | qwen (Qwen3-VL for labels and objects; OCR/YOLO/MobileNet calls raise RoutingViolation) |
hybrid (Qwen3-VL for parking/price labels, YOLOv8n + MobileNetV3 for objects). Results and recommendations:
[docs/Qwen_Comparison.md](docs/Qwen_Comparison.md); raw data under results/qwen_comparison/<run_id>/.

## Results at a glance (desktop x86 CPU, shared VM — see Benchmark_Report for caveats)
- All three demos pass every turn: parking 7/7, object memory 11/11, price comparison 7/7; 0 incorrect memory updates.
- pytest: 62/62 passed (48 baseline + 5 TinyCLIP / FunctionGemma + 9 alternative-detector tests).
- End-to-end median (4 threads, end of speech → first playable audio): remember parking 854 ms, verify parking 763 ms, recall parking 166 ms, register object 339 ms, recognize object 172 ms, recall object 188 ms, remember price 349 ms, compare price 324 ms.
- Peak RAM: 986 MB (benchmark process, 4 threads).

## Documentation
| Document | Content |
|---|---|
| [docs/Architecture.md](docs/Architecture.md) | components, data flow, agent FSM, memory schema (Mermaid) |
| [docs/Qwen_Comparison.md](docs/Qwen_Comparison.md) | Qwen3-VL-4B (llama.cpp CPU) vs baseline vs hybrid: accuracy, routing, state transitions, latency, RAM, recommendation per story |
| [docs/Detector_Comparison.md](docs/Detector_Comparison.md) | YOLOv8n vs YOLO11n, YOLO26n/s, D-FINE-N, RT-DETRv2-S, RT-DETR-L: COCO subset, own-sample recall, downstream accuracy, latency, AR1 notes |
| [docs/Model_Comparison.md](docs/Model_Comparison.md) | TinyCLIP vs MobileNetV3-small and FunctionGemma vs rules: accuracy, latency, size, RAM, AR1 recommendation |
| [docs/Model_Analysis.md](docs/Model_Analysis.md) | models, licences, sizes, formats, precision, AR1 suitability |
| [docs/Benchmark_Report.md](docs/Benchmark_Report.md) | Tables 1–6, ablations, caveats |
| [docs/Test_Report.md](docs/Test_Report.md) | test suite and results |
| [docs/AR1_Deployment_Plan.md](docs/AR1_Deployment_Plan.md) | port to Snapdragon AR1 / HTP |
| [docs/Reference_Repo_Comparison.md](docs/Reference_Repo_Comparison.md) | comparison with qdrant-glasses (commit a5c0327) |
| [docs/Demo_Script_90s.md](docs/Demo_Script_90s.md) | 90-second hackathon demo script |

## Qwen comparison result (FINAL-PARTIAL, desktop x86 CPU, 4 threads)
The run was stopped on request at 13:21 IST on 17 Dec 2026. Accuracy (all 247 cases x 3 modes), state transitions
(all modes), baseline workflow (30 replays/story) and qwen workflow (5/story) are measured; hybrid workflow is partial;
standalone timing at 4 and 1 threads and baseline workflow at 1 thread were **not measured**.
Parking exact 48/48 baseline vs 46/48 qwen/hybrid; shopping full success 20/26 vs 26/26; objects overall 120/162 vs 145/162
(untuned: parking 40/40 vs 39/40, shopping 15/18 vs 18/18, objects 116/155 vs 140/155). Median per-case latency for Qwen is
62x-872x the baseline, and there were 0 unintended writes in every mode. Verdict: one VLM does not replace all three vision
components on this CPU; keep the baseline, with hybrid as an optional accuracy mode. Details: [docs/Qwen_Comparison.md](docs/Qwen_Comparison.md).

## Known limitations
- Alternative detectors (YOLO26n/s, YOLO11n, D-FINE-N, RT-DETRv2-S, RT-DETR-L) are selectable with detector.type; YOLOv8n stays the default (see docs/Detector_Comparison.md; D-FINE-N was most accurate on our samples). YOLO27 is not released yet.
- Optional advanced models TinyCLIP and FunctionGemma (spec §10) were evaluated in a follow-up; neither replaced the defaults (see [docs/Model_Comparison.md](docs/Model_Comparison.md)).
- QNN HTP / Adreno GPU / LiteRT GPU backends are declared but not executed (no Qualcomm hardware here); selecting them raises BackendUnavailable and falls back loudly to CPU.
- Test audio is Piper TTS (clean or with synthetic noise) — optimistic versus real speech through glasses microphones.
- Parking signs and price labels are synthetic; object samples are COIL-100 photos composited on backgrounds plus 22 Wikimedia photos.
- Object matching false-rejection is high (31.7% on the test split at the calibrated threshold).
- Latency was measured on a shared VM with other workloads running (load average 7.8–12.4 at benchmark start).
- YOLOv8n weights are AGPL-3.0 (Ultralytics); check licensing before commercial use.

## Models and datasets in this repository
Baseline and optional models (`models/`) and the source datasets (`data_cache/`: COIL-100 images, Wikimedia Commons photos, COCO val500 subset) are committed.
Files above GitHub's 100 MB limit are release assets on the `models-v1` release of this private repository, together with the optional Qwen3-VL backend:

| release asset | install to | SHA-256 |
|---|---|---|
| Qwen3VL-4B-Instruct-Q4_K_M.gguf.part00 + .part01 (split; rejoin below) | models/qwen3vl/Qwen3VL-4B-Instruct-Q4_K_M.gguf | rejoined: 66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a |
| mmproj-Qwen3VL-4B-Instruct-F16.gguf | models/qwen3vl/ | 256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331 |
| llamacpp-b13401-cpu-x86_64-linux.tar.gz (llama-server, llama-mtmd-cli) | extract in models/ | 1fad77c0b350458cf1d1f66910c0e4bd2f65f36d07275c8da6d324c8a30b7e7c |
| rtdetr-l.onnx | models/detectors/ | d848b6b8984bf37ab0d507652d78747d6d8935651f473c7778f356e1a9cfe711 |
| functiongemma-270m-it-q8_0.gguf | models/functiongemma/ | 83940d4dd9676710856f43523bed096164a595a96f6b34771610a03937de5270 |
| coil-100.zip (extracted images are committed) | data_cache/ | fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7 |
| val0.parquet | data_cache/coco/ | dc7a465827eab75e825eb38c9993e6b04fcf918fc2f034504d5760aedfa71d7c |
| b-recall-visual-eval.zip | reports/visual_eval/ | a6ed86505d320722ddf31418ba1dff7abf70239b17ff4c7159a6fb198648203d |

~~~bash
gh release download models-v1 -R rohitrnath/b-recall -D release_assets      # needs gh auth (private repo)
cat release_assets/Qwen3VL-4B-Instruct-Q4_K_M.gguf.part* > models/qwen3vl/Qwen3VL-4B-Instruct-Q4_K_M.gguf
sha256sum models/qwen3vl/Qwen3VL-4B-Instruct-Q4_K_M.gguf                     # must match the table
tar -xzf release_assets/llamacpp-b13401-cpu-x86_64-linux.tar.gz -C models/
venv/bin/python -m b_recall setup --backend qwen   # does the above automatically via gh, falls back to Hugging Face (GGUFs) / local build (llama.cpp)
~~~
The Q4_K_M file is 2,497,281,664 bytes, above the 2 GB release-asset limit, hence the two parts (split -b 1900M).
The llama.cpp binaries are x86-64 Linux (glibc); on other platforms run scripts/build_llama_cpp.sh.
Databases (*.db), outputs/ and virtualenvs are not committed.
