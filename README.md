# B Recall — offline visual memory for smart glasses

B Recall answers questions about the current view and photos you saved earlier. It also remembers parking locations, personal objects and prices. The desktop agent uses a webcam or file replay, Vosk speech recognition, local perception models, SQLite and Piper speech output. The target is Lenskart B on Snapdragon AR1 Gen 1. All measurements below are from an x86 desktop environment. [AR1 deployment plan](docs/AR1_Deployment_Plan.md)

## Live desktop GUI

Start with **lightweight** for a live demonstration. Ask “What can you see?” and then “What color is this bottle?” to see the model selection change. Use **generic** on the same input for a Qwen description. Both modes use the same window, database schema, microphone controls and spoken replies.

![B Recall showing the question and spoken answer over a replay, with the analyzed frame at top right](docs/live-gui.jpg)

The replay uses [Raimond Spekking's bottle photograph](https://commons.wikimedia.org/wiki/File:Aachener_Kaiserbrunnen-Flasche-1819.jpg), resized for display. The photograph and its use in this screenshot are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Sample credits](samples/objects/real/ATTRIBUTION.json)

### Install once

Run from the repository root. The commands below use Linux, Bash and Python 3.12. Install Tk for your Python interpreter and PortAudio. Debian or Ubuntu packages include `python3-tk` and `libportaudio2`. The optional llama.cpp build uses Git, CMake and a C++17 compiler. Use a clean environment for the desktop requirements.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-live.txt
python -m tkinter
python -m b_recall setup --models-only --no-samples
python -m b_recall setup --backend photo-qa
bash scripts/build_llama_cpp.sh
~~~

Close the Tk test window to continue. The setup commands need network access for missing weights. Skip the build if you have the pinned llama.cpp b13401 server. Set `LLAMA_SERVER` to its executable path if it is outside `models/qwen3vl/bin/`.

### Start local vision in terminal 1

~~~bash
source .venv/bin/activate
bash scripts/start_router.sh --vision
~~~

Keep this process running. It loads Qwen3.5-0.8B Q4_0 and its F16 image projector on CPU at `127.0.0.1:18085`. Stop any text-only server on that port first. The same server can also handle optional text routing. Selective inference saves work per turn, but the server still holds its weights in RAM.

### Run one pipeline in terminal 2

~~~bash
source .venv/bin/activate

# Lightweight perception and selective Qwen vision
python -m b_recall live --gui --pipeline lightweight --camera 0 --push-to-talk --offline --warmup --db data/live-demo.db

# Generic Qwen vision using the same local memories
python -m b_recall live --gui --pipeline generic --camera 0 --push-to-talk --offline --warmup --db data/live-demo.db
~~~

Close the first window before switching profiles. Use `--camera 1` for a second camera. The GUI starts a **continuous preview** as soon as the window opens, including during saved-photo recall. Only a visual tool samples frames for analysis. A saved-photo question gets its pixels from SQLite. For camera-on-demand use `--headless` instead of `--gui`.

| Control | Behaviour |
|---|---|
| Type and press Enter or click Ask | Submit a question without a microphone. |
| Talk or F4 | Press once, wait for Listening, speak, then press again to finish. Partial and final transcripts appear over the preview. The GUI always offers this control in manual mode. |
| Spoken reply | Piper plays the displayed answer. The status changes to Speaking at the first audio write. Input resumes after playback drains to avoid feedback. Use `--no-tts` for text only. |
| Confirmation | Reply “yes” or “no” within 15 seconds after the prompt finishes. The gesture that stops recording never confirms an action. |
| Long answer | Scroll over the caption panel. The upper-right inset shows a tool frame or the saved photo ID. Boxes stay on that image even if the camera moves. |
| Esc or window close | Stop preview and leave the session. An in-progress model call or audio drain may take time to finish. |

For hands-free input replace `--push-to-talk` with `--voice`. Say “hey recall” before **every** turn including confirmations. This mode uses speech endpointing and a transcript prefix. Typing is disabled while hands-free listening is active. Restricted Vosk favours known commands. For new words try `--asr-mode unrestricted` or type. If microphone or speaker initialization fails, the UI falls back to typed input or text output.

### Default object detector

Both profiles use **YOLOX-S at 0.35 confidence** for object registration and recognition. Lightweight also uses it for object-list questions. Generic scene questions still go directly to Qwen. OCR stays unchanged. The normal setup command above downloads and verifies YOLOX-S. On an existing checkout, run it once after updating.

~~~bash
python -m b_recall setup --models-only --no-samples
python -m b_recall doctor
~~~

The [real-photo comparison](docs/YOLOX_Field_Photos.md) covers 600 annotated photos and 22 separate Wikimedia images. On the 400 held-out images, YOLOX-S at 0.35 raised recall from 48.9% to 54.8% at similar precision. The four-thread desktop median increased from 87 to 163 ms per frame in the fixed-threshold timing test.

To try another detector, both `ask` and `live` accept `--detector` and `--detector-conf`. YOLOv8n retains its 0.25 threshold. Run `python -m b_recall setup --backend yolox` to install the optional Nano and Tiny variants alongside S.

~~~bash
python -m b_recall setup --backend yolov8n
python -m b_recall live --gui --pipeline lightweight --offline --warmup --push-to-talk --detector yolov8n
~~~

### Replay without a webcam or run without a GUI

~~~bash
# Same source for preview and tool calls. Change lightweight to generic for comparison.
python -m b_recall live --gui --pipeline lightweight --offline --preview-file samples/objects/real/bottle_A_view1.jpg --db data/replay.db

# Use any local MP4, AVI, MOV, MKV or WebM supported by your OpenCV build.
python -m b_recall live --gui --pipeline generic --offline --preview-file /path/to/clip.mp4 --db data/replay.db

# Terminal only, camera on demand. Press Enter to start and stop each recording.
python -m b_recall live --headless --pipeline lightweight --camera 0 --offline --push-to-talk --db data/live-demo.db

# Baseline detector and OCR only. No Qwen server required.
python -m b_recall live --gui --offline --camera 0 --db data/baseline.db
~~~

Still images count as a single observation. A looping clip is better for multi-frame parking and object tools. File replay replaces the webcam. Without `--gui` the original live command keeps its terminal input and optional per-turn OpenCV HUD. Use `--headless` to suppress both displays.

## Architecture and routing

~~~mermaid
flowchart TD
    Source["Webcam or replay"] --> Frame["Single capture thread"]
    Frame -->|latest frame| UI["Tk preview and captions"]
    Frame -->|fresh snapshots on request| Tools["Perception tools"]
    Mic["Microphone"] --> ASR["Vosk"]
    ASR -->|partial transcript| UI
    ASR -->|final transcript| Agent["Agent worker and confirmation state"]
    UI -->|typed question| Agent
    Agent -->|live or saved question| Tools
    Agent <-->|memory and confirmed writes| DB[("SQLite")]
    DB -->|selected JPEG| Tools
    Tools -->|answer and evidence| Agent
    Agent -->|question, response and timing| UI
    Agent --> Piper["Piper and speaker"]
    Piper -->|playback status| UI
~~~

- [PreviewCamera](b_recall/vision/preview.py) owns the only OpenCV capture handle. It publishes the latest frame, drops old preview frames and retries after disconnects. A tool waits for fresh frames with a three-second deadline. Standard freshness, blur and exposure checks still apply.
- [LiveWindow](b_recall/ui/live_window.py) runs on the main thread. The [live worker](b_recall/live.py) owns ASR, orchestration, SQLite, inference and playback. Queues carry commands and display updates. Preview FPS measures frames displayed, independent of model throughput. The inset shows a representative frame for multi-frame tools.
- [Intent parsing](b_recall/agent/photo_intent.py) separates live questions from saved-photo references. Say “Look now, what is on the table?” to direct a new question to the current view. Use “in the last photo”, a photo number or a name to select stored evidence. A confirmed save or selection supports short follow-ups for up to 90 seconds.
- [Photo and live QA](b_recall/skills/photo_memory.py) share the routing below. Only a requested image goes to the local Qwen server. Generated answers are read-only text. They never execute memory actions.

| Request | `--pipeline lightweight` | `--pipeline generic` |
|---|---|---|
| “What can you see?” or “What objects are in photo 1?” | The selected detector (YOLOX-S by default) reports labels and counts. An empty result invokes Qwen vision. | Qwen vision describes the frame directly. |
| “Describe this scene” or “What color is this bottle?” | Qwen vision | Qwen vision |
| “Read this text” or “What was the vehicle number in the last photo?” | PP-OCRv5 with confidence checks and a format check for plates | Same OCR path |
| Parking, object registration, recognition and price comparison | Dedicated OCR, detection, MobileNetV3 embeddings and comparison tools as needed | Same tools |
| Recall a confirmed location, list photos or approve a save | Local state and SQLite | Local state and SQLite |

Text routing is independent. Both profiles default to rules. Add `--orchestrator rules-qwen35` to ask the local text model about unmatched commands. Explicit photo and live-view requests take a protected route. The older `--photo-vlm` option still enables open visual questions without choosing a profile. The separate `--backend qwen` and `--backend hybrid` experiments use Qwen3-VL-4B. Omit those backend switches when choosing a profile.

### Tested examples

The following historical GUI measurements used YOLOv8n. The table shows **answer / first audio write** in milliseconds for individual typed GUI turns. Tests used a Linux virtual desktop, the actual baseline models, a four-thread local llama.cpp b13401 CPU server, `--warmup --orchestrator rules-qwen35` and Piper through a virtual PortAudio output. Times start at worker acceptance of the typed command. They exclude speech recognition and hardware playback delay. Each profile started with an empty database for each image.

| Input in order | Lightweight output and ms | Generic output and ms |
|---|---|---|
| Bottle replay · “What do you see?” | “bottle (1)” · 177 / 1,044 | Green glass bottle and unreliable label text · 5,464 / 6,499 |
| “What color is this bottle?” | “green” · 3,523 / 3,812 | “green” · 4,027 / 4,329 |
| “Capture an image” | Asked to save locally · 68 / 338 | Asked to save locally · 113 / 713 |
| “Yes” | Saved photo 1 · 4 / 345 | Saved photo 1 · 41 / 468 |
| “What objects are in the last photo?” | “bottle (1)” · 255 / 778 | “A green glass bottle with a label.” · 4,722 / 4,965 |
| “Where did I park?” | No saved location · 2 / 120 | No saved location · 1 / 113 |
| Plate replay · “Capture an image” then “Yes” | Saved photo 1 | Saved photo 1 |
| “What was the vehicle number in the last photo?” | `KA19P8488` · 72 / 602 | `KA19P8488` · 84 / 370 |

Run `python scripts/check_photo_memory.py --fetch` once online for the [public plate fixtures](docs/Photo_Agent.md). Use `--preview-file outputs/photo_fixtures/0.jpg` with a fresh database for the plate sequence. To prove the separation, exit after saving, reopen with the bottle image and the same database, and ask for the last photo's plate. Both profiles returned `KA19P8488` after this restart test. The inset showed saved photo 1 while the main view showed the bottle.

**Speech and moving video.** A second test injected synthesized speech in 40 ms microphone blocks into Vosk and used a 24 fps looping clip made from the bottle image. Both profiles recognized “What can you see?” with restricted ASR. Lightweight reported one bottle and generic described a green glass bottle. The preview advanced through 67 and 76 distinct frames respectively while the replies played into a paced virtual audio device. These counts cover different reply lengths. The screenshot above is from this test. A very bright version of the clip triggered the image quality check in both modes.

The first speech trial dropped words from “What do you see?” The parser now accepts “what you see” as well. A fragment like “you see” still needs a retry. Use “What can you see?” for the spoken demo. Physical microphones, webcams, audible speaker quality and AR1 timing remain untested.

**Interpretation.** On this bottle the detector answered the object question in 177 ms. Generic vision took 5.46 s and attempted to transcribe the label inaccurately. Use OCR for exact text. Qwen adds useful detail for colour and scene questions, with multi-second waits. The preview stays active during those waits. These are small replay checks on a shared CPU. They establish neither recognition accuracy in a noisy room nor real-time inference on AR1.

### Troubleshooting and verification

- A missing display or Tk installation prevents `--gui` startup. Use `python -m tkinter` to verify the desktop, or use `--headless`. A disconnected camera shows a retry indicator. Check permissions and the selected camera index.
- If Qwen is offline, visual questions that need it return a clarification. Start the server with `--vision`. YOLO, OCR and SQLite remain available in their respective routes. For a poor frame, steady the view and adjust lighting. The agent can reject blurry, low-contrast or overexposed frames.
- `--offline` permits loopback to the local server and blocks external connections from the agent. The local server has no authentication. Use a trusted machine. Live mode does not write a preview video, transcript log or microphone recordings. Confirmed JPEGs and memory data persist in unencrypted SQLite. Protect the database, WAL and backups. [Photo limits, deletion and privacy](docs/Photo_Agent.md)
- Install pytest in the active environment with `python -m pip install pytest`. Run `python -m pytest -q tests/test_live_gui.py` for device-free checks. On a desktop run `B_RECALL_GUI_TEST=1 python -m pytest -q tests/test_live_gui.py` to include the real Tk widgets with simulated microphone and speaker events. For Linux CI use `xvfb-run -a env B_RECALL_GUI_TEST=1 python -m pytest -q tests/test_live_gui.py`.

[Voice operation and earlier measurements](docs/Live_Demo.md) · [Photo memory](docs/Photo_Agent.md) · [Per-case results](results/live/)

## Baseline experiments in a separate environment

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
Baseline weights live under `models/` and can be restored with setup. The optional Qwen3.5 files are downloaded separately.
COIL-100 and Wikimedia photos used for generating samples are cached in data_cache/; the generated
samples themselves (647 images, 325 WAVs, ground truth) are committed under samples/.

## Baseline commands

~~~bash
venv/bin/python -m b_recall demo --all --headless --offline
venv/bin/python -m b_recall demo --scenario parking
venv/bin/python -m b_recall demo --scenario object_memory
venv/bin/python -m b_recall demo --scenario price_comparison
venv/bin/python -m b_recall ask --db outputs/demo/parking/demo.db --text "Where did I park my car?" --offline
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
hybrid (Qwen3-VL for parking/price labels, configured detector and MobileNetV3 for objects). Results and recommendations:
[docs/Qwen_Comparison.md](docs/Qwen_Comparison.md); raw data under results/qwen_comparison/<run_id>/.

## Historical baseline results on a shared x86 CPU
- All three demos pass every turn: parking 7/7, object memory 11/11, price comparison 7/7; 0 incorrect memory updates.
- The original baseline test run passed 62/62 (48 baseline + 5 TinyCLIP / FunctionGemma + 9 alternative-detector tests).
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
- Other detector backends are available through `detector.type`. The [earlier detector comparison](docs/Detector_Comparison.md) used YOLOv8n as its baseline.
- Optional advanced models TinyCLIP and FunctionGemma (spec §10) were evaluated in a follow-up; neither replaced the defaults (see [docs/Model_Comparison.md](docs/Model_Comparison.md)).
- QNN HTP / Adreno GPU / LiteRT GPU backends are declared but not executed (no Qualcomm hardware here); selecting them raises BackendUnavailable and falls back loudly to CPU.
- Test audio is Piper TTS (clean or with synthetic noise) — optimistic versus real speech through glasses microphones.
- Parking signs and price labels are synthetic; object samples are COIL-100 photos composited on backgrounds plus 22 Wikimedia photos.
- Object matching false-rejection is high (31.7% on the test split at the calibrated threshold).
- Latency was measured on a shared VM with other workloads running (load average 7.8–12.4 at benchmark start).
- YOLOv8n weights are AGPL-3.0 (Ultralytics); check licensing before commercial use.

## Models and datasets in this repository
Baseline and selected optional models (`models/`) and the source datasets (`data_cache/`: COIL-100 images, Wikimedia Commons photos, COCO val500 subset) are committed.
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
