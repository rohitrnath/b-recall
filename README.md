# B Recall

A local visual memory assistant for a webcam, microphone and speakers. Save a scene, look away and ask about the saved photo. Register a personal item and try to recognize it from another angle. Read text, remember parking signs and compare product prices.

This branch runs on a Linux desktop CPU. Both profiles use the same Qwen3.5-0.8B vision server and the same local memory. **Lightweight** is the default.

| Request | Lightweight | Generic |
|---|---|---|
| What can you see? | YOLOX-S first. Qwen if there are no detections | Qwen directly |
| Describe this scene, ask about color or position | Qwen | Qwen |
| Read text, a vehicle plate, a price or a parking sign | PP-OCRv5 and parsing rules | Same |
| Remember or recognize a personal item | YOLOX-S and MobileNetV3 | Same |
| Recall a stored location or list photos | SQLite | Same |

## Install

Use Python 3.12, Tk, PortAudio, CMake, a C++17 compiler and curl. On Ubuntu 24.04, install the system dependencies before creating the environment. Run the rest from the repository root.

```bash
sudo apt install python3.12-venv python3-tk libportaudio2 libgl1 build-essential cmake curl

git clone --single-branch --depth 1 --branch submission/minimal https://github.com/rohitrnath/b-recall.git
cd b-recall
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m b_recall setup
bash scripts/build_llama_cpp.sh
python -m b_recall doctor
```

Setup downloads and checks the runtime files in [the manifest](b_recall/config/models.json). The build compiles the pinned llama.cpp CPU server. These installation steps need internet access. To reuse an existing compatible server binary, export its absolute path in `LLAMA_SERVER` in both terminals and skip the build. Keep the model files under `models/`. No test data is required.

## Start the local vision server

In terminal 1, activate the environment and leave this process running.

```bash
source .venv/bin/activate
bash scripts/start_router.sh
```

The server loads the Q4_0 language model and the F16 image projector. Wait for the model to finish loading. It listens on `127.0.0.1:18085`. Stop it with Ctrl+C after closing the assistant.

## Run either pipeline

In terminal 2, check the endpoint, then choose one command. Exit the first window before switching profiles.

```bash
source .venv/bin/activate
python -m b_recall doctor --server

# Lightweight perception with selective Qwen vision
python -m b_recall live --pipeline lightweight --gui --camera 0 --push-to-talk --warmup

# Generic Qwen vision
python -m b_recall live --pipeline generic --gui --camera 0 --push-to-talk --warmup
```

Both commands show continuous preview, transcript, response and the frame that was analyzed. Type and press Enter or press F4, wait for Listening, speak, then press F4 again. Piper speaks the reply. Escape closes the window. Use `--no-tts` for a silent demo or `--camera 1` for a second camera.

### Try a short demonstration

1. Look at a cluttered desk and ask “What can you see?” Check the model name above the preview.
2. Ask “Look now, what color is the bottle?” This sends the current frame to Qwen even in lightweight mode. Type questions with unfamiliar words or use `--asr-mode unrestricted`.
3. Say “Capture an image” and then “Yes”. Turn away. Ask “What objects are in the last photo?” The inset should show the saved photo ID.
4. With permission, capture a clearly visible vehicle. Confirm, turn away and ask “What was the vehicle number in the last photo?” A second plausible plate should trigger clarification.
5. Say “Delete the last photo” and confirm. The database persists between sessions.

### Other controls

| Option | Effect |
|---|---|
| `--db data/demo.db` | Use a separate demo database. Both profiles otherwise share `data/user.db`. |
| `--voice` | Replace push-to-talk with hands-free mode. Start every spoken turn, including confirmation, with “hey recall”. |
| `--orchestrator rules-qwen35` | Use Qwen text classification on unsupported phrasing. Rules alone are the default. |
| `--orchestrator qwen35` | Ask Qwen to classify eligible commands first. Photo actions and confirmations stay constrained. |
| `--preview-file /path/to/clip.mp4` | Replace the GUI webcam with a local photo or looping video. |
| `--headless` | Use terminal input with an on-demand camera. Omit `--gui`. |

For a one-shot question on your own image, use `ask`. Multi-turn actions such as saving and confirming require `live`.

```bash
python -m b_recall ask --pipeline lightweight --frames /path/to/view.jpg --text "What can you see?"
python -m b_recall ask --pipeline generic --frames /path/to/view.jpg --text "Describe this scene" --out outputs/voice
```

## Documentation

- [Architecture and operating limits](docs/Architecture.md) covers routing, memory, model settings and recovery.
- [Field replay and test results](docs/Validation.md) covers actual smart-glasses frames, Indian street photos, parking views, observed errors and reproducible commands.

The checkout excludes model binaries, recordings, generated examples, historical reports and evaluation caches. Use the shallow clone above to skip historical assets. The development history remains on GitHub.
