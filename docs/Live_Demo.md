# B Recall desktop demo and Qwen3.5 routing

For the optional [live GUI, setup, architecture and tested examples](../README.md#live-desktop-gui), add `--gui --pipeline lightweight` or `--gui --pipeline generic` to the live command and start the local vision server as shown there. Both profiles also work with `--headless`. In the GUI, press F4 or click Talk to start and stop recording. Enter submits typed text. The camera stays open while preview is active. Use `--preview-file` with an image or video for a camera-free rehearsal.

## Terminal workflow

Start with a quiet room, push-to-talk and a single object. Keep the object centred while you finish speaking. The camera opens on demand when a visual command is recognized. For a location, say the location aloud. B Recall does not infer which room you are in.

## Run

Use Python 3.12 in a clean environment. The desktop requirements include GUI OpenCV and sounddevice. Avoid installing headless OpenCV into the same environment. Linux needs PortAudio (for example libportaudio2 on Debian or Ubuntu). Grant microphone and camera access to the terminal. Use a disposable demo database if showing this to other people.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-live.txt
python -m b_recall setup --models-only --no-samples
python -m b_recall live --offline --camera 0 --push-to-talk --warmup --db data/live-demo.db
~~~

On Windows activate with .venv\Scripts\activate and use a compatible Python environment for LiteRT. To change cameras set --camera 1. To test without a display use --headless. For a typed session omit --push-to-talk. Use --no-tts to disable speech. Type q at a terminal prompt or press Ctrl+C to exit.

1. Press Enter, say “Remember my work bottle on my study desk”, then press Enter. Wait for the prompt to finish.
2. Press Enter, say “yes”, press Enter. Show the bottle from a slightly different angle and ask “Is this my bottle?”
3. Point away. Ask “Where did I leave my work bottle?” This reads the last confirmed location without opening the camera.
4. Try a different bottle. Show the first bottle and say “Scan the kitchen shelf”. Reject the change and check that the previous location is intact.
5. For a parking demo, show a clear sign with a level, zone and bay. Say “Remember where I parked”, verify the numbers before saying “yes”, then ask “Where did I park?” For shopping, show a flat single-price label and say “Remember this price”. Confirm it, then use “Compare this price” on another label for the same item and quantity.

Use --voice instead of --push-to-talk for experimental hands-free turns. Say “hey recall” before **each** command including confirmations. This is a transcript prefix checked after speech detection, not a separate low-power wake detector. The mic listens between replies. The RMS gate uses a default 0.012 threshold, 240 ms pre-roll, 80 ms onset, 560 ms silence and an 8 s utterance limit. Tune --vad-threshold to the room. Restricted Vosk favours the supported templates. Try --asr-mode unrestricted for free-form paraphrases. Test recognition in the actual room before relying on it.

The live session keeps raw audio, transient frames, HUD and transcript logs off disk. Explicitly confirmed photos persist locally. See [Photo Agent](Photo_Agent.md) for storage, deletion and updated routing results. SQLite persists embeddings, memory records and confirmation audit payloads, including names and possible OCR text. The separate demo and ask commands can still create files. The confirmation period is 15 s after output finishes. Missing, stale and poor frames request another capture. Each burst has a 3 s deadline. A blocked native driver can require a restart. When the driver returns, later commands can reopen it. If no mic or speaker is available, the terminal continues with typed input or text responses.

## Optional local text router

The default object detector is YOLOX-S at 0.35 confidence. MobileNetV3 handles object embeddings and PP-OCRv5 reads text. The --backend option controls perception independently. The --orchestrator option selects rules, rules-qwen35 (only when rules return unknown), or qwen35 (model first with guards). All modes leave confirmation, cancellation, deletion, persistence and execution in Python. Qwen returns one constrained letter, never executable text or generated arguments. The router uses HTTP on 127.0.0.1:18085, checks the server alias and falls back on an invalid reply or timeout. The default per-operation timeout is 2 s. Warm up before use. Avoid sharing an unauthenticated local model server on a multiuser machine.

~~~bash
python -m b_recall setup --backend router
# Use a local llama-server build or run the existing Linux build script once
bash scripts/build_llama_cpp.sh
bash scripts/start_router.sh
~~~

For an existing binary, set LLAMA_SERVER to its path and skip the build. In a second terminal with the same environment activated, run

~~~bash
python -m b_recall live --offline --camera 0 --push-to-talk --warmup --orchestrator rules-qwen35 --db data/live-demo.db
python -m b_recall ask --offline --db data/live-demo.db --no-tts --orchestrator rules-qwen35 --text "Help me track down my keys"
~~~

Look at the printed route. A fallback ending in unavailable means that inference failed. An ungrounded fallback means the proposed action lacked supporting words, conflicted with the guarded route or could not be bound safely. The --offline switch permits loopback. Stop the separate model server with Ctrl+C.

## Comparison on a shared x86-64 CPU

The original code was main at 59e5bb578657821506aa0d41d6e2ae8f5170aeeb. All modes used the same cases and four CPU threads for vision. The separate server used llama.cpp b13401, 4 CPU threads, 2048 context, one slot, no GPU, thinking off and Unsloth Qwen3.5-0.8B Q4_0 (507,154,688 bytes, SHA-256 in the model manifest). This is a desktop GGUF experiment. It does not establish Qualcomm AI Hub, QNN, HTP, wearable power or AR1 latency. The shared server reached about 942 MiB peak RSS excluding the agent. Its first prompt took 1.75 s after model load. Warm timings use prefix caching. For benchmarking the socket timeout was raised to 60 s to record full model latency.

| Routing policy | Exact action and arguments | Median routing time | 95th percentile | Model calls |
|---|---:|---:|---:|---:|
| Original rules | 17/34 | 0.015 ms | 0.89 ms | 0 |
| Updated rules | 25/34 | 0.018 ms | 1.21 ms | 0 |
| Qwen first with guards | 28/34 | 229 ms | 531 ms | 28 |
| Rules then Qwen | 29/34 | 0.20 ms | 275 ms | 13 |

The 34 cases are a small development set with hard paraphrases, unsupported requests and six protected requests. One pass per mode. The 95th percentile is the nearest-rank value. Timings exclude ASR, camera, database, tool execution and speech. The hybrid median covers many rules-only commands. Its 13 model calls took a median 212 ms. In Qwen-first mode the raw proposal matched **14 of 28** expected action names. Ten predictions fell back to rules. The model confused saving a parking spot with recalling one. Reported end results include the guards and protected commands. They do not represent standalone model accuracy.

The hybrid recovered four requests, including “Help me track down my keys” and “Log my wallet in the drawer”. It still missed “Is this a better deal?”, “Does this cost less today?”, “Show me my saved items”, “Record the price on this tag” and “Inspect the kitchen shelf”. Use the tested commands above for a demo. Use the rules-only configuration when RAM or consistency matters most.

## Photo and voice checks

The [original photos and attribution](../samples/objects/real/ATTRIBUTION.json) are already in the repository. Tested 18 unique Wikimedia Commons photos across mugs, wallets, bottles, backpacks and handbags. Each category used a fresh database, one A1 image for enrolment and a spoken-style text prompt to save a desk location. Each registration required confirmation. Saved location recall passed 5/5 without opening the camera for every mode. Repeating the enrolment image passed 5/5 and is only a wiring check. The two different-view tests used mug A2 and wallet A2. Wallet B2 was excluded because its source describes a different wallet from B1.

| Trial | Original | All three updated configurations |
|---|---|---|
| Same mug, second view | 0.5117, missed | 0.8631, matched |
| Same wallet, second view | 0.5915, matched | 0.5915, matched |
| 11 same-category distractors | 11 rejected | 10 rejected, one retake for blur |
| False matches | 0 | 0 |

The mug originally switched from a guided centre crop to a detector crop. The new live profile retries a centred crop for a named target when a matching detector class narrowly misses the minimum score. The retry needs at least 0.80 similarity, the same owner and the live margin. The regular calibrated threshold stays at 0.54. The retry was developed on this example. This tiny set does not measure generalization to clutter, multiple owners, motion, low light or natural speech. The improved match came from visual processing. Qwen only received text.

All three existing scripted audio workflows passed on the baseline backend with replayed frames, 7 parking turns, 11 object turns and 7 shopping turns. The separate streaming test sent 40 ms blocks through actual Vosk. The 15 synthetic story recordings passed 15/15 in push-to-talk simulation. Newly synthesized Piper commands with the wake prefix passed 14/15, missing the list request. Synthesis can vary. These tests do not measure ambient wake errors or acoustic latency. The first speaker-write timestamp estimates the interval from the last voiced input block to submitting audio to PortAudio. Check actual speaker onset, echo, interruptions, low light and USB reconnection on the target.

## Reproduce

Run from the repository root with the optional router running. [Raw per-case results](../results/live/) include predictions, decisions and timings. The original revision can use the same harness by copying scripts/compare_live.py into a checkout of that revision, using the same weights and samples and selecting --mode original.

~~~bash
python scripts/compare_live.py --mode rules --output outputs/rules.json
python scripts/compare_live.py --mode qwen35 --output outputs/qwen35.json
python scripts/compare_live.py --mode rules-qwen35 --output outputs/hybrid.json
python scripts/check_streaming.py > outputs/streaming.json
python -m b_recall demo --offline --all --no-tts
python -m pytest -q
~~~

For pytest install the test dependencies in the repository's headless test environment. The desktop-only requirements do not include pytest or optional alternative models.
