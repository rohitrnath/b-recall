# Local photo memory

The agent can save an explicit snapshot, retrieve it after a restart and choose a tool based on a later question. You can ask a question that was unknown at capture time. Existing parking, personal object and shopping commands still use their dedicated tools.

[Live preview and two perception profiles](../README.md#live-desktop-gui) are optional. The following commands describe the default terminal mode. In GUI mode the preview stays active even during recall. The inset identifies the analyzed frame or saved photo. The agent reads the saved JPEG when you ask about a photo. To ask about a fresh frame without saving, say “What can you see?” or “Look now, what is on the shelf?”

## Demo

Start with the environment in [Live Demo](Live_Demo.md). Use one clear, well-lit test plate that you have permission to store. Show a close-up and turn away after saving. For a second example save an object photo and ask about its colour.

~~~bash
python -m b_recall live --offline --camera 0 --push-to-talk --warmup --db data/live-demo.db
~~~

| Say | What happens |
|---|---|
| Capture an image | Opens the camera for up to three frames, selects a usable frame by sharpness and exposure, then asks before saving. |
| Yes | Stores a local JPEG and returns its photo number. Say no to discard it. |
| What was the vehicle number in the image you captured? | Runs local OCR on the saved image with the camera off. |
| Take a photo named desk | Asks to save a new photo under that label. Confirm before asking questions about it. |
| List my photos | Returns IDs, names and capture times. |
| Read the text in the previous photo | Reads visible English text using PP-OCRv5. |
| What objects are in photo 2? | Runs YOLO on that saved frame. Missing detections are possible. |
| What colour is the bottle in the photo named desk? | Uses the optional local Qwen vision server. |
| What surface is it resting on? | Short contextual follow-up for the recently selected photo. |
| Delete photo 2 | Asks before deleting the specified local record. |

Use the latest, previous, numbered or named photo. Duplicate names require a number. Say “what is in the last photo?” for a basic description. Short follow-ups such as “what colour was it?” use the recently referenced photo for up to 90 seconds in the same session. After a restart or topic change, specify the photo explicitly. Use unrestricted ASR for new names and open questions, or omit --push-to-talk to type. The one-shot ask command can read a previously saved photo. It cannot carry a pending confirmation across process exits.

~~~bash
python -m b_recall ask --offline --db data/live-demo.db --no-tts --text "Read the text in photo 1"
~~~

## Optional open-ended visual questions

Prepare the model once with network access. This uses the same Qwen3.5-0.8B Q4_0 GGUF as the text router and adds its verified F16 image projector. Use the existing llama.cpp build or set LLAMA_SERVER to the local b13401 binary. Stop any existing text-only server on port 18085 first.

~~~bash
python -m b_recall setup --backend photo-qa
# Only if the local binary is missing
bash scripts/build_llama_cpp.sh
bash scripts/start_router.sh --vision
~~~

In a second terminal with the desktop environment active, run

~~~bash
python -m b_recall live --offline --push-to-talk --camera 0 --warmup --db data/live-demo.db --orchestrator rules-qwen35 --photo-vlm --asr-mode unrestricted
~~~

The two switches are independent. --orchestrator rules-qwen35 enables a text classification fallback. --photo-vlm enables image questions via the same loopback server. Keep the default baseline perception backend for saved-image OCR and object detection. The older --backend qwen selects the separate 4B perception experiment.

The general question handler supplies one resized image and the question to Qwen. Answers are untrusted descriptions and are never executed. Verify important details yourself. The model can invent an attribute or miss a detail. A text-only server or timeout yields an uncertainty response. The dedicated plate reader never asks Qwen to guess a missing number. It accepts a subset of Indian registration formats, looks for confident OCR evidence and can join adjacent aligned rows. Low confidence, several candidates or unsupported formats produce a request for a better view. It does not localize plates on distant cars, validate vehicle records or establish whose vehicle it is.

## Local storage

Only explicitly requested and confirmed photos are stored. Ordinary vision commands keep their existing transient behaviour. The JPEG is in the local SQLite database, unencrypted. Protect the database and its WAL and backups. Deletion removes the logical record and is not a secure wipe. A pending photo is held in memory until resolved, replaced or the session exits. The default limit is ten photos and 4 MiB per JPEG. When full the agent asks you to remove an existing photo. The photos section in b_recall/config/default.yaml controls limits and conversational context. Saved-image queries never request a new frame. A continuous GUI preview runs independently. When selected by a profile or --photo-vlm, a resized image is sent to the local process on 127.0.0.1 only. The server has no authentication. Use a trusted desktop.

## Measured checks

[Replay output](../results/photo_agent/saved_photos.json) uses an empty local database, a confirmed capture from a real photo, then a fresh agent with no camera frames. Each follow-up checks the saved photo ID and verifies that the camera remained off. All 13 queries completed without a capture. These are small development checks on a shared x86-64 CPU, four threads, llama.cpp b13401, one 4096-token slot. The combined Qwen vision and text server peaked at about 1.36 GiB RSS, excluding the Python agent.

| Check | Observed result |
|---|---|
| Four close-up Indian plates | Three exact strings, one abstention on a reflective two-row plate. No incorrect number returned. |
| Three everyday objects | No plate returned on the bottle, wallet or backpack. |
| Generic object list using YOLO | Identified the bottle. No detections on the wallet and backpack. |
| Qwen photo questions | Described the bottle as green, a wooden surface under the wallet, and a backpack. Responses took 3.7, 7.2 and 6.5 seconds. These were qualitative checks. |
| Nine synthesized commands through Vosk | 9/9 expected action and question type. No physical mic or room noise. |
| Repeated 34-command development set | Updated rules 30/34. Rules with Qwen fallback 34/34. The five earlier failures informed rule changes. This measures regression coverage. |

The original [routing comparison](Live_Demo.md) remains a historical result from d5ce693. The current [results](../results/photo_agent/) are separate. The runs do not establish accuracy for spontaneous speech, arbitrary images, road scenes, or AR1 power or latency.

### Sources and reproduction

The four test photos are fetched from Wikimedia Commons into outputs/photo_fixtures only. See the original pages for author and licence details.

- [Single-line Karnataka plate](https://commons.wikimedia.org/wiki/File:Karnataka_India_registration_plate_KA-19-P-8488.jpg)
- [Two-row Karnataka plate](https://commons.wikimedia.org/wiki/File:Karnataka_India_registration_plate_KA_19_EQ_1316.jpg)
- [Bilingual plate](https://commons.wikimedia.org/wiki/File:India_Karnataka_bilingual_license_plate.jpg)
- [Motorbike plate](https://commons.wikimedia.org/wiki/File:Indian_registration_1991.jpg)
- [Object photos and attribution](../samples/objects/real/ATTRIBUTION.json)

With the vision server running, use --fetch on the first run only. The benchmark disables external connections after caching and validating the fixtures. Omit --vision for OCR and detector checks alone.

~~~bash
python scripts/check_photo_memory.py --fetch --vision
python scripts/check_photo_speech.py
python scripts/compare_live.py --mode rules --part routes --output outputs/rules.json
python scripts/compare_live.py --mode rules-qwen35 --part routes --output outputs/hybrid.json
python -m pytest -q tests/test_photo_agent.py
~~~
