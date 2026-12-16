# Reference repository comparison — qdrant-glasses

Reference: qdrant-glasses, commit a5c03270ebad743027a97d78bc564090e0b7a5f6 (2026-09-09 13:27 IST), cloned into ref/
(not tracked in git). It is a Kotlin Android app for Snapdragon AR1 Gen 1 glasses: a lost-and-found memory that
detects objects (YOLOv8n on HTP), tracks and deduplicates them, embeds crops with a CLIP-family encoder and stores
vectors in Qdrant Edge for later search.

## Concepts studied and reused
| qdrant-glasses concept | How B Recall uses it |
|---|---|
| IoU-based object tracker (detect/ObjectTracker.kt) | b_recall/vision/tracker.py provides IoU association and embedding deduplication (dedup_embeddings, used when collecting object reference views) |
| Embed-once deduplication of repeated sightings | dedup_embeddings drops near-duplicate reference views; re-registering a known object asks the user instead of silently adding a duplicate |
| Loud detector fallback chain HTP → GPU → CPU, logged at ERROR | runtime/backend_interface.py + cpu_backend.py: unavailable QNN/GPU backends raise BackendUnavailable and fall back loudly with a WARNING and a recorded fallback chain |
| AppState finite-state machine | Agent state machine with Idle / Processing / AwaitingConfirmation and explicit pending actions |
| Separate vector namespaces per encoder (different dims / vector spaces) | Embeddings stored with encoder id, version and dimension; search only within the same encoder |
| Camera capture on demand | Camera opened only when a tool needs frames; recall turns do not activate the camera |

## Differences
| Aspect | qdrant-glasses | B Recall |
|---|---|---|
| Language / platform | Kotlin, Android on AR1 | Python 3.12, desktop CPU reference |
| Vector store | Qdrant Edge | SQLite + exact NumPy cosine search |
| Embedder | CLIP-family (e.g. TinyCLIP) | MobileNetV3-small (1024-d) |
| Detector | int8 YOLOv8n on HTP, GPU/CPU fallbacks | YOLOv8n FP32 on ONNX Runtime CPU |
| Interaction | visual lost-and-found search | voice agent with spoken answers and confirmation |
| Stories | object search | parking (OCR), object memory, price comparison (OCR) |
| Agent | app state | deterministic intent parser + confirmation-bound pending actions |

## Improvements / additions in B Recall
- Explicit confirmation before every memory write, 10 s timeout, cancellation by a new command, audit log.
- Parking memory and price comparison with OCR, multi-frame consensus, Decimal arithmetic and package-size normalisation.
- Restricted-grammar ASR tuned to the command set.
- Persistence proven across separate processes (pytest restart test).
- Reproducible CPU benchmark and evaluation harness with raw JSON/CSV outputs.

## Published reference numbers (from the qdrant-glasses README; not measured in this project)
- int8 CNN detector on Hexagon HTP: ~8 ms.
- CLIP/ViT embedder on the AR1 CPU: ~200 ms per crop (~870 ms with the HUD dashboard on).
- HTP takes 44 of a ViT's 490 graph nodes; Adreno GPU delegate 198/490; NNAPI 72/890.
