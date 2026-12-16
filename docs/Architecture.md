# B Recall — Architecture

## 1. Overview
B Recall is an event-driven, turn-based agent. Each turn starts when a complete voice command is available
(or a typed command in tests / live typed mode) and ends when the first playable chunk of the spoken answer
has been synthesised. Models are loaded lazily on first use (ModelHub) and only the models a tool needs run.

~~~mermaid
flowchart LR
    MIC[Microphone / WAV file] --> ASR[Vosk ASR<br/>restricted grammar]
    TXT[Typed command / tests] --> IP
    ASR --> IP[Deterministic intent parser<br/>regex rules + entities]
    IP --> FSM[Agent state machine<br/>pending action, 10 s timeout]
    FSM --> TOOLS[Agent tools]
    TOOLS -->|vision needed| CAM[Camera source<br/>ReplayCamera / OpenCVCamera]
    CAM --> Q[Frame quality check]
    Q --> YOLO[YOLOv8n detector<br/>ONNX Runtime CPU]
    Q --> OCR[PP-OCRv5 det + rec<br/>ONNX Runtime CPU]
    YOLO --> CROP[object_crop<br/>inward-shrunk box]
    CROP --> EMB[MobileNetV3-small embedder<br/>LiteRT CPU / XNNPACK]
    OCR --> PARK[Parking extraction<br/>multi-frame consensus]
    OCR --> PROD[Product / price extraction]
    EMB --> VS[NumPy exact cosine search]
    PARK --> DB[(SQLite WAL)]
    PROD --> DB
    VS --> DB
    DB --> RESP[Response generator]
    TOOLS --> RESP
    RESP --> TTS[Piper TTS]
    TTS --> SPK[Speaker / WAV output]
    RESP --> HUD[OpenCV HUD / annotated output]
~~~

## 2. Components
| Package | Responsibility |
|---|---|
| b_recall/audio | WAV loading, resampling, push-to-talk recording, VoskASR (restricted / unrestricted), PiperTTS, MicGate (mute mic while speaking) |
| b_recall/vision | camera sources (replay files/videos, webcam), preprocessing (letterbox, quality assessment, perspective crop, object_crop), YOLOv8n detector, MobileNetV3 embedder, PP-OCRv5 OCR engine, IoU tracker |
| b_recall/agent | intent parser (+ grammar_phrases for restricted ASR), state machine with PendingAction, ModelHub, tools, orchestrator |
| b_recall/skills | parking extraction/consensus, product/price extraction and Decimal comparison, object target selection and match decision |
| b_recall/memory | SQLite schema and transactions, vector store (exact cosine, per-owner max), repository (parking, objects, products) |
| b_recall/runtime | backend interface; ONNX Runtime CPU and LiteRT CPU implemented; QNN HTP / Adreno GPU / LiteRT GPU placeholders |
| b_recall/ui | annotation of detections / OCR boxes, HUD panel |
| b_recall/demo.py, live.py | headless replay demos with scripted audio; live webcam mode |
| b_recall/benchmarks | model_bench (isolated subprocess per model), complexity, run (models, speech, e2e, dbscale), calibrate, evaluate |

## 3. Turn sequence
~~~mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant A as Vosk ASR
    participant P as Intent parser
    participant F as FSM
    participant T as Tool
    participant M as Memory (SQLite)
    participant S as Piper TTS
    U->>O: voice command (complete utterance)
    O->>A: PCM audio
    A-->>O: transcript
    O->>P: transcript
    P-->>O: intent + entities
    O->>F: begin_command(is_confirmation)
    alt new command while pending
        F-->>O: pending action cancelled (logged)
    end
    O->>T: dispatch intent
    T->>T: capture frames only if needed
    T->>F: set_pending(action, payload, commit) for memory changes
    T-->>O: question / answer text
    alt confirmation "yes" within 10 s
        F->>M: commit() in one transaction
    else "no", timeout, or new command
        F-->>O: no memory change
    end
    O->>S: synthesise response
    S-->>U: spoken answer
~~~

## 4. Agent state machine
~~~mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Processing: command
    Processing --> AwaitingConfirmation: tool proposes memory change
    Processing --> Idle: read-only answer / refusal
    AwaitingConfirmation --> Idle: "yes" → commit (transactional)
    AwaitingConfirmation --> Idle: "no" → discard
    AwaitingConfirmation --> Idle: timeout > 10 s → discard, "timed out"
    AwaitingConfirmation --> Processing: new command → cancel pending, handle new command
~~~
Pending actions are bound to the exact payload shown to the user (e.g. the OCR reading of that sign);
a confirmation can never commit a different reading. Confirmation outcomes are logged in the database.

## 5. Intent routing
Ordered regex rules: confirm, cancel, clear_parking, verify_parking, remember_parking, recall_parking,
compare_product_price, remember_product_price, list_memories, last_seen_object, forget_memory, recall_object,
recognize_object, scan_scene, register_object. "remember …" rules precede "recall …" rules so
"remember where I parked" is never read as a recall; the recall rule also accepts "did I park …".

## 6. Memory schema (logical)
~~~mermaid
erDiagram
    ENCODERS ||--o{ EMBEDDINGS : "encoder_id + version + dim"
    PARKING_SESSIONS ||--o{ EMBEDDINGS : "scene embedding (owner)"
    OBJECTS ||--o{ EMBEDDINGS : "reference views"
    OBJECTS ||--o{ OBJECT_ALIASES : "spoken names"
    OBJECTS ||--o{ OBSERVATIONS : "confirmed / last seen locations"
    PRODUCTS ||--o{ PRICE_HISTORY : "price history"
    PRODUCTS ||--o{ EMBEDDINGS : "package embedding"
    CONFIRMATIONS }o--|| PARKING_SESSIONS : "audit"
~~~
- Embeddings are float32 little-endian blobs with encoder id, version and dimension, so vectors from different
  encoders are never compared (per-encoder namespaces).
- Parking records keep history; only one record is active. Objects and products support soft delete ("forget").
- Writes happen inside SQLite transactions; WAL mode allows readers while writing.

## 7. Privacy and offline behaviour
- The camera is opened only for tools that need frames; recall turns report camera_activated = false and models_invoked = [].
- No cloud APIs, no external database, no network at inference; --offline replaces socket connect with a failing guard.
- Runtime telemetry of the inference libraries is disabled at package import.

## 8. Backend abstraction
~~~mermaid
flowchart TB
    APP[Application logic] --> BI[InferenceBackend interface]
    BI --> ORT[ONNX Runtime CPU<br/>implemented, measured]
    BI --> LRT[LiteRT CPU / XNNPACK<br/>implemented, measured]
    BI -. future .-> QNN[Qualcomm QNN HTP<br/>not executed]
    BI -. future .-> ADR[Adreno GPU via ORT QNN EP<br/>not executed]
    BI -. future .-> LG[LiteRT GPU delegate<br/>not executed]
~~~
