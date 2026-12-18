"""AI agent orchestration: WAV -> ASR -> intent -> tool (model selection) -> confirmation
-> DB -> response -> TTS -> WAV. Collects per-stage timings and end-to-end latency."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from b_recall.agent import intent_parser
from b_recall.agent.state_machine import AgentStateMachine, State
from b_recall.agent.tools import TOOL_MODELS, AgentTools, ModelHub, NeedsClarification
from b_recall.config import load_settings
from b_recall.memory.database import Database
from b_recall.memory.retrieval import MemoryRepository
from b_recall.skills.photo_memory import PhotoMemory
from b_recall.utils.logger import EventLog, get_logger
from b_recall.utils.profiler import Profiler
from b_recall.vision.embedder import encoder_spec

log = get_logger("b_recall.agent")


@dataclass
class TurnResult:
    transcript: str
    intent: str
    entities: dict
    tool: str | None
    response: str
    models_invoked: list
    camera_activated: bool
    state: dict
    stages_ms: dict
    compute_ms: float                 # end of voice command -> first playable response audio
    total_ms: float                   # incl. full TTS synthesis
    asr: dict | None = None
    tts: dict | None = None
    output_wav: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        d = self.__dict__.copy()
        d["extra"] = {k: v for k, v in self.extra.items() if k not in ("decision",)}
        return d


class Orchestrator:
    def __init__(self, settings=None, db_path: str | Path | None = None, camera=None, clock=time.time,
                 threads: int = 1, tts: bool = True, asr_mode: str | None = None, out_dir: str | Path | None = None,
                 event_log: str | Path | None = None):
        self.s = settings or load_settings()
        self.clock = clock
        self.threads = threads
        self.prof = Profiler()
        self.db = Database(db_path or self.s.path("paths.user_db"))
        enc_id, enc_dim = encoder_spec(self.s)
        self.repo = MemoryRepository(self.db, enc_id, "1", enc_dim)
        self.fsm = AgentStateMachine(clock, float(self.s.get("agent.confirmation_timeout_s")), self.db)
        self.hub = ModelHub(self.s, threads, self.prof)
        self.camera = camera
        self.tools = AgentTools(self.s, self.repo, self.hub, camera, clock, self.fsm, self.prof)
        self.photos = PhotoMemory(self.tools)
        self.out_dir = Path(out_dir) if out_dir else None
        self.events = EventLog(event_log)
        self._asr = None
        self._tts = None
        self._tts_enabled = tts
        self.asr_mode = asr_mode or self.s.get("asr.mode")
        self.turn_no = 0

    @property
    def parser(self):
        """Intent parser: rules (default), functiongemma, or hybrid (agent.intent_parser)."""
        if getattr(self, "_parser", None) is None:
            mode = self.s.get("agent.intent_parser") or "rules"
            if mode == "rules":
                self._parser = intent_parser
            elif mode in ("qwen35", "rules-qwen35"):
                from b_recall.agent.qwen_router import QwenRouter

                self._parser = QwenRouter(mode == "rules-qwen35", self.s.get("router.port"),
                                          self.s.get("router.timeout_s"))
            elif mode in ("functiongemma", "hybrid"):
                from b_recall.agent.llm_parser import FunctionGemmaParser, HybridParser

                path, th = self.s.models_dir / self.s.get("agent.functiongemma_model"), self.threads
                if mode == "functiongemma":
                    with self.prof.stage("model_loading"):
                        self._parser = FunctionGemmaParser(path, threads=th)
                else:   # hybrid: load FunctionGemma lazily, only when the rules return 'unknown'
                    self._parser = HybridParser(lambda: FunctionGemmaParser(path, threads=th))
            else:
                raise ValueError(f"Unknown intent parser {mode}")
        return self._parser

    # lazily constructed audio models
    @property
    def asr(self):
        if self._asr is None:
            from b_recall.audio.speech_recognition import VoskASR

            self._asr = VoskASR(self.s.models_dir / self.s.get("asr.model"), self.asr_mode, intent_parser.grammar_phrases())
        return self._asr

    @property
    def tts(self):
        if self._tts is None:
            from b_recall.audio.speech_synthesis import PiperTTS

            self._tts = PiperTTS(self.s.models_dir / f"{self.s.get('tts.voice')}.onnx", enabled=self._tts_enabled)
        return self._tts

    def close(self):
        """Application shutdown: closes SQLite and unloads Qwen (stops the llama-server child)."""
        self.hub.close()
        if self.camera is not None and hasattr(self.camera, "close"):
            self.camera.close()
        self.db.close()

    # ------------------------------------------------------------------
    def _dispatch(self, it) -> tuple[str | None, dict]:
        e = it.entities
        t = self.tools
        n = it.name
        if n == "confirm":
            outcome, msg = self.fsm.resolve(True)
            return "confirm_action", {"response": msg, "outcome": outcome}
        if n == "cancel":
            outcome, msg = self.fsm.resolve(False)
            if outcome == "no_pending":
                msg = "Okay."
            return "cancel_action", {"response": msg, "outcome": outcome}
        table = {
            "save_photo": lambda: self.photos.save(**e),
            "ask_view": lambda: self.photos.live_view(**e),
            "ask_photo": lambda: self.photos.handle(**e),
            "delete_photo": lambda: self.photos.handle(delete=True, **e),
            "list_photos": self.photos.list_photos,
            "photo_reference_error": lambda: {"response": "Specify a photo number, the last photo or the previous photo.",
                                               "clarification": True},
            "remember_parking": lambda: t.remember_parking(),
            "recall_parking": lambda: t.recall_parking(),
            "verify_parking": lambda: t.verify_parking(),
            "clear_parking": lambda: t.clear_parking(),
            "register_object": lambda: t.register_object(e.get("object", ""), e.get("location")),
            "recognize_object": lambda: t.recognize_object(e.get("object")),
            "recall_object": lambda: t.recall_object(e.get("object", "")),
            "last_seen_object": lambda: t.last_seen_object(e.get("object", "")),
            "scan_scene": lambda: t.scan_scene(e.get("location")),
            "remember_product_price": lambda: t.remember_product_price(),
            "compare_product_price": lambda: t.compare_product_price(),
            "list_memories": lambda: t.list_memories(),
            "forget_memory": lambda: t.forget_memory(e.get("object")),
        }
        if n in table:
            try:
                if n in {"forget_memory", "recall_object", "last_seen_object", "recognize_object"}:
                    name = e.get("object")
                    if name and not self.repo.find_object(name):
                        choices = self.repo.object_candidates(name)
                        if len(choices) > 1:
                            names = ", ".join(row["name"] for row in choices[:4])
                            raise NeedsClarification(f"Which one do you mean? Please ask again using {names}.",
                                                     "ambiguous_name")
                return n, table[n]()
            except NeedsClarification as e:      # invalid / timed-out / conflicting perception: no write
                return n, {"response": e.message, "clarification": True, "clarification_reason": e.detail}
        return None, {"response": "Sorry, I didn't understand. You can ask me to remember where you parked, "
                                  "remember an object, or remember a price."}

    def handle_text(self, text: str, t_start_ns: int | None = None, asr_info: dict | None = None,
                    speak: bool = True, tag: str | None = None) -> TurnResult:
        t0 = t_start_ns or time.perf_counter_ns()
        self.turn_no += 1
        cam0 = getattr(self.camera, "activations", 0)
        self.hub.invoked = set()
        self.tools.turn_qwen_calls = []
        self.tools.last_visual = {}
        with self.prof.stage("agent_decision"):
            # Bind a short follow-up to the most recently selected photo. Never send
            # a model's answer back through the action parser.
            normalized = " ".join(text.lower().strip(" ?.!,").split())
            if (self.photos.recent() and re.match(r"^(?:what|which|how|was|were|is|are|describe|tell me|where|read)\b",
                                                   normalized)
                    and intent_parser.parse(text).rule == "no_rule"
                    and re.search(r"\b(?:it|its|there|background|colou?r|holding|wearing|made of|surface)\b", normalized)):
                kind = "text" if normalized.startswith("read ") else "visual"
                it = intent_parser.Intent("ask_photo", {"kind": kind, "question": text, "referenced": True},
                                          rule="photo_context")
            else:
                it = self.parser.parse(text)
            if it.name not in {"save_photo", "ask_photo", "delete_photo", "confirm", "cancel"}:
                self.photos.context = None
            if getattr(it, "rule", "").find("functiongemma") >= 0:
                self.hub.invoked.add("functiongemma")
            if it.rule.startswith("qwen35") and not it.rule.endswith("unavailable"):
                self.hub.invoked.add("qwen35-router")
            is_conf = it.name in ("confirm", "cancel")
            note = self.fsm.begin_command(is_conf)
        tool, res = self._dispatch(it)
        self.fsm.finish()
        response = res.get("response", "")
        t_resp = time.perf_counter_ns()
        tts_info = None
        out_wav = None
        first_audio_ns = t_resp
        if speak and self._tts_enabled:
            out_wav = str(self.out_dir / f"turn_{self.turn_no:03d}{'_' + tag if tag else ''}.wav") if self.out_dir else None
            with self.prof.stage("speech_synthesis"):
                r = self.tts.synthesize(response, out_wav)
            tts_info = r.__dict__
            if r.first_audio_ms is not None:
                first_audio_ns = t_resp + int(r.first_audio_ms * 1e6)
        t_end = time.perf_counter_ns()
        stages = self.prof.totals()
        self.prof.reset()
        tr = TurnResult(text, it.name, it.entities, tool, response, sorted(self.hub.invoked),
                        getattr(self.camera, "activations", 0) > cam0, self.fsm.snapshot(), stages,
                        (first_audio_ns - t0) / 1e6, (t_end - t0) / 1e6, asr_info, tts_info, out_wav,
                        {k: v for k, v in res.items() if k != "response"} | ({"note": note} if note else {})
                        | {"perception_mode": self.hub.mode, "intent_route": it.rule}
                        | ({"qwen_calls": self.tools.turn_qwen_calls} if self.tools.turn_qwen_calls else {}))
        self.events.write("turn", **{k: v for k, v in tr.to_dict().items() if k != "extra"},
                          extra=json.loads(json.dumps(tr.extra, default=str)))
        return tr

    def handle_audio(self, wav_path: str | Path, tag: str | None = None, mode: str | None = None) -> TurnResult:
        from b_recall.audio.audio_capture import load_wav

        audio, sr = load_wav(wav_path)
        t0 = time.perf_counter_ns()          # end of the voice command: full utterance available
        with self.prof.stage("speech_recognition"):
            r = self.asr.transcribe(audio, sr, mode)
        return self.handle_text(r.text, t0, r.__dict__, tag=tag)
