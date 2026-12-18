"""Agent tools. Each tool declares the models it needs; models are loaded lazily (ModelHub),
so e.g. 'Where did I park?' runs no neural network and never activates the camera."""
from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

import numpy as np

from b_recall.agent.intent_parser import location_noun
from b_recall.memory.retrieval import MemoryRepository
from b_recall.skills import object_memory as om
from b_recall.skills import parking_memory as pm
from b_recall.skills import product_memory as prm
from b_recall.skills.text_utils import group_rows
from b_recall.utils.logger import get_logger
from b_recall.vision.preprocessing import assess_quality, center_crop, crop_box, object_crop
from b_recall.vision.tracker import dedup_embeddings

log = get_logger("b_recall.tools")

TOOL_MODELS = {
    "ask_view": [],
    "save_photo": [],
    "ask_photo": [],
    "list_photos": [],
    "delete_photo": [],
    "remember_parking": ["ocr_det", "ocr_rec", "embedder"],   # embedder = optional scene embedding
    "recall_parking": [],
    "verify_parking": ["ocr_det", "ocr_rec"],
    "clear_parking": [],
    "register_object": ["detector", "embedder"],
    "recognize_object": ["detector", "embedder"],
    "update_object_location": [],
    "recall_object": [],
    "last_seen_object": [],
    "scan_scene": ["detector", "embedder"],
    "remember_product_price": ["ocr_det", "ocr_rec", "embedder"],
    "compare_product_price": ["ocr_det", "ocr_rec", "embedder"],
    "list_memories": [],
    "forget_memory": [],
    "confirm_action": [],
    "cancel_action": [],
}
NEEDS_CAMERA = {k for k, v in TOOL_MODELS.items() if v} | {"save_photo", "ask_view"}
PERCEPTION_MODES = ("baseline", "qwen", "hybrid", "lfm", "lfm-hybrid", "lfm-router")
# VLM settings section per mode; full-VLM modes also select objects with the VLM (no YOLO / MobileNet / OCR)
VLM_SECTION = {"qwen": "qwen", "hybrid": "qwen", "lfm": "lfm", "lfm-hybrid": "lfm", "lfm-router": "lfm"}
# lfm-router (design variant): parking = baseline OCR, shopping labels = LFM3-VL transcription + rules parser,
# objects = baseline embeddings
OCR_PARKING_MODES = {"lfm-router"}
PARKING_TOOLS = {"remember_parking", "verify_parking"}
FULL_VLM_MODES = {"qwen", "lfm"}
VLM_TAG = {"qwen": "qwen3vl", "lfm": "lfm3vl"}
LABEL_TOOLS = {"remember_parking", "verify_parking", "remember_product_price", "compare_product_price"}
OBJECT_TOOLS = {"register_object", "recognize_object", "scan_scene"}
BLOCKED_IN_QWEN = {"detector", "embedder", "ocr", "ocr_det", "ocr_rec"}


def tool_models(tool: str, mode: str = "baseline") -> list[str]:
    """Models a tool may run in a perception mode (documentation + routing tests)."""
    base = TOOL_MODELS.get(tool, [])
    if mode == "baseline" or not base:
        return base
    if mode in OCR_PARKING_MODES and tool in PARKING_TOOLS:
        return base
    tag = VLM_TAG[VLM_SECTION[mode]]
    full = mode in FULL_VLM_MODES
    if tool in LABEL_TOOLS:
        return [tag]
    if tool in OBJECT_TOOLS:
        return [] if (full and tool == "register_object") else ([tag] if full else base)
    return base


class RoutingViolation(RuntimeError):
    """A model that the active perception mode forbids was requested (e.g. OCR in qwen mode)."""


class NeedsClarification(Exception):
    """Perception could not produce a trustworthy reading (invalid output, timeout, truncation, conflict).
    The orchestrator speaks the message and performs no write."""

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.message, self.detail = message, detail


class ModelHub:
    """Lazy model loader; records which models were invoked in the current turn."""

    def __init__(self, settings, threads: int, profiler):
        self.s, self.threads, self.profiler = settings, threads, profiler
        self._m: dict = {}
        self.invoked: set[str] = set()
        self.load_ms: dict[str, float] = {}
        self.mode = settings.get("perception.mode") or "baseline"
        if self.mode not in PERCEPTION_MODES:
            raise ValueError(f"perception.mode must be one of {PERCEPTION_MODES}, got {self.mode!r}")
        self.blocked: list[str] = []          # attempted forbidden model calls (must stay empty)
        self.vlm_section = VLM_SECTION.get(self.mode)
        self.vlm_tag = VLM_TAG.get(self.vlm_section)

    def _path(self, key):
        return self.s.models_dir / key

    def get(self, name: str):
        import time

        if self.mode in FULL_VLM_MODES and name in BLOCKED_IN_QWEN:
            self.blocked.append(name)
            raise RoutingViolation(f"{name} is not allowed in perception mode '{self.mode}'")
        if name == "qwen" and not self.vlm_section:
            raise RoutingViolation(f"no VLM in perception mode '{self.mode}'")
        self.invoked.add(self.vlm_tag if name == "qwen" else name)
        if name in self._m:
            return self._m[name]
        t0 = time.perf_counter_ns()
        if name == "detector":
            from b_recall.vision.detector import make_detector

            m = make_detector(self.s, threads=self.threads, profiler=self.profiler)
        elif name == "embedder":
            from b_recall.vision.embedder import make_embedder

            m = make_embedder(self.s, threads=self.threads, profiler=self.profiler)
        elif name == "ocr":
            from b_recall.vision.ocr import OcrEngine

            m = OcrEngine(self._path(self.s.get("ocr.det_model")), self._path(self.s.get("ocr.rec_model")),
                          threads=self.threads, profiler=self.profiler, min_conf=self.s.get("ocr.min_rec_confidence"),
                          limit_side=self.s.get("ocr.det_limit_side"), thresh=self.s.get("ocr.det_thresh"),
                          box_thresh=self.s.get("ocr.box_thresh"), unclip_ratio=self.s.get("ocr.unclip_ratio"))
        elif name == "qwen":
            # hub key "qwen" = the active mode's VLM (Qwen3-VL or LFM3-VL), kept for compatibility
            from b_recall.vlm.qwen_perception import perception_class

            ld = self.s.get(f"{self.vlm_section}.log_dir")
            m = perception_class(self.vlm_section)(self.s, self.threads, self.profiler,
                                                   log_dir=Path(ld) if ld else None)
        else:
            raise KeyError(name)
        self.load_ms[name] = (time.perf_counter_ns() - t0) / 1e6
        self._m[name] = m
        return m

    def loaded(self) -> list[str]:
        return sorted(k for k, v in self._m.items() if k != "qwen" or v.loaded)

    def qwen_loaded(self) -> bool:
        q = self._m.get("qwen")
        return bool(q and q.loaded)

    def close(self):
        q = self._m.pop("qwen", None)
        if q is not None:
            q.close()


class AgentTools:
    def __init__(self, settings, repo: MemoryRepository, hub: ModelHub, camera, clock, fsm, profiler):
        self.s, self.repo, self.hub, self.camera, self.clock, self.fsm, self.prof = \
            settings, repo, hub, camera, clock, fsm, profiler
        self.min_sim, self.margin, self.thr_source = settings.match_thresholds()
        self.live = bool(settings.get("agent.live"))
        if self.live:
            self.margin = max(self.margin, float(settings.get("agent.live_min_margin")))
        self.ignore = set(settings.get("detector.ignore_classes") or [])
        self.max_refs = int(settings.get("embedder.max_references"))
        self.ref_max_cos = float(settings.get("embedder.distinct_reference_max_cos"))
        self.q_kw = dict(min_sharpness=settings.get("quality.min_sharpness"),
                         min_brightness=settings.get("quality.min_brightness"),
                         max_brightness=settings.get("quality.max_brightness"))
        self.last_visual: dict = {}     # for visualisation / debugging
        self.mode = hub.mode
        self.labels_qwen = self.mode in VLM_SECTION
        self.parking_qwen = self.labels_qwen and self.mode not in OCR_PARKING_MODES
        self.objects_qwen = self.mode in FULL_VLM_MODES
        sec = VLM_SECTION.get(self.mode, "qwen")
        self.qwen_max_frames = int(settings.get(f"{sec}.parking_max_frames") or 3)
        # qwen mode: enrolment views are kept in process memory only (lost on restart -> re-enrolment)
        self.qwen_gallery: dict[int, list] = {}
        self.turn_qwen_calls: list[dict] = []

    # ------------------------------------------------------------ helpers
    def _capture(self, n):
        with self.prof.stage("camera_capture"):
            try:
                frames = self.camera.capture(n) if self.camera is not None else []
            except (OSError, RuntimeError, ValueError) as exc:
                raise NeedsClarification("Camera unavailable. Please reconnect it and try again.",
                                         "camera_error") from exc
        frames = [f for f in frames if isinstance(f.image, np.ndarray) and f.image.ndim == 3
                  and f.image.shape[2] == 3 and min(f.image.shape[:2]) >= 16 and f.image.dtype == np.uint8]
        if not frames:
            raise NeedsClarification("No camera image. Check the camera and try again.", "no_frames")
        for f in frames:
            self.prof.add("image_acquisition", f.acquire_ms)
            self.prof.add("image_decoding", f.decode_ms)
        # shared freshness check (all modes): never act on a stale photo
        max_age = float(self.s.get("quality.max_frame_age_s") or 0)
        if self.live:
            max_age = float(self.s.get("agent.live_max_age_s"))
        if max_age and frames:
            fresh = [f for f in frames if -0.1 <= self.clock() - f.captured_at <= max_age]
            if not fresh:
                raise NeedsClarification("That camera image is out of date. Please look at it again and ask me again.",
                                         "stale_frames")
            frames = fresh
        if self.live:
            with self.prof.stage("frame_quality"):
                frames = [f for f in frames if assess_quality(f.image, **self.q_kw).acceptable]
            if not frames:
                raise NeedsClarification("Please hold still and try again with better lighting.", "poor_quality")
        return frames

    def _ocr_frames(self, frames):
        ocr = self.hub.get("ocr")
        self.hub.invoked.discard("ocr")
        self.hub.invoked.update({"ocr_det", "ocr_rec"})
        out = []
        for f in frames:
            with self.prof.stage("image_preprocessing"):
                q = assess_quality(f.image, **self.q_kw)
            lines = ocr.run(f.image)
            with self.prof.stage("ocr_postprocessing"):
                rows = group_rows(lines)
            out.append((f, q, lines, rows))
        self.last_visual = {"kind": "ocr", "frames": [(f.image, lines) for f, q, lines, rows in out]}
        return out

    def _qwen_call(self, fn, *a):
        q = self.hub.get("qwen")
        with self.prof.stage("qwen_inference"):
            out, rec = fn(q, *a)
        self.turn_qwen_calls.append(rec)
        if rec.get("server_load_ms"):
            self.prof.add("model_loading", rec["server_load_ms"])
        return out, rec

    def _read_parking_qwen(self, frames):
        """Qwen3-VL reads frames in OpenCV-quality order (shared quality check), up to
        qwen.parking_max_frames, stopping early when two frames agree; then the SAME multi-frame
        consensus as the baseline decides. Any invalid/timeout/truncated answer -> clarification."""
        with self.prof.stage("image_preprocessing"):
            qs = [assess_quality(f.image, **self.q_kw) for f in frames]
        order = sorted(range(len(frames)), key=lambda i: -qs[i].score)
        readings, quals, res, vis = [], [], [], []
        for i in order[: self.qwen_max_frames]:
            fr, rec = self._qwen_call(lambda q, img: q.read_parking_frame(img), frames[i].image)
            if fr is None:
                raise NeedsClarification("I couldn't read the sign reliably. Please look directly at the pillar "
                                         "sign and ask again.", rec.get("error") or "")
            readings.append(fr); quals.append(qs[i].score); res.append((frames[i], qs[i], [], []))
            vis.append((frames[i].image, []))
            ne = [r for r in readings if not r.empty()]
            if len(ne) >= 2 and all((r.floor, r.zone, r.bay_raw, r.landmark) ==
                                    (ne[0].floor, ne[0].zone, ne[0].bay_raw, ne[0].landmark) and not r.alternatives
                                    for r in ne):
                break
            if len(readings) >= 2 and not ne:
                break                                   # two frames with no parking text: stop
        self.last_visual = {"kind": "ocr", "frames": vis}
        ne = [r for r in readings if not r.empty()]
        keys = [(r.floor, r.zone, r.bay_raw, r.landmark) for r in ne]
        if len(ne) >= 2 and max(keys.count(k) for k in keys) < 2:
            # Qwen policy: frames that disagree with no two in agreement are a conflict -> ask, write nothing.
            raise NeedsClarification("The frames I read disagree, so I won't guess. Please look directly at the "
                                     "pillar sign and ask again.", "conflict:" + ";".join(map(str, keys)))
        with self.prof.stage("ocr_postprocessing"):
            reading = pm.consensus(readings, quals, self.s.get("agent.consensus_min_agreement"))
        return reading, res

    def _read_parking(self, n):
        frames = self._capture(n)
        if not frames:
            return None, []
        if self.parking_qwen:
            return self._read_parking_qwen(frames)
        res = self._ocr_frames(frames)
        with self.prof.stage("ocr_postprocessing"):
            readings = [pm.extract_frame(rows) for _, _, _, rows in res]
            reading = pm.consensus(readings, [q.score for _, q, _, _ in res],
                                   self.s.get("agent.consensus_min_agreement"))
        return reading, res

    def _embed_crop(self, img):
        emb = self.hub.get("embedder")
        if img.size == 0:
            raise NeedsClarification("Please centre the object and try again.", "empty_crop")
        vec = emb.embed(img)
        if not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-6:
            raise NeedsClarification("I couldn't get a reliable view. Please try again.", "invalid_embedding")
        return vec

    def _object_crops(self, frame, name: str | None, all_objects=False):
        det = self.hub.get("detector")
        with self.prof.stage("image_preprocessing"):
            pass
        dets = det.detect(frame.image)
        crops = []
        with self.prof.stage("object_cropping"):
            if all_objects:
                for d in dets:
                    if d.label in self.ignore:
                        continue
                    crops.append((object_crop(frame.image, d.box), d.box, d.label, "detector"))
                if not crops:      # nothing usable detected (e.g. non-COCO object): guided centre crop
                    c, box = center_crop(frame.image, 0.5)
                    crops.append((c, box, None, "guided_center_crop"))
            else:
                target, how = om.select_target(dets, name or "", frame.image.shape, self.ignore)
                if target is not None:
                    crops.append((object_crop(frame.image, target.box), target.box, target.label, how))
                else:
                    c, box = center_crop(frame.image, 0.5)
                    crops.append((c, box, None, "guided_center_crop"))
        return dets, crops

    def _owner_label(self, oid):
        o = self.repo.object_by_id(oid)
        return o["name"] if o else f"object {oid}"

    # ------------------------------------------------------------ parking tools
    def remember_parking(self):
        reading, res = self._read_parking(int(self.s.get("agent.parking_frames")))
        if reading is None or (reading.bay is None and reading.landmark is None and reading.zone is None):
            return {"response": "I couldn't read a parking sign. Please look directly at the pillar sign and try again.",
                    "reading": reading.to_dict() if reading else None}
        scene_vec = None
        good = [f for f, q, _, _ in res if q.acceptable] or [res[0][0]]
        if self.mode == "baseline":           # optional scene embedding: baseline only (no MobileNet otherwise)
            with self.prof.stage("scene_embedding"):
                scene_vec = self._embed_crop(good[0].image)
        text = pm.describe(reading.floor, reading.zone, reading.bay_raw, reading.landmark) + "."
        if reading.alternatives:
            alts = ", ".join(a["code"] for a in reading.alternatives)
            text += f" I can also see {alts}, so please check the number."
        elif reading.ambiguous:
            text += " Some frames disagreed, so please double-check."
        existing = self.repo.active_parking()
        if existing:
            text += " This will replace your previous parking location."
        text += " Should I remember this?"
        rd = reading.to_dict()
        captured = res[0][0].captured_at

        def commit():
            with self.prof.stage("sqlite_write"):
                self.repo.save_parking(rd, captured, self.clock(), scene_vec)
            return "Okay, I saved your parking location."

        self.fsm.set_pending("remember_parking", rd, commit, "Okay, I won't save this parking location.")
        return {"response": text, "reading": rd}

    def recall_parking(self):
        with self.prof.stage("sqlite_read"):
            p = self.repo.active_parking()
        if not p:
            return {"response": "I don't have a saved parking location."}
        txt = pm.describe(p["floor"], p["zone"], p["bay_raw"], p["landmark"]) + f", at {pm.fmt_time(p['captured_at'])}."
        return {"response": txt, "record": p}

    def verify_parking(self):
        with self.prof.stage("sqlite_read"):
            saved = self.repo.active_parking()
        if not saved:
            return {"response": "You don't have a saved parking location yet."}
        reading, _ = self._read_parking(int(self.s.get("agent.parking_frames")))
        if reading is None:
            return {"response": "I couldn't capture the sign. Please try again."}
        same, text = pm.compare(reading, saved)
        return {"response": text, "same": same, "reading": reading.to_dict()}

    def clear_parking(self):
        if not self.repo.active_parking():
            return {"response": "There's no saved parking location to clear."}

        def commit():
            with self.prof.stage("sqlite_write"):
                self.repo.clear_parking(self.clock())
            return "Okay, I cleared your parking location."

        self.fsm.set_pending("clear_parking", {}, commit)
        return {"response": "Should I clear your saved parking location?"}

    # ------------------------------------------------------------ object tools
    def register_object(self, name: str, location: str | None):
        if not name:
            return {"response": "What should I call this object?"}
        if self.objects_qwen:
            return self._register_object_qwen(name, location)
        frames = self._capture(int(self.s.get("agent.object_frames")))
        vecs, quals, labels, hows = [], [], [], []
        vis = []
        for f in frames:
            dets, crops = self._object_crops(f, name)
            crop, box, label, how = crops[0]
            if not crop.size:
                continue
            q = assess_quality(crop, **self.q_kw)
            if self.live and not q.acceptable:
                continue
            v = self._embed_crop(crop)
            vecs.append(v); quals.append(q.score); labels.append(label); hows.append(how)
            vis.append((f.image, dets, box))
        if not vecs:
            raise NeedsClarification("Please centre the object and hold it still.", "poor_crop")
        self.last_visual = {"kind": "objects", "frames": vis}
        order = sorted(range(len(vecs)), key=lambda i: -quals[i])
        keep = [order[i] for i in dedup_embeddings([vecs[i] for i in order], self.ref_max_cos)][: self.max_refs]
        kv, kq = [vecs[i] for i in keep], [quals[i] for i in keep]
        with self.prof.stage("vector_search"):
            dup = om.decide(self.repo.objects_index.owner_scores(kv[0]), self.min_sim, self.margin)
        existing = self.repo.find_object(name)
        cat = om.category_of(name)
        label = next((l for l in labels if l), None)
        expected = om.coco_classes_for(name)
        if label and expected and label not in expected:
            seen = f"I found the object in front of you (the detector labels it '{label}')."
        else:
            seen = f"I see {'a ' + label if label else 'an object in the centre of your view'}."
        loc_txt = f" {location}" if location else ""
        payload = {"name": name, "location": location, "refs": len(kv), "crop_method": hows,
                   "duplicate_of": dup.object_id, "dup_score": round(dup.best, 4)}
        captured = frames[0].captured_at if frames else self.clock()
        if existing and existing["name"] == name.lower():
            text = f"{seen} You already have a {name}. Should I add these views to it" + \
                   (f" and set its location to {location_noun(location)}?" if location else "?")

            def commit():
                with self.prof.stage("sqlite_write"):
                    oid = existing["id"]
                    room = max(0, self.max_refs - self.repo.ref_count(oid))
                    self.repo.register_object(name, cat, kv[:room], kq[:room], location or
                                              (self.repo.latest_confirmed(oid) or {}).get("location"),
                                              captured, self.clock(), dup.best)
                return f"Okay, I updated your {name}."
        else:
            extra = ""
            if dup.status == "match":
                extra = f" It looks similar to your {self._owner_label(dup.object_id)}."
            text = f"{seen}{extra} Should I remember this as your {name}{loc_txt.replace(' my ', ' your ')}?"

            def commit():
                with self.prof.stage("sqlite_write"):
                    self.repo.register_object(name, cat, kv, kq, location, captured, self.clock(), 1.0)
                return f"Okay, I'll remember your {name}" + (f" {location}." if location else ".")

        self.fsm.set_pending("register_object", payload, commit, f"Okay, I won't save your {name}.")
        return {"response": text, **payload}

    # ------------------------------------------------------------ qwen object path (no YOLO / MobileNet)
    def _register_object_qwen(self, name, location):
        from b_recall.vlm.qwen_perception import reference_crop

        frames = self._capture(int(self.s.get("agent.object_frames")))
        with self.prof.stage("image_preprocessing"):
            qs = [assess_quality(f.image, **self.q_kw).score for f in frames]
        order = sorted(range(len(frames)), key=lambda i: -qs[i])[: self.max_refs]
        with self.prof.stage("object_cropping"):
            refs = [reference_crop(frames[i].image) for i in order]       # guided centre crop (OpenCV only)
        self.last_visual = {"kind": "objects", "frames": [(f.image, [], None) for f in frames]}
        existing = self.repo.find_object(name)
        cat = om.category_of(name)
        captured = frames[0].captured_at if frames else self.clock()
        payload = {"name": name, "location": location, "refs": len(refs), "crop_method": ["guided_center_crop"] * len(refs),
                   "reference_storage": "memory"}
        seen = "I see an object in the centre of your view."
        loc_txt = f" {location}" if location else ""
        if existing and existing["name"] == name.lower():
            text = f"{seen} You already have a {name}. Should I add these views to it" +                    (f" and set its location to {location_noun(location)}?" if location else "?")

            def commit():
                with self.prof.stage("sqlite_write"):
                    oid = existing["id"]
                    self.repo.register_object(name, cat, [], [], location or
                                              (self.repo.latest_confirmed(oid) or {}).get("location"),
                                              captured, self.clock(), None)
                g = self.qwen_gallery.setdefault(oid, [])
                g.extend(refs[: max(0, self.max_refs - len(g))])
                return f"Okay, I updated your {name}."
        else:
            text = f"{seen} Should I remember this as your {name}{loc_txt.replace(' my ', ' your ')}?"

            def commit():
                with self.prof.stage("sqlite_write"):
                    oid = self.repo.register_object(name, cat, [], [], location, captured, self.clock(), None)
                self.qwen_gallery[oid] = list(refs)
                return f"Okay, I'll remember your {name}" + (f" {location}." if location else ".")

        self.fsm.set_pending("register_object", payload, commit, f"Okay, I won't save your {name}.")
        return {"response": text, **payload}

    def _qwen_gallery_live(self):
        live = {o["id"]: o for o in self.repo.list_objects()}
        gal = {oid: v for oid, v in self.qwen_gallery.items() if oid in live and v}
        missing = [live[oid]["name"] for oid in live if oid not in gal]
        return gal, missing

    @staticmethod
    def _reenrol_text(names):
        lst = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        return (f"I don't have reference views of your {lst} in this session, so I can't recognise "
                f"{'it' if len(names) == 1 else 'them'} visually. Please show me your {names[0]} again to re-enrol it.")

    def _qwen_select(self, frame, gallery):
        sel, rec = self._qwen_call(lambda q, img, g: q.match_objects(img, g), frame.image, gallery)
        if sel is None:
            raise NeedsClarification("I couldn't compare this view reliably. Please look at the object again.",
                                     rec.get("error") or "")
        return sel

    def _scan_scene_qwen(self, location):
        gal, missing = self._qwen_gallery_live()
        if not gal:
            return {"response": self._reenrol_text(missing), "matches": [], "needs_reenrolment": missing}
        frames = self._capture(1)
        if not frames:
            return {"response": "I couldn't capture the scene."}
        f = frames[0]
        sel = self._qwen_select(f, gal)
        self.last_visual = {"kind": "objects", "frames": [(f.image, [], None)]}
        if not sel:
            return {"response": "I don't see any of your remembered objects here.", "matches": []}
        matches = []
        for oid in sel:                                   # names resolved only after selection
            matches.append({"object_id": oid, "name": self._owner_label(oid), "score": None, "margin": None,
                            "how": f"{self.hub.vlm_tag}_selection"})
            if not self.live:
                with self.prof.stage("sqlite_write"):
                    self.repo.add_observation(oid, location, f.captured_at, None, False, None, "scan")
        names = " and ".join(f"your {m['name']}" for m in matches)
        if location:
            q = f" Should I update {'its' if len(matches) == 1 else 'their'} location to {location_noun(location)}?"
            captured = f.captured_at

            def commit():
                with self.prof.stage("sqlite_write"):
                    for m in matches:
                        self.repo.add_observation(m["object_id"], location, captured, None, True,
                                                  self.clock(), "scan_confirmed")
                return "Okay, I updated the location."

            self.fsm.set_pending("update_object_location", {"matches": matches, "location": location}, commit,
                                 "Okay, I'll keep the previous location.")
            return {"response": f"This looks like {names}.{q}", "matches": matches}
        return {"response": f"This looks like {names}.", "matches": matches}

    def _recognize_object_qwen(self, name):
        if not self.repo.list_objects():
            return {"response": "I don't have any remembered objects yet."}
        target = self.repo.find_object(name) if name else None
        if name and not target:
            return {"response": f"I don't remember an object called {name}."}
        gal, missing = self._qwen_gallery_live()
        if target and target["id"] not in gal:
            return {"response": self._reenrol_text([target["name"]]), "needs_reenrolment": [target["name"]]}
        if not gal:
            return {"response": self._reenrol_text(missing), "needs_reenrolment": missing}
        f = self._capture(1)[0]
        sel = self._qwen_select(f, gal)          # target name is never sent; whole gallery, anonymous IDs
        self.last_visual = {"kind": "objects", "frames": [(f.image, [], None)]}
        res = {"decision": "match" if sel else "unknown", "selected": sel, "how": f"{self.hub.vlm_tag}_selection"}
        if target:
            if target["id"] in sel:
                if not self.live:
                    with self.prof.stage("sqlite_write"):
                        self.repo.add_observation(target["id"], None, f.captured_at, None, False, None, "recognize")
                return {"response": f"Yes, this looks like your {target['name']}.", **res}
            if sel:
                return {"response": f"No, this looks like your {self._owner_label(sel[0])}, not your {target['name']}.", **res}
            return {"response": f"I don't think this is your {target['name']}.", **res}
        if sel:
            return {"response": f"This looks like your {self._owner_label(sel[0])}.", **res}
        return {"response": "I don't recognise this object.", **res}

    def _match_crops(self, crops):
        results = []
        for crop, box, label, how in crops:
            v = self._embed_crop(crop)
            with self.prof.stage("vector_search"):
                scores = self.repo.objects_index.owner_scores(v)
            d = om.decide(scores, self.min_sim, self.margin)
            results.append({"box": box, "label": label, "how": how, "decision": d, "scores": scores})
        return results

    def scan_scene(self, location: str | None):
        if self.objects_qwen:
            if not self.repo.list_objects():
                return {"response": "I don't have any remembered objects to look for yet."}
            return self._scan_scene_qwen(location)
        if len(self.repo.objects_index) == 0:
            return {"response": "I don't have any remembered objects to look for yet."}
        frames = self._capture(1)
        if not frames:
            return {"response": "I couldn't capture the scene."}
        f = frames[0]
        dets, crops = self._object_crops(f, None, all_objects=True)
        results = self._match_crops(crops)
        self.last_visual = {"kind": "scan", "frames": [(f.image, dets, None)], "results": results}
        best: dict[int, dict] = {}
        ambiguous = []
        for r in results:
            d = r["decision"]
            if d.status == "match":
                if d.object_id not in best or d.best > best[d.object_id]["decision"].best:
                    best[d.object_id] = r
            elif d.status == "ambiguous":
                ambiguous.append(r)
        if not best:
            if ambiguous:
                return {"response": "I might see one of your objects, but I'm not sure which one.",
                        "matches": [], "ambiguous": len(ambiguous)}
            return {"response": "I don't see any of your remembered objects here.", "matches": []}
        matches = []
        for oid, r in best.items():
            matches.append({"object_id": oid, "name": self._owner_label(oid), "score": round(r["decision"].best, 4),
                            "margin": round(r["decision"].margin, 4), "how": r["how"]})
            # record the (unconfirmed) sighting - does not change the confirmed location
            if not self.live:
                with self.prof.stage("sqlite_write"):
                    self.repo.add_observation(oid, location, f.captured_at, r["decision"].best, False, None, "scan")
        names = " and ".join(f"your {m['name']}" for m in matches)
        if location:
            q = f" Should I update {'its' if len(matches) == 1 else 'their'} location to {location_noun(location)}?"
            text = f"This looks like {names}.{q}"
            captured = f.captured_at

            def commit():
                with self.prof.stage("sqlite_write"):
                    for m in matches:
                        self.repo.add_observation(m["object_id"], location, captured, m["score"], True,
                                                  self.clock(), "scan_confirmed")
                return "Okay, I updated the location."

            self.fsm.set_pending("update_object_location", {"matches": matches, "location": location}, commit,
                                 "Okay, I'll keep the previous location.")
        else:
            text = f"This looks like {names}."
        return {"response": text, "matches": matches}

    def update_object_location(self, oid: int, location: str):
        """Direct tool (used after confirmation)."""
        with self.prof.stage("sqlite_write"):
            self.repo.add_observation(oid, location, self.clock(), 1.0, True, self.clock(), "manual")
        return {"response": "Okay, I updated the location."}

    def recognize_object(self, name: str | None):
        if self.objects_qwen:
            return self._recognize_object_qwen(name)
        if len(self.repo.objects_index) == 0:
            return {"response": "I don't have any remembered objects yet."}
        target = self.repo.find_object(name) if name else None
        if name and not target:
            return {"response": f"I don't remember an object called {name}."}
        frames = self._capture(1)
        f = frames[0]
        dets, crops = self._object_crops(f, name or "")
        r = self._match_crops(crops)[0]
        # The enrolment may have used the guided crop when YOLO missed the object.
        # Retry only borderline negatives for a named, class-matched object. Never
        # override an ambiguous result or a match to a different owner.
        d = r["decision"]
        if (self.live and target and r["how"] == "detector:class_match" and d.status == "unknown"
                and self.min_sim - 0.08 <= r["scores"].get(target["id"], 0.0) < self.min_sim):
            crop, box = center_crop(f.image, 0.5)
            alt = self._match_crops([(crop, box, None, "guided_retry")])[0]
            second = alt["decision"]
            if (second.status == "match" and second.object_id == target["id"]
                    and second.best >= max(self.min_sim, float(self.s.get("agent.retry_min_similarity")))):
                r = alt
        self.last_visual = {"kind": "scan", "frames": [(f.image, dets, r["box"])], "results": [r]}
        d = r["decision"]
        res = {"decision": d.status, "score": round(d.best, 4), "margin": round(d.margin, 4), "how": r["how"]}
        if self.live and d.status == "ambiguous":
            return {"response": "Two items look alike. Please show another angle.", "clarification": True, **res}
        if target:
            tscore = r["scores"].get(target["id"], 0.0)
            res["target_score"] = round(tscore, 4)
            if d.status == "match" and d.object_id == target["id"]:
                if not self.live:
                    with self.prof.stage("sqlite_write"):
                        self.repo.add_observation(target["id"], None, f.captured_at, d.best, False, None, "recognize")
                return {"response": f"Yes, this looks like your {target['name']}.", **res}
            if d.status == "match":
                return {"response": f"No, this looks like your {self._owner_label(d.object_id)}, not your {target['name']}.", **res}
            return {"response": f"I don't think this is your {target['name']}.", **res}
        if d.status == "match":
            return {"response": f"This looks like your {self._owner_label(d.object_id)}.", **res}
        return {"response": "I don't recognise this object.", **res}

    def recall_object(self, name: str):
        with self.prof.stage("sqlite_read"):
            o = self.repo.find_object(name)
            obs = self.repo.latest_confirmed(o["id"]) if o else None
        if not o:
            return {"response": f"I don't remember an object called {name}."}
        if not obs or not obs["location"]:
            return {"response": f"I remember your {o['name']}, but I don't have a confirmed location for it."}
        return {"response": f"You last confirmed your {o['name']} {obs['location']} at {pm.fmt_time(obs['captured_at'])}.",
                "observation": obs}

    def last_seen_object(self, name: str):
        with self.prof.stage("sqlite_read"):
            o = self.repo.find_object(name)
            obs = (self.repo.latest_confirmed if self.live else self.repo.last_seen)(o["id"]) if o else None
        if not o:
            return {"response": f"I don't remember an object called {name}."}
        if not obs:
            return {"response": f"I haven't seen your {o['name']} yet."}
        where = f" {obs['location']}" if obs["location"] else ""
        note = "" if obs["confirmed"] else " That sighting isn't confirmed."
        return {"response": f"I last saw your {o['name']}{where} at {pm.fmt_time(obs['captured_at'])}.{note}",
                "observation": obs}

    def list_memories(self):
        with self.prof.stage("sqlite_read"):
            objs = self.repo.list_objects()
            park = self.repo.active_parking()
            prods = self.repo.list_products()
        if objs:
            names = [f"your {o['name']}" for o in objs]
            lst = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            text = f"I remember {len(objs)} object{'s' if len(objs) != 1 else ''}: {lst}."
        else:
            text = "I don't remember any objects yet."
        if park:
            text += " You also have a saved parking location."
        if prods:
            text += f" I have prices for {len(prods)} product{'s' if len(prods) != 1 else ''}."
        return {"response": text, "objects": [o["name"] for o in objs]}

    def forget_memory(self, name: str | None):
        if not name:
            return {"response": "What should I forget?"}
        if re.search(r"\bpark", name):
            return self.clear_parking()
        o = self.repo.find_object(name)
        if o:
            def commit():
                with self.prof.stage("sqlite_write"):
                    self.repo.forget_object(o["id"], self.clock())
                self.qwen_gallery.pop(o["id"], None)
                return f"Okay, I forgot your {o['name']}."

            self.fsm.set_pending("forget_memory", {"object_id": o["id"], "name": o["name"]}, commit,
                                 f"Okay, I'll keep your {o['name']}.")
            return {"response": f"Should I forget your {o['name']}? This deletes its saved views and locations."}
        for p in self.repo.list_products():
            if prm.name_similarity(prm.norm_name(name), p["name_norm"]) >= 0.85:
                def commit(pid=p["id"], pname=p["name"]):
                    self.repo.forget_product(pid, self.clock())
                    return f"Okay, I forgot {pname}."

                self.fsm.set_pending("forget_memory", {"product_id": p["id"]}, commit)
                return {"response": f"Should I forget the price history for {p['name']}?"}
        return {"response": f"I don't remember anything called {name}."}

    # ------------------------------------------------------------ product tools
    def _read_product_qwen(self, frames):
        f, rd = frames[0], None
        for k, fr in enumerate(frames[:2]):
            r, rec = self._qwen_call(lambda q, img: q.read_product(img), fr.image)
            if r is None:
                raise NeedsClarification("I couldn't read the label reliably. Please hold it steady and ask again.",
                                         rec.get("error") or "")
            f, rd = fr, r
            if rd.price is not None or rd.ambiguous:      # retry on a second frame only if no price at all
                break
        self.last_visual = {"kind": "ocr", "frames": [(f.image, [])]}
        return f, rd, None                                  # no MobileNet product embedding outside baseline

    def _read_product(self):
        frames = self._capture(2)
        if not frames:
            return None, None, None
        if self.labels_qwen:
            return self._read_product_qwen(frames)
        best = None
        for f, q, lines, rows in self._ocr_frames(frames[:1]):
            with self.prof.stage("ocr_postprocessing"):
                rd = prm.extract_product(rows)
            best = (f, rd, lines)
        f, rd, lines = best
        if rd.price is None and len(frames) > 1:       # retry on a second frame only if needed
            for f2, q, lines2, rows in self._ocr_frames(frames[1:2]):
                rd2 = prm.extract_product(rows)
                if rd2.price is not None:
                    f, rd, lines = f2, rd2, lines2
        crop, _ = center_crop(f.image, 0.6)               # guided product crop (label + package)
        vec = self._embed_crop(crop)
        return f, rd, vec

    def _qty_str(self, rd):
        if rd.quantity_value is None:
            return None
        v, u = rd.quantity_value, rd.quantity_unit
        if u == "g" and v >= 1000:
            return f"{prm.money(v / 1000)} kg"
        if u == "ml" and v >= 1000:
            return f"{prm.money(v / 1000)} litre"
        return f"{prm.money(v)} {u}"

    def _find_product(self, rd, vec):
        prods = self.repo.list_products()
        scored = []
        for p in prods:
            sim = prm.name_similarity(rd.name_norm or "", p["name_norm"])
            scored.append((sim, p))
        scored.sort(key=lambda x: -x[0])
        vis = self.repo.products_index.owner_scores(vec) if vec is not None else {}
        return scored, vis

    def remember_product_price(self):
        f, rd, vec = self._read_product()
        if rd is None:
            return {"response": "I couldn't capture the label."}
        if rd.price is None:
            return {"response": "I couldn't find a price on this label. Please look closer at the price tag.",
                    "reading": rd.to_dict()}
        if not rd.name:
            return {"response": "I couldn't read the product name. Please look at the label again.",
                    "reading": rd.to_dict()}
        q = self._qty_str(rd)
        text = f"{rd.name}{', ' + q if q else ''}, {prm.say_amount(rd.price, rd.currency)}."
        if rd.mrp is not None and rd.mrp != rd.price:
            text += f" The MRP is {prm.money(rd.mrp)}."
        if rd.ambiguous:
            alts = sorted({c['amount'] for c in rd.candidates if Decimal(c['amount']) != rd.price})
            text += f" I also see {', '.join(prm.money(Decimal(a)) for a in alts)} on the label."
        text += " Should I remember this price?"
        scored, _ = self._find_product(rd, vec)
        same = next((p for s, p in scored if s >= 0.85 and str(p["quantity_value"]) == str(rd.quantity_value)
                     and p["quantity_unit"] == rd.quantity_unit), None)
        d = rd.to_dict()
        captured = f.captured_at

        def commit():
            with self.prof.stage("sqlite_write"):
                self.repo.save_product_price(d, vec, captured, self.clock(), same["id"] if same else None)
            return "Okay, I saved the price."

        self.fsm.set_pending("remember_product_price", d, commit, "Okay, I won't save the price.")
        return {"response": text, "reading": d}

    def compare_product_price(self):
        f, rd, vec = self._read_product()
        if rd is None:
            return {"response": "I couldn't capture the label."}
        if rd.price is None:
            return {"response": "I couldn't read the current price on this label.", "reading": rd.to_dict()}
        with self.prof.stage("sqlite_read"):
            scored, vis = self._find_product(rd, vec)
        named = [(s, p) for s, p in scored if s >= 0.85]
        d = rd.to_dict()
        if not named:
            # name unreadable / new: fall back to visual identity, but require confirmation
            if vis:
                pid, vscore = max(vis.items(), key=lambda kv: kv[1])
                if vscore >= self.min_sim and not rd.name:
                    p = next(p for s, p in scored if p["id"] == pid)
                    return self._confirm_then_compare(p, rd, f"This looks like {p['name']}, but I couldn't read the name. "
                                                             f"Is it the same product?")
            nm = rd.name or "this product"
            text = f"I don't have a previous price for {nm}."
            captured = f.captured_at

            def commit():
                self.repo.save_product_price(d, vec, captured, self.clock(), None)
                return "Okay, I saved the price."

            if rd.name:
                text += " Should I remember this price?"
                self.fsm.set_pending("remember_product_price", d, commit, "Okay.")
            return {"response": text, "reading": d, "history": False}
        same_qty = [p for s, p in named if str(p["quantity_value"]) == str(rd.quantity_value)
                    and p["quantity_unit"] == rd.quantity_unit]
        if same_qty:
            p = same_qty[0]
            return self._compare(p, rd)
        p = named[0][1]
        if p["quantity_unit"] and rd.quantity_unit and p["quantity_unit"] != rd.quantity_unit:
            return {"response": f"I have {p['name']} in {p['quantity_unit']}, but this is measured in {rd.quantity_unit}, "
                                f"so I can't compare them.", "reading": d}
        if p["quantity_value"] is None or rd.quantity_value is None:
            return self._confirm_then_compare(p, rd, f"I found {p['name']} in memory, but I can't verify the pack size. "
                                                     f"Should I compare anyway?")
        unit = p["quantity_unit"]
        per = "100 " + unit if unit in ("g", "ml") else "piece"
        return self._confirm_then_compare(
            p, rd, f"I found {p['name']} {prm.money(Decimal(p['quantity_value']))} {unit} in memory, but this pack is "
                   f"{self._qty_str(rd)}. Should I compare the price per {per}?")

    def _compare(self, p, rd):
        with self.prof.stage("sqlite_read"):
            last = self.repo.latest_price(p["id"])
        if not last:
            return {"response": f"I don't have a previous price for {p['name']}."}
        pq = Decimal(p["quantity_value"]) if p["quantity_value"] else None
        res = prm.compare_prices(Decimal(last["price"]), last["currency"], rd.price, rd.currency,
                                 pq, rd.quantity_value, p["quantity_unit"])
        return {"response": res["response"], "comparison": res, "product_id": p["id"], "reading": rd.to_dict()}

    def _confirm_then_compare(self, p, rd, question):
        def commit():
            return self._compare(p, rd)["response"]

        self.fsm.set_pending("compare_product_price", {"product_id": p["id"]}, commit,
                             "Okay, I won't compare them.")
        return {"response": question, "needs_confirmation": True, "reading": rd.to_dict()}
