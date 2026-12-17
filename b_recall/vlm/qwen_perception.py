"""Qwen3-VL perception: parking-sign reading, product-label reading and anonymous object selection.

Model output is *data only*: it is parsed, strictly validated and converted into the same typed
readings the baseline produces (FrameReading / ProductReading / candidate IDs). It never selects a
tool, never touches SQL and never authorises a write - the agent's confirmation state machine does.
Any invalid output, timeout, truncation or conflict yields None, which the tools turn into a
clarification request with no write."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import time
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np

from b_recall.skills import parking_memory as pm
from b_recall.skills import product_memory as prm
from b_recall.vlm.llama_server import LlamaServer, VLMError, encode_image
from b_recall.vlm.prompts import OBJECT_PROMPT, PARKING_PROMPT, PARKING_PROMPTS, PRODUCT_PROMPT, SYSTEM_V1

FLOOR_RE = re.compile(r"^(?:[BPLU][0-9]{1,2}|G|LG|UG)$")
ZONE_RE = re.compile(r"^[A-Z]$")
BAY_RE = re.compile(r"^[0-9]{1,4}$")
PILLAR_RE = re.compile(r"^[A-Z]?[0-9]{1,3}$")
OTHER_BAY_RE = re.compile(r"^(?:[A-Z]-?)?[0-9]{1,4}$")
AMOUNT_RE = re.compile(r"^[0-9]{1,6}(?:\.[0-9]{1,2})?$")
QTY_RE = re.compile(r"^[0-9]{1,5}(?:\.[0-9]{1,3})?$")
ID_ALPHABET = "ACDEFHJKMNPRTUVWXY"      # no B/O/I/L/S/G/Q/Z: avoids digit look-alikes
ID_DIGITS = "2345679"



NUM_IN_TEXT = re.compile(r"(?<![0-9.])([0-9]{1,6}(?:[.,][0-9]{1,3})?)(?![0-9])")
MRP_KW = re.compile(r"\bM\.?R\.?P\b")
OFFER_KW = re.compile(r"\b(OFFER|SALE|DEAL|NOW|OUR PRICE|SPECIAL|YOU PAY|SELLING)\b")
CUR_KW = re.compile(r"(\u20b9|\bRS\b|\bRS\.|\bINR\b|RUPEE)")
PILLAR_KW = re.compile(r"\b(PILLAR|COLUMN|COL)\b")


def _lines(o, key):
    ls = [x.strip() for x in o.get(key, []) if isinstance(x, str)]
    return ls, [x.upper() for x in ls]


def _amounts_in(line: str) -> list[tuple[Decimal, str]]:
    out = []
    for m in NUM_IN_TEXT.finditer(line):
        raw = m.group(1).replace(",", ".")
        try:
            out.append((Decimal(raw), raw))
        except Exception:
            pass
    return out


class SchemaError(ValueError):
    pass


def _check_type(v, spec, path):
    if "enum" in spec:
        if v not in spec["enum"]:
            raise SchemaError(f"{path}: {v!r} not in enum")
        return
    t = spec.get("type")
    types = t if isinstance(t, list) else [t]
    ok = False
    for tt in types:
        if tt == "null" and v is None: ok = True
        elif tt == "string" and isinstance(v, str): ok = True
        elif tt == "boolean" and isinstance(v, bool): ok = True
        elif tt == "number" and isinstance(v, (int, float)) and not isinstance(v, bool): ok = True
        elif tt == "array" and isinstance(v, list): ok = True
        elif tt == "object" and isinstance(v, dict): ok = True
    if not ok:
        raise SchemaError(f"{path}: type {type(v).__name__} not in {types}")
    if isinstance(v, str) and len(v) > spec.get("maxLength", 10 ** 6):
        raise SchemaError(f"{path}: too long")
    if isinstance(v, list):
        if len(v) > spec.get("maxItems", 10 ** 6):
            raise SchemaError(f"{path}: too many items")
        for i, x in enumerate(v):
            _check_type(x, spec.get("items", {}), f"{path}[{i}]")
    if isinstance(v, dict):
        validate_object(v, spec, path)


def validate_object(obj, schema, path="$"):
    """Strict validation: exact key set, declared types, enums, lengths. No coercion."""
    if not isinstance(obj, dict):
        raise SchemaError(f"{path}: not an object")
    props = schema["properties"]
    extra = set(obj) - set(props)
    missing = set(schema.get("required", [])) - set(obj)
    if extra:
        raise SchemaError(f"{path}: unexpected keys {sorted(extra)}")
    if missing:
        raise SchemaError(f"{path}: missing keys {sorted(missing)}")
    for k, spec in props.items():
        if k in obj:
            _check_type(obj[k], spec, f"{path}.{k}")
    return obj


def parse_json_strict(text: str) -> dict:
    t = text.strip()
    if not (t.startswith("{") and t.endswith("}")):
        raise SchemaError("output is not a single JSON object")
    return json.loads(t)


def _clean(s):
    return None if s is None else s.strip()


def anon_ids(n: int, rng: random.Random) -> list[str]:
    out = set()
    while len(out) < n:
        out.add(rng.choice(ID_ALPHABET) + rng.choice(ID_DIGITS) + rng.choice(ID_ALPHABET))
    ids = sorted(out)
    rng.shuffle(ids)
    return ids


def reference_crop(img: np.ndarray, frac: float = 0.5) -> np.ndarray:
    """Guided centre crop (pure OpenCV geometry, no model) used for enrolment views in qwen mode."""
    h, w = img.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


def candidate_sheet(views: list[np.ndarray], tile_w: int, tile_h: int) -> np.ndarray:
    tiles = [cv2.resize(v, (tile_w, tile_h), interpolation=cv2.INTER_AREA) for v in views]
    sep = np.full((tile_h, 4, 3), 255, np.uint8)
    out = []
    for i, t in enumerate(tiles):
        if i:
            out.append(sep)
        out.append(t)
    return np.hstack(out)


def transcript_rows(lines) -> list:
    """VLM transcription -> text rows for the deterministic parsers (uniform height, top-to-bottom order).
    The text is untrusted data, exactly like OCR text: it is only pattern-matched, never executed."""
    from b_recall.skills.text_utils import Row

    out = []
    for i, t in enumerate(lines or []):
        if isinstance(t, str) and t.strip():
            out.append(Row(text=t.strip(), conf=1.0, height=30.0, cx=0.0, cy=40.0 * i))
    return out


class QwenPerception:
    section = "qwen"        # settings section holding model / runtime config (subclasses override)
    model_tag = "qwen3vl"

    def __init__(self, settings, threads: int, profiler=None, log_dir: Path | None = None):
        from b_recall.config import REPO_ROOT

        self.s, self.threads, self.prof = settings, int(threads), profiler
        q = settings.get(self.section) or {}
        md = settings.models_dir
        binary = Path(q.get("server_binary", "qwen3vl/bin/llama-server"))
        self.server = LlamaServer(
            binary if binary.is_absolute() else md / binary,
            md / q.get("model", "qwen3vl/Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
            md / q.get("mmproj", "qwen3vl/mmproj-Qwen3VL-4B-Instruct-F16.gguf"),
            threads=self.threads, ctx=int(q.get("context", 4096)),
            log_path=(log_dir or REPO_ROOT / "outputs" / self.section) / f"llama_server_t{self.threads}.log",
            startup_timeout_s=float(q.get("startup_timeout_s", 180)), seed=int(q.get("seed", 42)),
            image_max_tokens=q.get("image_max_tokens"), request_extra=q.get("request_extra"))
        self.timeout_s = float(q.get("request_timeout_s", 120))
        self.scene_max_side = int(q.get("scene_max_side", 896))
        self.label_max_side = int(q.get("label_max_side", 896))
        self.tile_w, self.tile_h = int(q.get("ref_tile_w", 224)), int(q.get("ref_tile_h", 126))
        self.seed = int(q.get("seed", 42))
        self.parking_prompt = PARKING_PROMPTS[q.get("parking_prompt") or "parking-v1"]
        # label_parser: "vlm" (default: fields from the model's JSON) | "rules" (design variant: the model only
        # transcribes sign_lines / label_lines; the baseline's deterministic text parsers extract the fields)
        self.label_parser = q.get("label_parser") or             ("rules" if settings.get("perception.mode") == "lfm-router" else "vlm")
        self.calls: list[dict] = []          # every request with timings, validity and raw text

    # ------------------------------------------------------------ plumbing
    def close(self):
        self.server.stop()

    @property
    def loaded(self) -> bool:
        return self.server.running

    def _run(self, task: dict, content: list, schema: dict, prep_ms: float, sizes, nbytes) -> tuple[dict | None, dict]:
        rec = {"task": task["id"], "prompt_version": task["version"], "threads": self.threads,
               "max_tokens": task["max_tokens"], "context": self.server.ctx, "valid": False, "error": None,
               "raw": None}
        t0 = time.perf_counter()
        load = 0.0
        if not self.server.running:
            load = self.server.start()
        rec["server_load_ms"] = load
        try:
            res = self.server.chat(SYSTEM_V1, content, schema, task["max_tokens"], self.timeout_s, prep_ms, sizes,
                                   nbytes)
            rec.update(res.to_dict())
            rec["raw"] = res.text
            if res.finish_reason == "length":
                raise VLMError("truncated", "max_tokens reached", res)
            tv = time.perf_counter()
            obj = validate_object(parse_json_strict(res.text), schema)
            rec["validation_ms"] = (time.perf_counter() - tv) * 1000
            rec["valid"] = True
            return obj, rec
        except VLMError as e:
            rec["error"] = e.kind
            if e.kind == "timeout":
                self.server.stop()              # bounded: never leave a wedged worker behind
            return None, rec
        except (SchemaError, json.JSONDecodeError) as e:
            rec["error"] = f"invalid:{e}"[:200]
            return None, rec
        finally:
            rec["time_to_validated_ms"] = (time.perf_counter() - t0) * 1000 - load + rec.get("preprocess_ms", 0)
            self.calls.append(rec)

    def _image_part(self, img, max_side):
        t0 = time.perf_counter()
        url, size = encode_image(img, max_side)
        return {"type": "image_url", "image_url": {"url": url}}, size, (time.perf_counter() - t0) * 1000, len(url)

    # ------------------------------------------------------------ parking
    def read_parking_frame(self, img: np.ndarray) -> tuple[pm.FrameReading | None, dict]:
        part, size, prep, nb = self._image_part(img, self.label_max_side)
        pp = getattr(self, "parking_prompt", PARKING_PROMPT)
        content = [part, {"type": "text", "text": pp["text"]}]
        obj, rec = self._run(pp, content, pp["schema"], prep, [size], nb)
        if obj is None:
            return None, rec
        if getattr(self, "label_parser", "vlm") == "rules":
            fr = pm.extract_frame(transcript_rows(obj.get("sign_lines")))
            rec["parsed"] = fr.__dict__ | {"parser": "rules"}
            return fr, rec
        try:
            fr = self.to_frame_reading(obj)
        except SchemaError as e:
            rec["valid"], rec["error"] = False, f"invalid:{e}"
            return None, rec
        rec["parsed"] = fr.__dict__ | {"corrected": [], "alternatives": fr.alternatives}
        return fr, rec

    @staticmethod
    def to_frame_reading(o: dict) -> pm.FrameReading:
        raw_lines, up = _lines(o, "sign_lines")

        def printed_digits(v):
            """Number or digit string -> digits exactly as transcribed (keeps leading zeros)."""
            if v is None:
                return None
            if isinstance(v, str):
                return v.strip()
            if isinstance(v, float) and not v.is_integer():
                raise SchemaError(f"non-integer number {v!r}")
            n = int(v)
            for tok in re.findall(r"[0-9]+", " ".join(up)):
                if int(tok) == n:
                    return tok
            return str(n)

        floor = _clean(o["floor"]); zone = _clean(o["zone"])
        bay = printed_digits(o["bay"]); pillar = printed_digits(o["pillar"])
        if floor is not None:
            floor = floor.upper().replace(" ", "").replace("-", "")
            if not FLOOR_RE.match(floor):
                raise SchemaError(f"floor {o['floor']!r} has an invalid format")
        if zone is not None:
            zone = zone.upper().removeprefix("ZONE").strip()
            if not ZONE_RE.match(zone):
                raise SchemaError(f"zone {o['zone']!r} has an invalid format")
        if bay is not None and not BAY_RE.match(bay):
            raise SchemaError(f"bay {o['bay']!r} has an invalid format")
        if pillar is not None:
            pillar = pillar.upper().replace(" ", "").replace("-", "")
            if not PILLAR_RE.match(pillar):
                raise SchemaError(f"pillar {o['pillar']!r} has an invalid format")
        others = []
        for x in o["other_bays"]:
            x = x.strip().upper()
            if not OTHER_BAY_RE.match(x):
                raise SchemaError(f"other_bays item {x!r} has an invalid format")
            others.append(x)
        # ---- evidence check against the model's own transcription (sign_lines); no OCR model involved
        joined = " | ".join(up)
        compact = re.sub(r"[^A-Z0-9]", "", joined)
        dropped = []
        if bay is not None and bay not in re.sub(r"[^0-9]", " ", joined).split():
            raise SchemaError(f"conflict: bay {bay!r} not in transcribed sign text")
        if zone is not None and not re.search(r"(?<![A-Z])" + zone + r"(?![A-Z])", joined):
            raise SchemaError(f"conflict: zone {zone!r} not in transcribed sign text")
        if floor is not None and floor not in compact and not re.search(r"(LEVEL|BASEMENT|FLOOR)", joined):
            raise SchemaError(f"conflict: floor {floor!r} not in transcribed sign text")
        if pillar is not None and not any(PILLAR_KW.search(l) and pillar in re.sub(r"[^A-Z0-9]", "", l) for l in up):
            dropped.append(f"pillar:{pillar}")
            pillar = None
        # other_bays are NOT required to be in sign_lines: they can only trigger a "please check the
        # number" clarification (the cautious direction), never a different saved value.
        fields = [floor, zone, bay, pillar]
        if not o["is_parking_sign"] and any(fields):
            raise SchemaError("conflict: is_parking_sign=false but fields present")
        fr = pm.FrameReading(floor=floor, floor_raw=o["floor"], zone=zone, bay_raw=bay,
                             bay=int(bay) if bay else None, landmark=f"pillar {pillar}" if pillar else None,
                             conf=1.0 if any(fields) else 0.0, raw_text=" | ".join(raw_lines))
        fr.corrected = []                     # the baseline uses this for OCR glyph fixes; never set here
        fr.__dict__["dropped_unsupported"] = dropped
        seen = {fr.bay} if fr.bay is not None else set()
        for x in others:
            d = re.sub(r"^[A-Z]-?", "", x)
            z = x[0] if x[0].isalpha() else None
            if int(d) not in seen:
                seen.add(int(d))
                fr.alternatives.append({"code": f"{z + '-' if z else ''}{d}", "prominence": 1.0})
        return fr

    # ------------------------------------------------------------ product
    def read_product(self, img: np.ndarray) -> tuple[prm.ProductReading | None, dict]:
        part, size, prep, nb = self._image_part(img, self.label_max_side)
        content = [part, {"type": "text", "text": PRODUCT_PROMPT["text"]}]
        obj, rec = self._run(PRODUCT_PROMPT, content, PRODUCT_PROMPT["schema"], prep, [size], nb)
        if obj is None:
            return None, rec
        if getattr(self, "label_parser", "vlm") == "rules":
            rows = transcript_rows(obj.get("label_lines"))
            if not rows:
                rec["valid"], rec["error"] = False, "invalid:no label lines"
                return None, rec
            rd = prm.extract_product(rows)
            rec["parsed"] = rd.to_dict() | {"parser": "rules"}
            return rd, rec
        try:
            rd = self.to_product_reading(obj)
        except SchemaError as e:
            rec["valid"], rec["error"] = False, f"invalid:{e}"
            return None, rec
        rec["parsed"] = rd.to_dict()
        return rd, rec

    @staticmethod
    def to_product_reading(o: dict) -> prm.ProductReading:
        raw_lines, up = _lines(o, "label_lines")
        in_text = [(i, amt, raw) for i, l in enumerate(up) for amt, raw in _amounts_in(l)]

        def ground(x, what):
            """Number -> (Decimal as printed, line index). Must occur in the transcription."""
            if x is None:
                return None, None
            d = Decimal(str(x))
            if d < 0 or d >= Decimal(10) ** 6:
                raise SchemaError(f"{what} {x!r} out of range")
            hits = [(i, raw) for i, amt, raw in in_text if amt == d]
            if not hits:
                raise SchemaError(f"conflict: {what} {x!r} not in transcribed label text")
            i, raw = hits[0]
            return Decimal(raw), i

        name = _clean(o["product"])
        if name is not None and not re.search(r"[A-Za-z]", name):
            raise SchemaError("product name has no letters")
        variant = _clean(o["variant"])
        if name and variant and variant.lower() not in name.lower():
            name = f"{name} {variant}"
        reasons = []
        qv, qu, qraw = None, None, None
        if o["pack_value"] is not None:
            if o["pack_unit"] is None:
                raise SchemaError("pack size without unit")
            v, _ = ground(o["pack_value"], "pack_value")
            qraw = f"{v} {o['pack_unit']}"
            base, mult = {"kg": ("g", 1000), "l": ("ml", 1000)}.get(o["pack_unit"], (o["pack_unit"], 1))
            qu, qv = base, v * mult
            if qv == qv.to_integral_value():
                qv = Decimal(int(qv))
        mrp, mi = ground(o["mrp"], "mrp")
        offer, oi = ground(o["offer_price"], "offer_price")
        others = [ground(x, "other_prices")[0] for x in o["other_prices"]]
        # labels must be visible on the same line, otherwise the amount is treated as unlabelled
        if mrp is not None and not MRP_KW.search(up[mi]):
            others.append(mrp); mrp = None; reasons.append("mrp_label_not_visible")
        if offer is not None and not OFFER_KW.search(up[oi]):
            others.append(offer); offer = None; reasons.append("offer_label_not_visible")
        seen, uniq = set(), []
        for x in others:
            if x not in seen and x != offer and x != mrp:
                seen.add(x); uniq.append(x)
        others = uniq
        cur = o["currency"]
        if cur is not None and not any(CUR_KW.search(l) for l in up):
            cur = None
            reasons.append("currency_not_visible")
        cands = []
        if mrp is not None:
            cands.append({"amount": mrp, "currency": cur, "kind": "mrp", "prominence": 1.0, "raw": str(mrp)})
        if offer is not None:
            cands.append({"amount": offer, "currency": cur, "kind": "offer", "prominence": 1.0, "raw": str(offer)})
        for x in others:
            cands.append({"amount": x, "currency": cur, "kind": "unknown", "prominence": 1.0, "raw": str(x)})
        ambiguous, price = False, None
        if offer is not None:
            price = offer
            if others:
                ambiguous = True
                reasons.append("additional_unlabelled_prices")
        elif len(others) == 1:
            price = others[0]
        elif len(others) >= 2:
            ambiguous = True
            reasons.append("multiple_unlabelled_prices")
        elif mrp is not None:
            price = mrp
            reasons.append("mrp_only")
        if price is None and not ambiguous:
            reasons.append("no_price")
        return prm.ProductReading(name, prm.norm_name(name) if name else None, qv, qu, qraw, price, cur, mrp,
                                  cands, ambiguous, reasons, " | ".join(raw_lines), 1.0)

    # ------------------------------------------------------------ objects
    def match_objects(self, scene: np.ndarray, gallery: dict[int, list[np.ndarray]]) -> tuple[list[int] | None, dict]:
        """Select which enrolled objects (by anonymous ID) appear in the scene. Names are never sent.
        The whole gallery is sent; IDs and order are randomised reproducibly from the seed and the
        scene pixels (not filenames). Returns None on invalid output (caller asks to try again)."""
        oids = sorted(gallery)
        dig = hashlib.sha256(np.ascontiguousarray(scene[::7, ::7]).tobytes()).hexdigest()
        rng = random.Random(f"{self.seed}:{dig}:{','.join(map(str, oids))}")
        ids = anon_ids(len(oids), rng)
        order = list(range(len(oids)))
        rng.shuffle(order)
        id_of = {oids[i]: ids[k] for k, i in enumerate(order)}
        oid_of = {v: k for k, v in id_of.items()}
        prep, sizes, nbytes = 0.0, [], 0
        content = [{"type": "text", "text": OBJECT_PROMPT["text_intro"]}]
        for i in order:
            oid = oids[i]
            t0 = time.perf_counter()
            sheet = candidate_sheet(gallery[oid], self.tile_w, self.tile_h)
            prep += (time.perf_counter() - t0) * 1000
            part, size, p, nb = self._image_part(sheet, 10 ** 5)
            prep += p; sizes.append(size); nbytes += nb
            content += [{"type": "text", "text": f"Candidate {id_of[oid]}:"}, part]
        part, size, p, nb = self._image_part(scene, self.scene_max_side)
        prep += p; sizes.append(size); nbytes += nb
        content += [{"type": "text", "text": OBJECT_PROMPT["text_query"] + " Candidate IDs: " +
                     ", ".join(id_of[oids[i]] for i in order) + "."}, part]
        schema = copy.deepcopy(OBJECT_PROMPT["schema"])
        schema["properties"]["matches"]["items"]["enum"] = [id_of[oids[i]] for i in order]
        obj, rec = self._run(OBJECT_PROMPT, content, schema, prep, sizes, nbytes)
        rec["n_candidates"] = len(oids)
        rec["anon_ids"] = [id_of[oids[i]] for i in order]
        if obj is None:
            return None, rec
        sel = obj["matches"]
        if len(set(sel)) != len(sel):
            rec["valid"], rec["error"] = False, "invalid:duplicate ids"
            return None, rec
        rec["selected_anon"] = sel
        res = [oid_of[x] for x in sel]          # names are resolved by the caller, after selection
        rec["selected_oids"] = res
        return res, rec


class LfmPerception(QwenPerception):
    """Same prompts, schemas, strict validation, grounding and clarification fallback as QwenPerception;
    only the GGUF (LiquidAI LFM3-VL-2B) and its settings section differ. The llama-server runtime is the
    same pinned CPU build (-ngl 0, --no-mmproj-offload)."""
    section = "lfm"
    model_tag = "lfm3vl"


def perception_class(section: str):
    return {"qwen": QwenPerception, "lfm": LfmPerception}[section]
