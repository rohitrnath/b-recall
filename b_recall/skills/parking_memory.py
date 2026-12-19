"""Parking memory: extraction of floor / zone / bay from OCR, multi-frame consensus,
spoken formatting and comparison. Pure logic (no model calls) - unit testable."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime

from b_recall.skills.text_utils import Row, normalize_text, to_digits, to_letter

NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
             "eleven", "twelve"]

KW_BAY = r"(?:BAY|SLOT|SPACE|SPOT|STALL|NO\.?|#)"
TOK = r"[0-9OQDILSBZ|]"


@dataclass
class FrameReading:
    floor: str | None = None
    floor_raw: str | None = None
    zone: str | None = None
    bay_raw: str | None = None          # as displayed (keeps leading zeros), after correction
    bay: int | None = None              # normalised integer for comparison
    landmark: str | None = None
    corrected: list = field(default_factory=list)   # fields that needed OCR char correction
    alternatives: list = field(default_factory=list)  # other bay numbers visible
    conf: float = 0.0
    raw_text: str = ""

    def empty(self) -> bool:
        return not any([self.floor, self.zone, self.bay_raw, self.landmark])


@dataclass
class ParkingReading:
    floor: str | None
    zone: str | None
    bay_raw: str | None
    bay: int | None
    landmark: str | None
    confidence: float
    agreement: dict
    ambiguous: bool
    reasons: list
    alternatives: list
    frames_used: int
    frames_total: int
    raw_texts: list

    def code(self) -> str | None:
        if self.zone and self.bay_raw:
            return f"{self.zone}-{self.bay_raw}"
        if self.bay_raw:
            return self.bay_raw
        return None

    def to_dict(self):
        return asdict(self)


def _floor_norm(tok: str) -> tuple[str | None, bool]:
    t = tok.replace("-", "").replace(" ", "")
    if t in {"G", "GF", "LG", "UG"}:
        return t if t != "GF" else "G", False
    m = re.fullmatch(r"([BPLU]|8)(\d{1,2}|[OIS])", t)
    if m:
        pre, num = m.group(1), m.group(2)
        corrected = False
        if pre == "8":
            pre, corrected = "B", True
        n, c2 = to_digits(num)
        return f"{pre}{int(n)}", corrected or c2
    m = re.fullmatch(r"(\d{1,2})", t)
    if m:
        return f"L{int(t)}", False
    return None, False


def extract_frame(rows: list[Row]) -> FrameReading:
    r = FrameReading()
    if not rows:
        return r
    r.conf = sum(x.conf for x in rows) / len(rows)
    texts = [normalize_text(x.text) for x in rows]
    r.raw_text = " | ".join(texts)
    full = " | ".join(texts)

    # ---- compound codes like B2-C-047 ----
    m = re.search(r"\b([BPL8]\d)\s*-\s*([A-Z])\s*-\s*(" + TOK + r"{2,4})\b", full)
    if m:
        r.floor, c = _floor_norm(m.group(1)); r.floor_raw = m.group(1)
        if c: r.corrected.append("floor")
        r.zone = m.group(2)
        d, c = to_digits(m.group(3))
        if d:
            r.bay_raw, r.bay = d, int(d)
            if c: r.corrected.append("bay")

    # ---- floor ----
    if not r.floor:
        m = re.search(r"\b(?:LEVEL|LVL|FLOOR|FLR|FL)\s*[-:.]?\s*([BPLU8]?\s*-?\s*\d{1,2}|G|LG|UG)\b", full)
        if not m:
            m2 = re.search(r"\bBASEMENT\s*[-:.]?\s*(\d)\b", full)
            if m2:
                r.floor, r.floor_raw = f"B{int(m2.group(1))}", m2.group(0)
        if m:
            r.floor, c = _floor_norm(m.group(1)); r.floor_raw = m.group(0)
            if c: r.corrected.append("floor")
    if not r.floor:
        for t in texts:   # stand-alone row token such as "B2", "P3", "B-1", "LG"
            tt = t.replace(" ", "")
            if re.fullmatch(r"([BPU]-?\d|8\d|LG|UG|B-?[OIS])", tt):
                f, c = _floor_norm(tt)
                if f:
                    r.floor, r.floor_raw = f, t
                    if c: r.corrected.append("floor")
                    break

    # ---- zone ----
    if not r.zone:
        m = re.search(r"\bZONE\s*[-:.]?\s*([A-Z0-9])\b", full)
        if m:
            z, c = to_letter(m.group(1))
            if z:
                r.zone = z
                if c: r.corrected.append("zone")

    # ---- bay numbers (collect all candidates, choose the most prominent) ----
    cands = []   # (height, zone_or_None, digits, corrected)
    if not r.bay_raw:
        for row, t in zip(rows, texts):
            # Combined floor and bay painted on the ground, e.g. 8F166.
            # Preserve the whole marking when reporting adjacent alternatives.
            for m in re.finditer(r"\b(\d{1,2}F)[ -]?(\d{2,4})\b", t):
                cands.append((row.height, m[1], m[2], False))
            for m in re.finditer(r"\b" + KW_BAY + r"\s*[-:.]?\s*(" + TOK + r"{1,4})\b", t):
                d, c = to_digits(m.group(1))
                if d:
                    cands.append((row.height, None, d, c))
            for m in re.finditer(r"(?<![A-Z])([A-Z0-9])\s*-\s*(" + TOK + r"{2,4})\b|\b([A-Z])(\d{3,4})\b", t):
                if m.group(1):
                    zl, d = m.group(1), m.group(2)
                else:
                    zl, d = m.group(3), m.group(4)
                if re.fullmatch(r"[BPL]", zl) and len(d) <= 2 and not re.search(r"-", m.group(0)):
                    continue
                z, cz = to_letter(zl)
                dd, c = to_digits(d)
                if z and dd and not (r.floor_raw and m.group(0).replace(" ", "") == r.floor_raw.replace(" ", "")):
                    cands.append((row.height, z, dd, c or cz))
            if not cands and re.fullmatch(TOK + r"{2,4}", t.replace(" ", "")) and any(ch.isdigit() for ch in t):
                d, c = to_digits(t.replace(" ", ""))
                if d and not (r.floor and t.replace(" ", "") in {r.floor, (r.floor_raw or "").replace(" ", "")}):
                    cands.append((row.height * 0.9, None, d, c))
    if cands:
        cands.sort(key=lambda x: -x[0])
        h, z, d, c = cands[0]
        r.bay_raw, r.bay = d, int(d)
        if z and not r.zone:
            r.zone = z
        if c: r.corrected.append("bay")
        seen = {(z, int(d))}
        for h2, z2, d2, _ in cands[1:]:
            if (z2, int(d2)) not in seen:
                seen.add((z2, int(d2)))
                r.alternatives.append({"code": f"{z2 + '-' if z2 else ''}{d2}", "prominence": round(h2 / h, 2)})

    # ---- landmark (pillar) ----
    m = re.search(r"\b(?:PILLAR|COLUMN|COL|POST)\s*[-:.]?\s*([A-Z]?\s*-?\s*\d{1,3})\b", full)
    if m:
        r.landmark = "pillar " + m.group(1).replace(" ", "")
    return r


def consensus(readings: list[FrameReading], qualities: list[float] | None = None,
              min_agreement: float = 0.5) -> ParkingReading:
    n = len(readings)
    qualities = qualities or [1.0] * n
    fields = ["floor", "zone", "bay_raw", "landmark"]
    votes: dict[str, dict] = {f: defaultdict(float) for f in fields}
    present = {f: 0 for f in fields}
    used = 0
    reasons = []
    for rd, q in zip(readings, qualities):
        if rd.empty():
            continue
        used += 1
        w = max(0.05, rd.conf) * max(0.2, q)
        for f in fields:
            v = getattr(rd, f)
            if v is None:
                continue
            # bay: compare as integer so leading-zero variants vote together
            key = str(int(v)) if f == "bay_raw" else v
            wf = w * (0.6 if f.split("_")[0] in [c.split("_")[0] for c in rd.corrected] else 1.0)
            votes[f][key] += wf
            present[f] += 1
    out: dict = {}
    agreement = {}
    ambiguous = False
    for f in fields:
        if not votes[f]:
            out[f] = None
            continue
        ranked = sorted(votes[f].items(), key=lambda kv: -kv[1])
        tot = sum(votes[f].values())
        agr = ranked[0][1] / tot
        agreement[f] = round(agr, 3)
        out[f] = ranked[0][0]
        if agr < min_agreement or (len(ranked) > 1 and ranked[1][1] > 0.8 * ranked[0][1]):
            ambiguous = True
            reasons.append(f"conflicting_{f}:" + ",".join(k for k, _ in ranked[:3]))
    bay_raw = None
    if out["bay_raw"] is not None:
        # recover the displayed form (with leading zeros) most voted among frames agreeing on the int
        forms = defaultdict(int)
        for rd in readings:
            if rd.bay is not None and str(rd.bay) == out["bay_raw"]:
                forms[rd.bay_raw] += 1
        bay_raw = max(forms.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
    alts = []
    for rd in readings:
        for a in rd.alternatives:
            if a["prominence"] >= 0.8 and a not in alts:
                alts.append(a)
                ambiguous = True
                reasons.append("multiple_prominent_numbers")
    if any(rd.corrected for rd in readings) and used and             sum(1 for rd in readings if rd.corrected) / used > 0.5:
        reasons.append("ocr_character_correction_applied")
    conf_vals = [agreement.get(f, 0) for f in ("floor", "zone", "bay_raw") if out.get(f) is not None]
    base_conf = sum(conf_vals) / len(conf_vals) if conf_vals else 0.0
    mean_ocr = sum(rd.conf for rd in readings if not rd.empty()) / used if used else 0.0
    if used == 0:
        reasons.append("no_parking_text")
    return ParkingReading(out["floor"], out["zone"], bay_raw, int(bay_raw) if bay_raw else None,
                          out["landmark"], round(base_conf * mean_ocr, 3), agreement, ambiguous,
                          sorted(set(reasons)), alts, used, n, [rd.raw_text for rd in readings])


def floor_spoken(floor: str | None) -> str | None:
    if not floor:
        return None
    special = {"G": "the ground level", "LG": "the lower ground level", "UG": "the upper ground level"}
    if floor in special:
        return special[floor]
    m = re.fullmatch(r"([BPLU])(\d+)", floor)
    if not m:
        return f"level {floor}"
    n = int(m.group(2))
    word = NUM_WORDS[n] if n < len(NUM_WORDS) else str(n)
    return {"B": f"basement level {word}", "P": f"parking level {word}", "L": f"level {word}",
            "U": f"upper level {word}"}[m.group(1)]


def describe(floor, zone, bay_raw, landmark) -> str:
    fs = floor_spoken(floor)
    loc = []
    if fs:
        loc.append(f"on {fs}")
    if zone:
        loc.append(f"zone {zone}" if fs else f"in zone {zone}")
    if bay_raw:
        loc.append(f"near bay {bay_raw}")
    elif landmark:
        loc.append(f"near {landmark}")   # pillar number used as a landmark when no bay is known
    if not loc:
        return "I couldn't determine the parking location"
    return "You parked " + ", ".join(loc)


def fmt_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%I:%M %p").lstrip("0")


def code_of(zone, bay_raw, floor=None, with_floor=False) -> str:
    c = f"{zone}-{bay_raw}" if zone and bay_raw else (bay_raw or zone or "unknown")
    return f"{floor}, {c}" if with_floor and floor else c


def compare(current: ParkingReading, saved: dict) -> tuple[bool | None, str]:
    """Return (is_same, response). Compares integers so 47 == 047. No navigation directions."""
    if current.bay is None and current.landmark is None:
        return None, "I couldn't read a parking number here. Please look directly at the sign."
    s_code = code_of(saved.get("zone"), saved.get("bay_raw"))
    c_code = code_of(current.zone, current.bay_raw) if current.bay_raw else current.landmark
    same_bay = current.bay is not None and saved.get("bay") is not None and int(current.bay) == int(saved["bay"])
    same_zone = (not current.zone or not saved.get("zone") or current.zone == saved["zone"])
    floor_known = current.floor and saved.get("floor")
    same_floor = (not floor_known) or current.floor == saved["floor"]
    if same_bay and same_zone and same_floor:
        return True, f"Yes. This is {c_code}, your saved parking location."
    if same_bay and same_zone and not same_floor:
        return False, (f"This is {c_code} on {floor_spoken(current.floor)}. Your saved parking location is "
                       f"{s_code} on {floor_spoken(saved['floor'])}.")
    return False, f"This is {c_code}. Your saved parking location is {s_code}."
