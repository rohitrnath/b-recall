"""OCR line grouping and context-sensitive character correction."""
from __future__ import annotations

import re
from dataclasses import dataclass

TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "|": "1", "!": "1", "S": "5", "B": "8", "Z": "2", "G": "6", "T": "7"}
TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G", "4": "A", "7": "T"}


@dataclass
class Row:
    text: str
    conf: float
    height: float
    cx: float
    cy: float


def group_rows(lines) -> list[Row]:
    """Merge word boxes on the same visual line (y-centre within 0.5 x height)."""
    items = sorted(lines, key=lambda l: l.center[1])
    rows: list[list] = []
    for l in items:
        for r in rows:
            ref = r[0]
            if abs(l.center[1] - ref.center[1]) < 0.5 * max(ref.height, l.height):
                r.append(l)
                break
        else:
            rows.append([l])
    out = []
    for r in rows:
        r.sort(key=lambda l: l.center[0])
        text = " ".join(l.text for l in r)
        conf = sum(l.confidence for l in r) / len(r)
        h = max(l.height for l in r)
        cx = sum(l.center[0] for l in r) / len(r)
        cy = sum(l.center[1] for l in r) / len(r)
        out.append(Row(text, conf, h, cx, cy))
    return out


def normalize_text(s: str) -> str:
    s = s.upper()
    s = re.sub(r"[\u2010-\u2015\u2212_~]", "-", s)
    s = s.replace("\u2116", "NO")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def to_digits(tok: str) -> tuple[str, bool]:
    """Numeric-context correction: O->0, I->1, S->5, B->8 ... Returns (value, was_corrected)."""
    out, changed = [], False
    for ch in tok:
        if ch.isdigit():
            out.append(ch)
        elif ch in TO_DIGIT:
            out.append(TO_DIGIT[ch]); changed = True
        else:
            return "", True
    return "".join(out), changed


def to_letter(tok: str) -> tuple[str, bool]:
    if len(tok) == 1 and tok.isalpha():
        return tok, False
    if len(tok) == 1 and tok in TO_LETTER:
        return TO_LETTER[tok], True
    return "", True
