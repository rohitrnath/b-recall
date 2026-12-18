"""Visualisation: annotated frames with detections, OCR boxes and a HUD panel."""
from __future__ import annotations

import cv2
import numpy as np


def _put(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _wrap(text, width=70):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines


def annotate(image, detections=None, ocr_lines=None, target_box=None, matches=None):
    img = image.copy()
    for d in detections or []:
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 255), 2)
        _put(img, f"{d.label} {d.score:.2f}", (x1, max(15, y1 - 6)), 0.55, (0, 200, 255))
    for l in ocr_lines or []:
        pts = np.asarray(l.box, np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (255, 255, 0), 2)
        _put(img, f"{l.text} ({l.confidence:.2f})", (int(l.box[0][0]), int(l.box[0][1]) - 6), 0.6, (255, 255, 0))
    for r in matches or []:
        x1, y1, x2, y2 = map(int, r["box"])
        d = r["decision"]
        col = (0, 255, 0) if d.status == "match" else ((0, 165, 255) if d.status == "ambiguous" else (0, 0, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        _put(img, f"{d.status} cos={d.best:.3f} m={d.margin:.3f} [{r['how']}]", (x1, min(img.shape[0] - 8, y2 + 20)), 0.55, col)
    if target_box is not None:
        x1, y1, x2, y2 = map(int, target_box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    return img


def hud(img, info: dict, width=520):
    """Append a right-hand HUD panel: command, intent, state, similarity, memory, response,
    backend, per-model latency, end-to-end latency, CPU and memory usage."""
    h = img.shape[0]
    panel = np.full((h, width, 3), 25, np.uint8)
    y = 26
    _put(panel, info.get("title", "B Recall  (desktop CPU replay)"), (12, y), 0.65, (0, 255, 255), 2)
    y += 30
    rows = [("Command", info.get("transcript", "")), ("Intent", info.get("intent", "")),
            ("Agent state", info.get("state", "")), ("Models", ", ".join(info.get("models", [])) or "none (DB only)"),
            ("Backend", info.get("backend", "")), ("Similarity", info.get("similarity", "-")),
            ("Memory", info.get("memory", "-"))]
    for k, v in rows:
        for i, line in enumerate(_wrap(f"{k}: {v}", 52)):
            _put(panel, line, (12, y), 0.5, (200, 255, 200) if i == 0 else (180, 220, 180))
            y += 20
    y += 6
    _put(panel, "Response:", (12, y), 0.55, (255, 220, 120)); y += 22
    for line in _wrap(info.get("response", ""), 50)[:8]:
        _put(panel, line, (12, y), 0.5, (255, 240, 200)); y += 20
    y += 8
    _put(panel, "Latency (ms):", (12, y), 0.55, (255, 180, 180)); y += 22
    for k, v in list(info.get("stages", {}).items())[:12]:
        _put(panel, f"{k:<24s}{v:8.1f}", (12, y), 0.45, (230, 200, 200)); y += 18
    _put(panel, f"{info.get('latency_label', 'end-to-end (to first audio)')}: {info.get('e2e', 0):.0f} ms", (12, y + 6), 0.5, (255, 120, 120)); y += 28
    _put(panel, f"CPU {info.get('cpu', 0):.0f}%  RSS {info.get('rss', 0):.0f} MB", (12, y), 0.5, (200, 200, 255))
    if img.shape[0] != h:
        img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
    return np.hstack([img, panel])
