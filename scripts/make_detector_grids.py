"""Side-by-side detection overlays: every detector on the same sample, one grid per sample.

    venv/bin/python scripts/make_detector_grids.py
Output: reports/visual_eval/detectors/{img,thumb}/, index.html, contact_sheet.png (gitignored with reports/visual_eval)
and 6 grids copied to reports/detector_preview/ (committed, JPEG, < 2 MB each).
Boxes: detections with score >= 0.25 (operating threshold) in orange, the box the pipeline selects as the target in
blue, and the exact ground-truth object box (from the deterministic sample generator) in green where available.
"""
from __future__ import annotations

import html
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b_recall.benchmarks.common import S, gt  # noqa: E402
from b_recall.benchmarks.detectors import ALL, sample_boxes  # noqa: E402
from b_recall.skills import object_memory as om  # noqa: E402
from b_recall.vision.detector import iou, make_detector  # noqa: E402

OUT = ROOT / "reports" / "visual_eval" / "detectors"
PREV = ROOT / "reports" / "detector_preview"
TW = 640


def put(img, t, org, s=0.6, c=(255, 255, 255), th=1):
    cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, s, c, th, cv2.LINE_AA)


def tile(img, name, dets, ms, gtb, target):
    im = img.copy()
    for b in gtb:
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 220, 0), 3)
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 165, 255), 2)
        put(im, f"{d.label} {d.score:.2f}", (x1 + 2, max(18, y1 - 6)), 0.65, (0, 200, 255), 2)
    if target is not None:
        x1, y1, x2, y2 = map(int, target.box)
        cv2.rectangle(im, (x1, y1), (x2, y2), (255, 120, 0), 2)
    s = TW / im.shape[1]
    im = cv2.resize(im, (TW, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ious = [max((iou(d.box, b) for d in dets), default=0.0) for b in gtb]
    ok = all(v >= 0.5 for v in ious) if gtb else None
    bar = np.full((34, TW, 3), 30, np.uint8)
    col = (80, 200, 80) if ok else ((60, 60, 230) if ok is False else (220, 220, 220))
    txt = f"{name}: {len(dets)} det, {ms:.0f} ms" + (f", GT IoU {' / '.join(f'{v:.2f}' for v in ious)}" if gtb else "")
    put(bar, txt, (8, 24), 0.62, col, 2)
    return np.vstack([bar, im]), ok


def pick():
    rows = json.loads((ROOT / "reports/raw/eval_detectors_samples.json").read_text())
    found = {}
    for m in ALL:
        for r in rows[m]["rows"]:
            found.setdefault(r["path"], {})[m] = found.get(r["path"], {}).get(m, True) and r["found"]
    boxes = {b["path"]: b for b in sample_boxes()}
    paths = [p for p in found if p.startswith("samples/objects/queries_test/queries")]
    miss8 = [p for p in paths if not found[p]["yolov8n"]][:8]
    far = [p for p in paths if "distance_far" in p and p not in miss8][:4]
    misc = [p for p in paths if p not in miss8 + far and len(set(found[p].values())) > 1][:2]
    st = gt()["objects"]["story"]
    story = [st["scan_shelf"], st["is_this"], st["register"][0], st["is_this_negative"], st["scan_shelf_without"]]
    real = [r["path"] for r in gt()["objects"]["real"] if r["view"] == "view1"][:1]
    objs = (miss8 + far + misc + story + real)[:20]
    g = gt()
    others = [g["parking"][0]["frames"][0], next(e for e in g["parking"] if "hard_perspective" in e["id"])["frames"][2],
              g["products"][0]["frames"][0], next(e for e in g["products"] if e["id"].endswith("_hard"))["frames"][0]]
    return [(p, boxes.get(p, {}).get("boxes", [])) for p in objs] + [(p, []) for p in others]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "img").mkdir(parents=True)
    (OUT / "thumb").mkdir()
    PREV.mkdir(parents=True, exist_ok=True)
    ignore = set(S.get("detector.ignore_classes"))
    dets = {m: make_detector(S, threads=4, name=m) for m in ALL}
    items = []
    for p, gtb in pick():
        img = cv2.imread(str(ROOT / p))
        tiles, oks = [], {}
        for m, d in dets.items():
            t0 = time.perf_counter()
            ds = d.detect(img)
            ms = (time.perf_counter() - t0) * 1e3
            tgt, _ = om.select_target(ds, "", img.shape, ignore)
            t, ok = tile(img, m, ds, ms, gtb, tgt if gtb else None)
            tiles.append(t); oks[m] = ok
        leg = np.full_like(tiles[0], 24)
        for i, line in enumerate([Path(p).name, "", "orange: detections (score >= 0.25)", "blue: target the pipeline crops",
                                  "green: ground-truth object box" if gtb else "no ground-truth box for this sample",
                                  "latency: full detect() incl. pre/post,", "4 threads, single call (indicative)", "",
                                  "found (IoU>=0.5): " + (", ".join(m for m, v in oks.items() if v) or "-") if gtb else "",
                                  "missed: " + (", ".join(m for m, v in oks.items() if v is False) or "-") if gtb else ""]):
            put(leg, line, (14, 40 + 34 * i), 0.62, (230, 230, 230), 1)
        tiles.append(leg)
        H = max(t.shape[0] for t in tiles)
        tiles = [np.vstack([t, np.full((H - t.shape[0], TW, 3), 24, np.uint8)]) for t in tiles]
        grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
        fn = Path(p).stem + ".jpg"
        cv2.imwrite(str(OUT / "img" / fn), grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
        cv2.imwrite(str(OUT / "thumb" / fn), cv2.resize(grid, (480, int(grid.shape[0] * 480 / grid.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 70])
        miss = [m for m, v in oks.items() if v is False]
        items.append({"file": fn, "path": p, "missed": miss, "has_gt": bool(gtb)})
        print(fn, "missed:", miss)
    cells = "".join(f'<a href="img/{i["file"]}" style="display:block;border:2px solid {"#d22" if i["missed"] else "#2a2" if i["has_gt"] else "#888"};margin:4px">'
                    f'<img loading="lazy" src="thumb/{i["file"]}" style="width:100%"><div>{html.escape(i["path"])}<br>missed: {html.escape(", ".join(i["missed"]) or "-")}</div></a>'
                    for i in items)
    (OUT / "index.html").write_text(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Detector comparison overlays</title><body style="font-family:system-ui;background:#111;color:#ddd">
<h2>Detectors side by side ({len(items)} samples)</h2><p>{", ".join(ALL)}. See docs/Detector_Comparison.md.</p>
<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr))">{cells}</div></body>""")
    th = [cv2.imread(str(OUT / "thumb" / i["file"])) for i in items]
    h = max(t.shape[0] for t in th)
    th = [np.vstack([t, np.zeros((h - t.shape[0], t.shape[1], 3), np.uint8)]) for t in th]
    rows = [np.hstack(th[i:i + 4] + [np.zeros_like(th[0])] * (4 - len(th[i:i + 4]))) for i in range(0, len(th), 4)]
    cv2.imwrite(str(OUT / "contact_sheet.png"), np.vstack(rows))
    for f in PREV.glob("*.jpg"):
        f.unlink()
    chosen = [i for i in items if i["missed"]][:3] + [i for i in items if "story" in i["path"]][:1] + \
             [i for i in items if "parking" in i["path"]][:1] + [i for i in items if "products" in i["path"]][:1]
    for i in chosen:
        im = cv2.imread(str(OUT / "img" / i["file"]))
        im = cv2.resize(im, (1920, int(im.shape[0] * 1920 / im.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(PREV / i["file"]), im, [cv2.IMWRITE_JPEG_QUALITY, 80])
    (OUT / "summary.json").write_text(json.dumps(items, indent=1))


if __name__ == "__main__":
    main()
