"""Detector comparison: COCO val2017 subset mAP (pycocotools), detection recall on our own object samples
(exact ground-truth boxes recomputed from the deterministic sample generator), and downstream object-memory accuracy
with MobileNetV3-small embeddings on each detector's crops.

    venv/bin/python -m b_recall.benchmarks.detectors [--only coco samples] [--models yolov8n yolo26n ...] [--n 500]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from b_recall.benchmarks.common import REPO_ROOT, RAW, ObjectModels, S, gt, save
from b_recall.vision.detector import DETECTORS, iou, make_detector

COCO_DIR = REPO_ROOT / "data_cache" / "coco"
PARQUET = COCO_DIR / "val0.parquet"   # huggingface.co/datasets/detection-datasets/coco, data/val-00000-of-00002-*.parquet
ALL = ["yolov8n", "yolo11n", "yolo26n", "yolo26s", "dfine-n", "rtdetrv2-s", "rtdetr-l"]


# ------------------------------------------------------------------------------------------------ COCO
def coco_prepare(n=500):
    """First n images (by image_id) of the val shard -> jpgs + COCO-format GT json (categories 0..79)."""
    out = COCO_DIR / f"val{n}"
    gtp = COCO_DIR / f"val{n}_gt.json"
    if gtp.exists():
        return out, gtp
    import pyarrow.parquet as pq

    t = pq.read_table(PARQUET).to_pylist()
    t = sorted(t, key=lambda r: r["image_id"])[:n]
    out.mkdir(parents=True, exist_ok=True)
    names = make_detector(S, name="yolov8n").names
    images, anns = [], []
    for r in t:
        fn = f"{r['image_id']:012d}.jpg"
        (out / fn).write_bytes(r["image"]["bytes"])
        images.append({"id": r["image_id"], "file_name": fn, "width": r["width"], "height": r["height"]})
        o = r["objects"]
        for bid, c, b, a in zip(o["bbox_id"], o["category"], o["bbox"], o["area"]):
            anns.append({"id": bid, "image_id": r["image_id"], "category_id": int(c), "iscrowd": 0, "area": float(a),
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    gtj = {"images": images, "annotations": anns, "categories": [{"id": i, "name": names[i]} for i in range(80)],
           "info": {"source": "COCO val2017 via huggingface detection-datasets/coco (val shard 0), first %d image ids" % n}}
    gtp.write_text(json.dumps(gtj))
    return out, gtp


def coco_eval(name, n=500, threads=4):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib

    img_dir, gtp = coco_prepare(n)
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(gtp))
    det = make_detector(S, threads=threads, name=name, conf=0.001, iou_thr=0.7, max_det=300)   # standard COCO-eval settings
    res, ts = [], []
    for im in cg.dataset["images"]:
        img = cv2.imread(str(img_dir / im["file_name"]))
        t0 = time.perf_counter()
        ds = det.detect(img)
        ts.append((time.perf_counter() - t0) * 1e3)
        for d in ds:
            x1, y1, x2, y2 = d.box
            res.append({"image_id": im["id"], "category_id": d.class_id, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d.score})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cd = cg.loadRes(res) if res else None
        E = COCOeval(cg, cd, "bbox")
        E.evaluate(); E.accumulate(); E.summarize()
    st = E.stats
    return {"images": len(cg.dataset["images"]), "annotations": len(cg.dataset["annotations"]), "mAP50_95": st[0], "mAP50": st[1],
            "mAP75": st[2], "mAP_small": st[3], "mAP_medium": st[4], "mAP_large": st[5], "AR100": st[8],
            "detect_ms_mean_incl_pre_post": float(np.mean(ts)), "threads": threads, "summary": buf.getvalue()}


# ------------------------------------------------------------------------------------------------ own samples
def _gen():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import generate_samples as G   # deterministic geometry (coil mask, paste) of the sample generator
    return G


def _box(G, obj, angle, cx_rel, h, place, W=1280, H=720):
    m = G.coil_mask(G.coil(obj, angle))
    ys, xs = np.where(m > 128)
    oh, ow = ys.max() + 1 - ys.min(), xs.max() + 1 - xs.min()
    w = max(2, int(ow * (h / oh)))
    base_y = int(H * (0.78 if place == "kitchen shelf" else 0.86))
    x, y = int(cx_rel * W - w / 2), int(base_y - h)
    return [max(0, x), max(0, y), min(W, x + w), min(H, y + int(h))]


def sample_boxes():
    """Exact GT boxes for every synthetic object image (single-object galleries/queries + story scenes)."""
    G = _gen()
    g = gt()["objects"]
    out = []
    conds = {"viewpoint": 340, "distance_far": 170, "distance_near": 470, "lighting_dark": 330, "lighting_bright": 330}
    for split in ("test", "cal"):
        for o, ps in g[f"{split}_gallery"].items():
            for p in ps:
                a = int(Path(p).stem.split("_")[1])
                out.append({"path": p, "split": split, "condition": "gallery", "boxes": [_box(G, int(o), a, 0.5, 340, "study desk")]})
        for q in g[f"{split}_queries"]:
            i = G.QUERY_ANGLES.index(q["angle"])
            h = 300 if (i % 6) == 5 else conds[q["condition"]]
            place = "kitchen shelf" if i % 2 else "counter"
            out.append({"path": q["path"], "split": split, "condition": q["condition"], "boxes": [_box(G, q["coil_id"], q["angle"], 0.5, h, place)]})
    st = g["story"]
    for p, a in zip(st["register"], G.REG_ANGLES):
        out.append({"path": p, "split": "story", "condition": "story", "boxes": [_box(G, 13, a, 0.5, 360, "study desk")]})
    out.append({"path": st["scan_shelf"], "split": "story", "condition": "story_multi",
                "boxes": [_box(G, 64, 20, 0.22, 300, "kitchen shelf"), _box(G, 13, 60, 0.52, 320, "kitchen shelf"), _box(G, 43, 45, 0.80, 220, "kitchen shelf")]})
    out.append({"path": st["is_this"], "split": "story", "condition": "story", "boxes": [_box(G, 13, 300, 0.5, 380, "kitchen shelf")]})
    return out


def eval_samples(name, threads=4, boxes=None):
    from b_recall.benchmarks.calibrate import build, sweep
    from b_recall.benchmarks.evaluate import _metrics
    from b_recall.skills import object_memory as om

    boxes = boxes or sample_boxes()
    det = make_detector(S, threads=threads, name=name)
    ignore = set(S.get("detector.ignore_classes"))
    rows = []
    for it in boxes:
        img = cv2.imread(str(REPO_ROOT / it["path"]))
        ds = det.detect(img)
        t, how = om.select_target(ds, "", img.shape, ignore)
        for b in it["boxes"]:
            best = max((iou(d.box, b) for d in ds), default=0.0)
            rows.append({"path": it["path"], "condition": it["condition"], "split": it["split"], "best_iou": round(best, 3),
                         "found": best >= 0.5, "n_dets": len(ds)})
        if len(it["boxes"]) == 1:
            rows[-1]["target_iou"] = round(iou(t.box, it["boxes"][0]), 3) if t is not None else 0.0
            rows[-1]["target_ok"] = rows[-1]["target_iou"] >= 0.5
    rec = lambda rs: {"n": len(rs), "recall_iou50": float(np.mean([r["found"] for r in rs])) if rs else None,
                      "target_iou50": float(np.mean([r["target_ok"] for r in rs if "target_ok" in r])) if any("target_ok" in r for r in rs) else None,
                      "mean_best_iou": float(np.mean([r["best_iou"] for r in rs])) if rs else None}
    out = {"all": rec(rows), "by_condition": {c: rec([r for r in rows if r["condition"] == c]) for c in sorted({r["condition"] for r in rows})}}
    # downstream object memory with MobileNetV3-small embeddings on this detector's crops
    g = gt()["objects"]
    models = ObjectModels(threads, "mobilenet_v3_small", detector=name)
    gy, qy = build(models, g["test_gallery"], g["test_queries"], "yolo")
    cal = S.calibration()["object_matching"]
    fixed = {"min_similarity": cal["min_similarity"], "margin": cal["margin"], "source": "YOLOv8n-calibrated (calibration.json)"}
    gc, qc = build(models, g["cal_gallery"], g["cal_queries"], "yolo")
    srows = sweep(gc, qc, np.round(np.arange(0.40, 0.951, 0.01), 3), [0.0, 0.02, 0.04, 0.06, 0.08, 0.10])
    b = min(srows, key=lambda r: (r["balanced_error"], -r["min_similarity"]))
    recal = {"min_similarity": b["min_similarity"], "margin": b["margin"], "source": "recalibrated on calibration split for this detector"}
    ds_ = {}
    for key, th in (("fixed_thresholds", fixed), ("recalibrated", recal)):
        ds_[key] = {"thresholds": th, "test_yolo_3refs": _metrics(gy, qy, th["min_similarity"], th["margin"], 3),
                    "distance_far": _metrics(gy, [q for q in qy if q["condition"] == "distance_far"], th["min_similarity"], th["margin"], 3)}
    ds_["crop_methods_used"] = dict(__import__("collections").Counter(q["how"].split("(")[0] for q in qy))
    return {"detection_recall_own_samples": out, "downstream_object_memory": ds_, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["coco", "samples"])
    ap.add_argument("--models", nargs="*", default=ALL)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="eval_detectors.json")
    a = ap.parse_args()
    p = RAW / a.out
    res = json.loads(p.read_text()) if p.exists() else {}
    boxes = sample_boxes() if "samples" in a.only else None
    for m in a.models:
        if not (S.models_dir / DETECTORS[m][0]).exists():
            res[m] = {"error": "weights missing"}
            continue
        r = res.get(m, {})
        if "coco" in a.only:
            r["coco"] = coco_eval(m, a.n, a.threads)
            print(m, "COCO mAP50-95 %.3f mAP50 %.3f" % (r["coco"]["mAP50_95"], r["coco"]["mAP50"]), flush=True)
        if "samples" in a.only:
            r.update(eval_samples(m, a.threads, boxes))
            d = r["downstream_object_memory"]
            print(m, "recall", r["detection_recall_own_samples"]["all"], "| fixed", d["fixed_thresholds"]["test_yolo_3refs"]["overall_accuracy"],
                  "| recal", d["recalibrated"]["thresholds"], d["recalibrated"]["test_yolo_3refs"]["overall_accuracy"], flush=True)
        res[m] = r
        save(a.out, res)


if __name__ == "__main__":
    main()
