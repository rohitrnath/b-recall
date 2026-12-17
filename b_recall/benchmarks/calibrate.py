"""Threshold calibration on the CALIBRATION split only (objects disjoint from the test split)."""
from __future__ import annotations

import json

import numpy as np

from b_recall.benchmarks.common import ObjectModels, cal_key, gt, owner_scores, save, suffix, S
from b_recall.skills.object_memory import decide


def sweep(gallery, queries, thrs, margins, n_refs=3):
    rows = []
    scored = [(owner_scores(gallery, q["vec"], n_refs), q["truth"]) for q in queries]
    for t in thrs:
        for m in margins:
            tp = fa = fr = wrong = 0
            nk = sum(1 for _, tr in scored if tr is not None)
            nu = len(scored) - nk
            for sc, tr in scored:
                d = decide(sc, t, m)
                if tr is None:
                    fa += d.status == "match"
                else:
                    if d.status == "match" and d.object_id == tr:
                        tp += 1
                    else:
                        fr += 1
                        wrong += d.status == "match"
            far, frr = fa / max(nu, 1), fr / max(nk, 1)
            rows.append({"min_similarity": round(float(t), 3), "margin": round(float(m), 3), "known": nk, "unknown": nu,
                         "correct_accept": tp, "false_accept": fa, "false_reject_or_wrong": fr, "wrong_identity": wrong,
                         "FAR": far, "FRR": frr, "balanced_error": (far + frr) / 2,
                         "accuracy": (tp + (nu - fa)) / max(len(scored), 1)})
    return rows


def build(models, split_gallery, split_queries, mode="yolo"):
    gallery = {int(k): [models.vector(p, mode)[0] for p in v] for k, v in split_gallery.items()}
    qs = []
    for q in split_queries:
        v, how = models.vector(q["path"], mode)
        qs.append({**q, "vec": v, "how": how})
    return gallery, qs


def calibrate(threads=4, encoder="mobilenet_v3_small"):
    g = gt()["objects"]
    models = ObjectModels(threads, encoder)
    gallery, qs = build(models, g["cal_gallery"], g["cal_queries"])
    thrs = np.round(np.arange(0.40, 0.951, 0.01), 3)
    margins = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]
    rows = sweep(gallery, qs, thrs, margins)
    best = min(rows, key=lambda r: (r["balanced_error"], -r["min_similarity"]))
    entry = {"min_similarity": best["min_similarity"], "margin": best["margin"],
             "criterion": "min balanced error (FAR+FRR)/2 on calibration split",
             "calibration_split": {"gallery_objects": len(gallery), "queries": len(qs),
                                   "known_queries": best["known"], "unknown_queries": best["unknown"]},
             "at_selected": {k: best[k] for k in ("FAR", "FRR", "accuracy", "balanced_error")},
             "encoder": models.emb.encoder_id, "crop": "yolo object_crop + centre fallback"}
    p = S.path("paths.calibration")
    cal = json.loads(p.read_text()) if p.exists() else {}
    cal[cal_key(encoder)] = entry
    cal["_note"] = "Selected on calibration objects only; validated separately on the test split by 'python -m b_recall evaluate'."
    p.write_text(json.dumps(cal, indent=1))
    save(f"calibration_sweep{suffix(encoder)}.json", rows)
    print(json.dumps(entry, indent=1))
    return 0
