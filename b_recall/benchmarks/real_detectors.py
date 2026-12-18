"""Paired real-photo evaluation for the live detector. Inference uses only local files."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np

from b_recall.config import REPO_ROOT, load_settings
from b_recall.setup_models import fetch, sha256
from b_recall.skills.object_memory import select_target
from b_recall.vision.detector import Detection, coco80, iou, make_detector

MODELS = ("yolov8n", "yolox-nano", "yolox-tiny", "yolox-s")
TARGETS = ("bottle", "cup", "cell phone", "laptop", "keyboard", "mouse", "remote", "backpack", "handbag", "suitcase")
COCO = REPO_ROOT / "data_cache/coco"
REAL = REPO_ROOT / "samples/objects/real"
REV = "cf0b22332314a937e9dc8a1957b21725430bb41d"
SHARDS = [
    ("val-00000-of-00002-c4f2e391ee4aba11", "dc7a465827eab75e825eb38c9993e6b04fcf918fc2f034504d5760aedfa71d7c"),
    ("val-00001-of-00002-7af5414a3b178949", "fa7fcf60b688c5555b92778ca9654da9400c72d1612b09f3a094a18266e8d859"),
]


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(out, download=False):
    import pyarrow.parquet as pq

    rows = {}
    shards = []
    for j, (filename, digest) in enumerate(SHARDS):
        path = COCO / f"val{j}.parquet"
        if download:
            fetch({"name": filename, "file": path.name, "sha256": digest,
                   "url": f"https://huggingface.co/datasets/detection-datasets/coco/resolve/{REV}/data/{filename}.parquet"}, COCO)
        if not path.exists() or sha256(path) != digest:
            raise ValueError(f"Missing or incorrect {path}. Run prepare --fetch.")
        shard = pq.ParquetFile(path)
        shards.append(shard)
        for row in shard.read(columns=["image_id", "width", "height", "objects"]).to_pylist():
            o = row.pop("objects")
            # This mirror drops iscrowd. Exclude entire scenes with COCO's long group IDs.
            if any(bid >= 10**11 for bid in o["bbox_id"]):
                continue
            row["gt"] = list(zip(o["category"], o["bbox"], o["area"]))
            rows[row["image_id"]] = row
    names = coco80()
    rng = random.Random(42)
    selected = {}
    for i in rng.sample(sorted(rows), 300):
        selected[i] = dict(rows[i], group="random")
    for label in TARGETS:
        candidates = [i for i in sorted(rows) if i not in selected and
                      any(names[c] == label for c, _, _ in rows[i]["gt"])]
        for i in rng.sample(candidates, 30):
            selected[i] = dict(rows[i], group=label)
    dest = out / "photos"
    dest.mkdir(exist_ok=True, parents=True)
    for shard in shards:
        for batch in shard.iter_batches(batch_size=32, columns=["image_id", "image"]):
            for row in batch.to_pylist():
                i = row["image_id"]
                if i in selected:
                    (dest / f"{i:012d}.jpg").write_bytes(row["image"]["bytes"])
    write(out / "cases.json", list(selected.values()))


def paths(out):
    cases = json.loads((out / "cases.json").read_text())
    return [out / "photos" / f"{r['image_id']:012d}.jpg" for r in cases] + sorted(REAL.glob("*.jpg"))


def predict(job):
    out, name, index, group = job
    cv2.setNumThreads(1)
    det = make_detector(load_settings(), name=name, threads=1, conf=.10)
    result = out / f"{name}-{index}.jsonl"
    with result.open("w") as log:
        for path in group:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot read {path}")
            boxes = det.detect(image)
            print(json.dumps([path.name, [asdict(d) for d in boxes]]), file=log, flush=True)
    return result


def infer(out, workers):
    photos = paths(out)
    # Small independent batches. Accuracy runs are intentionally separate from timing runs.
    jobs = [(out, name, k, photos[k::12]) for name in reversed(MODELS) for k in range(12)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path in pool.map(predict, jobs):
            print(path.name, flush=True)
    for name in MODELS:
        results = {}
        for k in range(12):
            f = out / f"{name}-{k}.jsonl"
            results.update(json.loads(line) for line in f.read_text().splitlines())
            f.unlink()
        assert len(results) == len(photos)
        write(out / f"{name}.json", results)


def match(gt, detections):
    """Greedy by score, one-to-one same-class box matching at IoU >= 0.50."""
    used = set()
    for d in sorted(detections, key=lambda d: -d.score):
        overlap, j = max(((iou(box, d.box), j) for j, (c, box, _) in enumerate(gt)
                          if c == d.class_id and j not in used), default=(0., -1))
        if overlap >= .5:
            used.add(j)
    return used


def measure(case, detections, ignore):
    gt = case["gt"]
    hit = match(gt, detections)
    small = {i for i, (_, _, a) in enumerate(gt) if a < 32**2}
    row = dict(image=case["image_id"], target=case["group"], boxes=len(gt), tp=len(hit),
               fp=len(detections) - len(hit), fn=len(gt) - len(hit), small=len(small),
               small_tp=len(small & hit), empty=int(not detections))
    label = case["group"]
    if label != "random":
        target, _ = select_target(detections, label, (case["height"], case["width"]), ignore)
        expected = [box for c, box, _ in gt if coco80()[c] == label]
        assert expected
        # Correct class AND overlap. A centre crop when nothing matches gets no detector credit.
        selected = target and target.label == label and max(iou(target.box, b) for b in expected) >= .5
        row["selected"] = int(bool(selected))
        row["present"] = int(any(d.label == label for d in detections))
    return row


def summarize(rows):
    def total(key):
        return sum(row[key] for row in rows)

    tp, fp, fn = total("tp"), total("fp"), total("fn")
    return dict(images=len(rows), gt=total("boxes"), tp=tp, fp=fp, fn=fn,
                precision=round(tp / max(tp + fp, 1), 5), recall=round(tp / max(tp + fn, 1), 5),
                f1=round(2 * tp / max(2 * tp + fp + fn, 1), 5),
                small_recall=round(total("small_tp") / max(1, total("small")), 5),
                small_gt=total("small"), empty=total("empty"),
                selected=sum(r.get("selected", 0) for r in rows),
                target_queries=sum("selected" in r for r in rows))


def timing(out, threads=4):
    """Sequential, warm CPU timings over the same images, excluding file decode and model load."""
    cv2.setNumThreads(1)
    sample = [cv2.imread(str(p)) for p in random.Random(21).sample(paths(out)[:600], 55)]
    results = {}
    for name in MODELS:
        d = make_detector(load_settings(), threads=threads, name=name, conf=.25)
        ms = []
        for image in sample:
            t0 = time.perf_counter_ns()
            d.detect(image)
            ms.append((time.perf_counter_ns() - t0) / 1e6)
        del d
        times = ms[5:]
        results[name] = dict(threads=threads, warmup=5, frames=len(times),
                             p50_ms=round(float(np.median(times)), 2),
                             p95_ms=round(float(np.percentile(times, 95)), 2),
                             samples_ms=[round(n, 2) for n in times])
        write(out / "timing.json", results)
        print(name, results[name]["p50_ms"], flush=True)


def evaluate(out):
    cases = json.loads((out / "cases.json").read_text())
    ignore = set(load_settings().get("detector.ignore_classes"))
    base = {}
    records, summary = [], {}
    reference_precision = None
    for name in MODELS:
        raw = json.loads((out / f"{name}.json").read_text())
        pred = {k: [Detection(**d) for d in v] for k, v in raw.items()}

        def score(index, cutoff):
            case = cases[index]
            key = f"{case['image_id']:012d}.jpg"
            return measure(case, [d for d in pred[key] if d.score >= cutoff], ignore)

        rows = [score(i, .25) for i in range(len(cases))]
        if not base:
            base = {r["image"]: r["selected"] for r in rows if "selected" in r}
        target = [r for r in rows if "selected" in r]
        wins = [r["image"] for r in target if r["selected"] > base[r["image"]]]
        losses = [r["image"] for r in target if r["selected"] < base[r["image"]]]
        # Groups are contiguous, randomly ordered within group and divisible by three.
        cal = [i for i in range(len(cases)) if i % 3 == 0]
        test = [i for i in range(len(cases)) if i % 3 != 0]
        sweep = {c: summarize([score(i, c) for i in cal]) for c in
                 (.10, .15, .20, .25, .30, .35, .40, .45, .50)}
        best = max(sweep, key=lambda c: sweep[c]["f1"])
        if reference_precision is None:
            reference_precision = sweep[.25]["precision"]
        matched = min((c for c in sweep if sweep[c]["precision"] >= reference_precision), default=None)
        # Wikimedia file labels indicate the primary subject only. They are not exhaustively boxed.
        real = {}
        for p in sorted(REAL.glob("*.jpg")):
            noun = p.name.split("_")[0]
            expected = {"phone": "cell phone", "mug": "cup", "wallet": None}.get(noun, noun)
            found = [d.label for d in pred[p.name] if d.score >= .25]
            real[p.name] = dict(expected=expected, found=found, hit=expected in found if expected else None)
        summary[name] = dict(all=summarize(rows), random=summarize(rows[:300]), focused=summarize(target),
                             selected_by_class={k: sum(r["selected"] for r in target if r["target"] == k)
                                                for k in TARGETS}, gained_ids=wins, lost_ids=losses,
                             calibration=sweep, chosen_threshold=best, precision_threshold=matched,
                             test_precision_target=(summarize([score(i, matched) for i in test]) if matched else None),
                             test_default=summarize([rows[i] for i in test]),
                             test_calibrated=summarize([score(i, best) for i in test]), wikimedia=real)
        for i, r in enumerate(rows):
            records.append(dict(model=name, split="test" if i % 3 else "calibration", **r))
    write(out / "metrics.json", summary)
    review(out, cases, summary)
    with (out / "cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[-1]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def replay(out, profiles=(("yolov8n", .25), ("yolox-s", .25), ("yolox-s", .30), ("yolox-s", .35)),
           filename="registration.csv"):
    """Run real registration commands on isolated, single-frame views. Never confirm the proposals."""
    from contextlib import closing
    from tempfile import TemporaryDirectory
    from b_recall.agent.orchestrator import Orchestrator
    from b_recall.vision.camera import ReplayCamera

    cv2.setNumThreads(1)
    cases = json.loads((out / "cases.json").read_text())
    records = []
    for name, cutoff in profiles:
        cfg = load_settings({"detector": {"type": name, "conf_threshold": cutoff},
                             "agent": {"live": True}, "photos": {"pipeline": "lightweight", "use_vlm": True}})
        cam = ReplayCamera()
        with TemporaryDirectory() as tmp, closing(Orchestrator(cfg, Path(tmp) / "test.db", cam,
                                                             threads=4, tts=False)) as a:
            for case in cases:
                label = case["group"]
                if label == "random":
                    continue
                cam.set_view([out / "photos" / f"{case['image_id']:012d}.jpg"])
                query = f"Remember my {label}"
                turn = a.handle_text(query, speak=False)
                assert turn.intent == "register_object", (turn.intent, query)
                method = turn.extra.get("crop_method", [turn.extra.get("clarification_reason", "other")])[0]
                overlap = 0.
                if method == "detector:class_match":
                    box = a.tools.last_visual["frames"][0][2]
                    overlap = max(iou(box, b) for c, b, _ in case["gt"] if coco80()[c] == label)
                records.append(dict(model=name, threshold=cutoff, image=case["image_id"], query=query,
                                    method=method, correct=int(overlap >= .50), response=turn.response))
                if turn.state["pending"]:
                    a.handle_text("no", speak=False)
                if len(records) % 50 == 0:
                    print(name, cutoff, len(records), flush=True)
        with (out / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)


def review(out, cases, summary):
    """Local side-by-side review of all paired differences, without redistributing the photographs."""
    models = ["yolov8n", "yolox-s"]
    raw = {m: json.loads((out / f"{m}.json").read_text()) for m in models}
    s = summary["yolox-s"]
    html = ["""<!doctype html><html lang="en"><meta charset="utf-8"><title>B Recall • Detector review</title>
<style>body{background:#101826;color:#ebf0fa;font:16px system-ui;max-width:1440px;margin:3% auto;padding:0 2%}
section{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}article{margin:36px 0}
svg{width:100%;margin-top:10px}h1{color:#67e3c0}a{color:#93c4ff}p{max-width:80ch;line-height:1.6}</style>
<h1>B Recall • Named object selection</h1>
<p>Each row shows the dataset's boxes for the requested class and the single box selected by each detector.
Green means a class match with IoU of at least 0.50. Orange marks a wrong class or a poorly aligned box.
A missing box means no detection was selected. The score threshold is 0.25 for both detectors.</p>
<a href="#gain">YOLOX-S gains</a> · <a href="#loss">YOLOX-S losses</a>"""]
    ignore = set(load_settings().get("detector.ignore_classes"))
    index = {case["image_id"]: case for case in cases}
    for section, ids in [("gain", s["gained_ids"]), ("loss", s["lost_ids"])]:
        title = "losses" if section == "loss" else "gains"
        html.append(f'<h2 id="{section}">YOLOX-S {title} ({len(ids)})</h2>')
        for i in ids:
            case = index[i]
            key, label = f"{i:012d}.jpg", case["group"]
            w, h = case["width"], case["height"]
            expected = [box for c, box, _ in case["gt"] if coco80()[c] == label]
            html.append(f'<article><h3>{label.title()} · COCO {i}</h3><section>')
            panes = [("Ground truth", expected, "#8ed4ff")]
            for model in models:
                detections = [Detection(**r) for r in raw[model][key] if r["score"] >= .25]
                d, _ = select_target(detections, label, (h, w), ignore)
                hit = d and d.label == label and max(iou(d.box, b) for b in expected) >= .5
                descr = f"{d.label} {d.score:.2f}" if d else "no selection"
                panes.append((f"{model} · {descr}", [d.box] if d else [], "#39ff96" if hit else "#ff913e"))
            for title, boxes, color in panes:
                html.append(f'<div>{title}<svg viewBox="0 0 {w} {h}"><image href="photos/{key}" width="{w}" height="{h}"/>')
                for x, y, x2, y2 in boxes:
                    html.append(f'<rect x="{x}" y="{y}" width="{x2-x}" height="{y2-y}" '
                                f'stroke="{color}" stroke-width="4" fill="none"/>')
                html.append('</svg></div>')
            html.append('</section></article>')
    (out / "review.html").write_text("\n".join(html) + "</html>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer", "evaluate", "timing", "replay"))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/real_detectors")
    parser.add_argument("--fetch", action="store_true", help="fetch the two validation shards for prepare")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.out, args.fetch)
    elif args.stage == "infer":
        infer(args.out, args.workers)
    elif args.stage == "evaluate":
        evaluate(args.out)
    elif args.stage == "replay":
        replay(args.out)
    else:
        timing(args.out, args.threads)


if __name__ == "__main__":
    main()
