"""Visual evaluation of ALL samples: per-sample overlays (command, detections / OCR, parsed fields, response,
ground truth, PASS/FAIL), annotated MP4s, per-category index.html + contact-sheet PNG, and a top-level index.html.

    venv/bin/python scripts/make_visual_eval.py [--only parking objects products videos demos] [--threads 4]

Everything shown is produced by real model inference on this machine (no mocked predictions). Pass/fail for
parking and products uses the same scoring as 'python -m b_recall evaluate'. Output: reports/visual_eval/.
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b_recall.benchmarks.common import ObjectModels, cal_key, gt, owner_scores  # noqa: E402
from b_recall.config import load_settings  # noqa: E402
from b_recall.skills import object_memory as om  # noqa: E402
from b_recall.skills import parking_memory as pm  # noqa: E402
from b_recall.skills import product_memory as prm  # noqa: E402
from b_recall.skills.text_utils import group_rows  # noqa: E402
from b_recall.ui.overlay import _wrap, annotate  # noqa: E402

OUT = ROOT / "reports" / "visual_eval"
S = load_settings()
G = gt()
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, GREY, AMBER = (60, 170, 60), (40, 40, 210), (120, 120, 120), (0, 150, 230)
IMG_W = 960


def put(img, text, org, scale=0.55, color=(235, 235, 235), thick=1):
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def render(image, title, sections, status, sub=None):
    """image (BGR, already annotated) resized to IMG_W, then a text panel BELOW it (phone-friendly).
    sections: list of (label, text or list[str]); status: PASS | FAIL | REF | INFO; sub: optional extra badge list."""
    h, w = image.shape[:2]
    im = cv2.resize(image, (IMG_W, int(h * IMG_W / w)), interpolation=cv2.INTER_AREA)
    lines = []
    for label, val in sections:
        vals = val if isinstance(val, list) else [val]
        first = True
        for v in vals:
            pre = label + ": " if first else "   "
            for ln in _wrap(pre + str(v), 100):
                lines.append((ln, label))
            first = False
    ph = 56 + 22 * len(lines) + 12
    panel = np.full((ph, IMG_W, 3), 28, np.uint8)
    col = {"PASS": GREEN, "FAIL": RED, "REF": GREY, "INFO": AMBER}[status]
    cv2.rectangle(panel, (0, 0), (150, 44), col, -1)
    put(panel, status, (18, 31), 0.9, (255, 255, 255), 2)
    x = 165
    for b, c in (sub or []):
        tw = cv2.getTextSize(b, FONT, 0.55, 1)[0][0] + 20
        cv2.rectangle(panel, (x, 8), (x + tw, 38), {"PASS": GREEN, "FAIL": RED}.get(c, GREY), -1)
        put(panel, b, (x + 10, 29), 0.55, (255, 255, 255), 1)
        x += tw + 8
    put(panel, title, (x + 6, 30), 0.6, (0, 230, 255), 1)
    y = 70
    colors = {"Command (ground truth)": (180, 255, 180), "ASR transcript": (180, 255, 180), "Response": (255, 230, 170),
              "Expected": (200, 200, 255), "Ground truth": (200, 200, 255)}
    for ln, label in lines:
        put(panel, ln, (12, y), 0.52, colors.get(label, (230, 230, 230)))
        y += 22
    if col is not None:
        cv2.rectangle(im, (0, 0), (IMG_W - 1, im.shape[0] - 1), col, 6)
    return np.vstack([im, panel])


class Category:
    def __init__(self, name, title):
        self.name, self.title = name, title
        self.dir = OUT / name
        if self.dir.exists():
            shutil.rmtree(self.dir)
        (self.dir / "img").mkdir(parents=True)
        (self.dir / "thumb").mkdir()
        self.items = []

    def add(self, key, img, status, caption, video=None, extra=None):
        fn = key.replace("/", "__").replace(" ", "_") + ".jpg"
        cv2.imwrite(str(self.dir / "img" / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        th = cv2.resize(img, (300, int(img.shape[0] * 300 / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(self.dir / "thumb" / fn), th, [cv2.IMWRITE_JPEG_QUALITY, 70])
        self.items.append({"key": key, "file": fn, "status": status, "caption": caption, "video": video, **(extra or {})})

    def finish(self, summary_lines):
        order = {"FAIL": 0, "PASS": 1, "INFO": 2, "REF": 3}
        items = sorted(self.items, key=lambda it: (order[it["status"]], it["key"]))
        n = {k: sum(it["status"] == k for it in items) for k in order}
        cells = []
        for it in items:
            link = f"video/{it['video']}" if it.get("video") else f"img/{it['file']}"
            col = {"FAIL": "#d22", "PASS": "#2a2", "REF": "#888", "INFO": "#e90"}[it["status"]]
            cells.append(f'<a class="c" href="{link}" style="border-color:{col}"><img loading="lazy" src="thumb/{it["file"]}">'
                         f'<div><b style="color:{col}">{it["status"]}</b> {html.escape(it["caption"])}</div></a>')
        fails = [it for it in items if it["status"] == "FAIL"]
        fail_list = "".join(f'<li><a href="img/{it["file"]}">{html.escape(it["key"])}</a> — {html.escape(it["caption"])}</li>'
                            for it in fails) or "<li>none</li>"
        page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B Recall visual eval — {html.escape(self.title)}</title><style>
body{{font-family:system-ui,sans-serif;background:#111;color:#ddd;margin:12px}} a{{color:#8cf}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:8px}}
.c{{display:block;border:3px solid;border-radius:6px;background:#1c1c1c;text-decoration:none;color:#ccc;font-size:12px}}
.c img{{width:100%;display:block}} .c div{{padding:4px}}</style></head><body>
<p><a href="../index.html">&larr; all categories</a></p><h2>{html.escape(self.title)}</h2>
<p>{n['FAIL']} FAIL · {n['PASS']} PASS · {n['INFO']} info · {n['REF']} reference images — {len(items)} overlays. Failures first.</p>
<ul>{''.join(f'<li>{html.escape(s)}</li>' for s in summary_lines)}</ul>
<h3>Failures</h3><ul>{fail_list}</ul><p><a href="contact_sheet.png">contact sheet (PNG)</a></p>
<div class="g">{''.join(cells)}</div></body></html>"""
        (self.dir / "index.html").write_text(page)
        self.contact_sheet(items)
        return {"name": self.name, "title": self.title, "n": len(items), **{k.lower(): v for k, v in n.items()},
                "summary": summary_lines, "failures": [it["key"] for it in fails]}

    def contact_sheet(self, items, tile=160, cols=12):
        rows = (len(items) + cols - 1) // cols
        th = int(tile * 1.15)
        sheet = np.full((rows * (th + 18) + 40, cols * tile, 3), 20, np.uint8)
        put(sheet, f"B Recall visual eval - {self.title} ({len(items)} overlays, failures first)", (8, 26), 0.7, (0, 230, 255), 2)
        for i, it in enumerate(items):
            im = cv2.imread(str(self.dir / "thumb" / it["file"]))
            scale = min(tile / im.shape[1], th / im.shape[0])
            im = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)))
            r, c = divmod(i, cols)
            y0, x0 = 40 + r * (th + 18), c * tile
            sheet[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            col = {"FAIL": RED, "PASS": GREEN, "REF": GREY, "INFO": AMBER}[it["status"]]
            cv2.rectangle(sheet, (x0, y0), (x0 + tile - 2, y0 + th + 16), col, 2)
            parts = it["key"].split("/")
            lab = it["status"] + " " + (parts[0] + " " + parts[-1] if len(parts) > 1 else parts[0])
            put(sheet, lab[:25], (x0 + 3, y0 + th + 12), 0.38, (230, 230, 230))
        cv2.imwrite(str(self.dir / "contact_sheet.png"), sheet)


def make_agent(threads):
    from b_recall.agent.orchestrator import Orchestrator
    from b_recall.vision.camera import ReplayCamera

    cam = ReplayCamera([])
    tmp = Path(tempfile.mkdtemp(prefix="brecall_vis_"))
    return Orchestrator(S, tmp / "vis.db", cam, threads=threads, tts=False), cam


def story_wav(key):
    return ROOT / G["audio_story"][key]["path"]


def story_text(key):
    return G["audio_story"][key].get("text") or G["audio_story"][key].get("transcript", key)


def h264(src: Path, dst: Path):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "26", "-movflags", "+faststart", str(dst)], capture_output=True, text=True)
    if r.returncode != 0:
        shutil.copy(src, dst)
        return f"ffmpeg failed ({r.stderr[-200:]}); kept OpenCV mp4v file"
    return "H.264"


# ------------------------------------------------------------------------------------------------ parking
def do_parking(threads):
    cat = Category("parking", "Parking signs (OCR, multi-frame consensus)")
    o, cam = make_agent(threads)
    rows = {r["id"]: r for r in json.loads((ROOT / "reports/raw/eval_parking.json").read_text())["rows"]}
    npass = 0
    for case in G["parking"]:
        frames = [ROOT / p for p in case["frames"]]
        cam.set_view(frames)
        tr = o.handle_audio(story_wav("remember_parking"))
        vis = o.tools.last_visual.get("frames", [])
        o.handle_text("no", speak=False)          # never store anything
        ev = rows[case["id"]]
        ok = ev["multi"]["correct"]
        npass += ok
        t = case["truth"]
        truth = "no readable sign (negative case)" if t.get("expect") != "read" else \
            f"floor {t.get('floor')} zone {t.get('zone')} bay {t.get('bay_raw')}" + (f", landmark {t['landmark']}" if t.get("landmark") else "")
        for i, (image, lines) in enumerate(vis):
            fr = pm.extract_frame(group_rows(lines))
            fok = ev["per_frame_correct"][i] if i < len(ev["per_frame_correct"]) else None
            img = annotate(image, ocr_lines=lines)
            secs = [("Command (ground truth)", story_text("remember_parking")), ("ASR transcript", tr.transcript),
                    ("Intent", tr.intent),
                    ("OCR lines", "; ".join(f"{l.text} ({l.confidence:.2f})" for l in lines) or "(none)"),
                    ("This frame parsed", f"floor={fr.floor} zone={fr.zone} bay={fr.bay_raw} landmark={fr.landmark} "
                                          f"(frame {'correct' if fok else 'wrong'})"),
                    ("Consensus (5 frames)", f"{ev['multi']['pred']}  ambiguous={ev['multi']['ambiguous_flag']}"),
                    ("Response", tr.response), ("Ground truth", truth)]
            key = f"{case['id']}/f{i}"
            cat.add(key, render(img, key, secs, "PASS" if ok else "FAIL",
                                [("frame ok" if fok else "frame wrong", "PASS" if fok else "FAIL")]),
                    "PASS" if ok else "FAIL", f"{case['id']} f{i}: {ev['multi']['pred']}")
    o.close()
    n = len(G["parking"])
    return cat.finish([f"case-level multi-frame consensus: {npass}/{n} cases correct (same scoring as evaluate)",
                       "each of the 5 frames of a case is shown; the badge is the case result, the small badge the single-frame result",
                       "agent run with the real 'remember where I parked' WAV; the confirmation was answered 'no' so nothing was stored"])


# ------------------------------------------------------------------------------------------------ products
def do_products(threads):
    cat = Category("products", "Price labels (OCR, price / MRP / quantity extraction)")
    o, cam = make_agent(threads)
    ocr = o.hub.get("ocr")
    rows = {r["id"]: r for r in json.loads((ROOT / "reports/raw/eval_products.json").read_text())["rows"]}
    npass = 0
    for p in G["products"]:
        frames = [ROOT / f for f in p["frames"]]
        cam.set_view(frames)
        tr = o.handle_audio(story_wav("remember_price"))
        o.handle_text("no", speak=False)
        ev = rows[p["id"]]
        checks = [("price", ev["price_ok"]), ("name", ev["name_ok"]), ("qty", ev["qty_ok"]),
                  ("currency", ev["currency_ok"]), ("MRP", ev["mrp_ok"])]
        ok = all(v is not False for _, v in checks)
        npass += ok
        t = p["truth"]
        truth = (f"expect={t.get('expect')} name={t.get('name')} qty={t.get('qty')}{t.get('unit') or ''} "
                 f"price={t.get('price')} currency={t.get('currency')} MRP={t.get('mrp')}")
        for i, fpath in enumerate(frames):
            image = cv2.imread(str(fpath))
            lines = ocr.run(image)
            rd = prm.extract_product(group_rows(lines))
            secs = [("Command (ground truth)", story_text("remember_price")), ("ASR transcript", tr.transcript),
                    ("Intent", tr.intent),
                    ("OCR lines", "; ".join(f"{l.text} ({l.confidence:.2f})" for l in lines) or "(none)"),
                    ("This frame parsed", f"name={rd.name} qty={rd.quantity_raw} price={rd.price} currency={rd.currency} "
                                          f"MRP={rd.mrp} ambiguous={rd.ambiguous} reasons={rd.reasons}"),
                    ("Field checks (label)", "  ".join(f"{k}:{'ok' if v else ('n/a' if v is None else 'WRONG')}" for k, v in checks)),
                    ("Response", tr.response), ("Ground truth", truth)]
            key = f"{p['id']}/f{i}"
            cat.add(key, render(annotate(image, ocr_lines=lines), key, secs, "PASS" if ok else "FAIL",
                                [(k, "PASS" if v else "FAIL") for k, v in checks if v is not None]),
                    "PASS" if ok else "FAIL", f"{p['id']} f{i}: price {rd.price}")
    o.close()
    return cat.finish([f"label-level: {npass}/{len(G['products'])} labels with every field correct (same scoring as evaluate)",
                       "NOTE: the rupee-sign OCR repair and MRP->INR rule were designed after looking at these labels (tuned on the test set)",
                       "agent run with the real 'remember the price' WAV; answered 'no' so nothing was stored"])


# ------------------------------------------------------------------------------------------------ objects
def do_objects(threads):
    cat = Category("objects", "Object identification — MobileNetV3-small (default) vs TinyCLIP side by side")
    enc = {"mobilenet_v3_small": ObjectModels(threads, "mobilenet_v3_small"), "tinyclip": ObjectModels(threads, "tinyclip")}
    thr = {k: S.calibration()[cal_key(k)] for k in enc}
    det = enc["mobilenet_v3_small"].det
    ignore = set(S.get("detector.ignore_classes"))
    g = G["objects"]
    names = g["names"]
    stats = {k: {"ok": 0, "n": 0} for k in enc}

    def identify(path, gallery_by_enc, truth, label_names, category=""):
        res = {}
        for k, m in enc.items():
            v, how = m.vector(path, "yolo", category)
            d = om.decide(owner_scores(gallery_by_enc[k], v, 3), thr[k]["min_similarity"], thr[k]["margin"])
            ok = (d.status != "match") if truth is None else (d.status == "match" and d.object_id == truth)
            res[k] = (d, ok, how)
        return res

    def say(d, label_names):
        if d.status == "match":
            return f"This looks like your {label_names.get(d.object_id, d.object_id)}."
        if d.status == "ambiguous":
            return "I'm not sure which of your objects this is."
        return "I don't recognise this as one of your objects."

    def panel(path, key, res, truth, label_names, split_note, category=""):
        im = cv2.imread(str(ROOT / path))
        dets = det.detect(im)
        t, how = om.select_target(dets, category, im.shape, ignore)
        img = annotate(im, detections=dets, target_box=t.box if t is not None else None)
        mn, tc = res["mobilenet_v3_small"], res["tinyclip"]

        def line(k, r):
            d, ok, h = r
            m = label_names.get(d.object_id, "-") if d.object_id is not None else "-"
            return (f"{'PASS' if ok else 'FAIL'}  {d.status}  matched={m}  best cos={d.best:.3f}  2nd={d.second:.3f}  "
                    f"thr={thr[k]['min_similarity']}/{thr[k]['margin']}  crop={h}")
        tname = "unknown object (not registered)" if truth is None else label_names.get(truth, truth)
        secs = [("Command (eval protocol)", "Is this one of my registered objects?  (identification among the gallery; no audio for this sample)"),
                ("ASR transcript", "n/a (image-only sample)"),
                ("Detections", "; ".join(f"{d.label} {d.score:.2f}" for d in dets[:8]) or "(none: guided centre crop)"),
                ("MobileNetV3-small", line("mobilenet_v3_small", mn)), ("TinyCLIP ViT-8M", line("tinyclip", tc)),
                ("Response (MobileNet, default)", say(mn[0], label_names)), ("Response (TinyCLIP)", say(tc[0], label_names)),
                ("Ground truth", f"{tname}   [{split_note}]")]
        return render(img, key, secs, "PASS" if mn[1] else "FAIL",
                      [("MobileNet " + ("ok" if mn[1] else "wrong"), "PASS" if mn[1] else "FAIL"),
                       ("TinyCLIP " + ("ok" if tc[1] else "wrong"), "PASS" if tc[1] else "FAIL")])

    for split in ("test", "cal"):
        gal = g[f"{split}_gallery"]
        gallery = {k: {int(o): [m.vector(p, "yolo")[0] for p in ps] for o, ps in gal.items()} for k, m in enc.items()}
        lbl = {int(o): names.get(str(o), f"object {o}") for o in gal}
        for o, ps in gal.items():
            for p in ps:
                im = cv2.imread(str(ROOT / p))
                dets = det.detect(im)
                t, _ = om.select_target(dets, "", im.shape, ignore)
                secs = [("Role", f"{split} gallery reference view of '{lbl[int(o)]}' (registration image)"),
                        ("Detections", "; ".join(f"{d.label} {d.score:.2f}" for d in dets[:8]) or "(none)")]
                key = f"{split}_gallery/{Path(p).stem}"
                cat.add(key, render(annotate(im, detections=dets, target_box=t.box if t is not None else None), key, secs, "REF"),
                        "REF", f"ref {lbl[int(o)]}")
        for q in g[f"{split}_queries"]:
            res = identify(q["path"], gallery, q["truth"], lbl)
            for k in enc:
                if split == "test":
                    stats[k]["n"] += 1; stats[k]["ok"] += res[k][1]
            key = f"{split}_queries/{Path(q['path']).stem}"
            st = "PASS" if res["mobilenet_v3_small"][1] else "FAIL"
            cat.add(key, panel(q["path"], key, res, q["truth"], lbl, f"{split} split, condition={q.get('condition')}"), st,
                    f"{q.get('condition')} MN:{'ok' if res['mobilenet_v3_small'][1] else 'x'} TC:{'ok' if res['tinyclip'][1] else 'x'}",
                    extra={"tinyclip_ok": bool(res["tinyclip"][1])})
    # real photographs (same protocol as evaluate: view1 of known objects = gallery; 5 held-out objects = unknowns)
    held = {"backpack_C", "handbag_B", "phone_C", "bottle_C", "mug_D"}
    real = g["real"]
    rg_ids = sorted({it["object"] for it in real if it["view"] == "view1" and it["kind"] == "real_photo" and it["object"] not in held})
    ids = {k: i for i, k in enumerate(rg_ids)}
    lbl = {i: k for k, i in ids.items()}
    rgal = {k: {ids[it["object"]]: [m.vector(it["path"], "yolo", it["category"])[0]] for it in real
                if it["view"] == "view1" and it["kind"] == "real_photo" and it["object"] in ids} for k, m in enc.items()}
    for it in real:
        key = f"real/{Path(it['path']).stem}"
        if it["view"] == "view1" and it["object"] in ids and it["kind"] == "real_photo":
            im = cv2.imread(str(ROOT / it["path"]))
            dets = det.detect(im)
            cat.add(key, render(annotate(im, detections=dets), key,
                                [("Role", f"real-photo gallery reference of '{it['object']}' (Wikimedia Commons, CC)"),
                                 ("Detections", "; ".join(f"{d.label} {d.score:.2f}" for d in dets[:8]) or "(none)")], "REF"), "REF", "ref " + it["object"])
            continue
        truth = ids.get(it["object"]) if it["object"] not in held else None
        res = {}
        for k, m in enc.items():
            v, how = m.vector(it["path"], "yolo", it["category"])
            d = om.decide({o: max(float(v @ r) for r in refs) for o, refs in rgal[k].items()}, thr[k]["min_similarity"], thr[k]["margin"])
            res[k] = (d, (d.status != "match") if truth is None else (d.status == "match" and d.object_id == truth), how)
        st = "PASS" if res["mobilenet_v3_small"][1] else "FAIL"
        cat.add(key, panel(it["path"], key, res, truth, lbl, f"real photo, {it['kind']}", it["category"]), st,
                f"real {it['kind'][:9]} MN:{'ok' if res['mobilenet_v3_small'][1] else 'x'} TC:{'ok' if res['tinyclip'][1] else 'x'}",
                extra={"tinyclip_ok": bool(res["tinyclip"][1])})
    # story images (used by the object demo)
    for k, v in g["story"].items():
        for p in ([v] if isinstance(v, str) else v if isinstance(v, list) else []):
            if not str(p).endswith(".jpg"):
                continue
            im = cv2.imread(str(ROOT / p))
            dets = det.detect(im)
            key = f"story/{Path(p).stem}"
            cat.add(key, render(annotate(im, detections=dets), key,
                                [("Role", f"object demo frame '{k}' (see demos category for the agent turn and its pass/fail)"),
                                 ("Detections", "; ".join(f"{d.label} {d.score:.2f}" for d in dets[:8]) or "(none)")], "INFO"), "INFO", "story " + k)
    s = [f"test split ({stats['mobilenet_v3_small']['n']} queries): MobileNetV3-small correct {stats['mobilenet_v3_small']['ok']}, "
         f"TinyCLIP correct {stats['tinyclip']['ok']} (thresholds from the calibration split; same numbers as evaluate)",
         "main badge = MobileNetV3-small (default pipeline); small badges show both encoders",
         "responses are rendered from each encoder's match decision (identification protocol), not a full agent turn"]
    return cat.finish(s)


# ------------------------------------------------------------------------------------------------ videos
def write_video(frames_bgr, name, cat_dir, fps):
    (cat_dir / "video").mkdir(exist_ok=True)
    tmp = cat_dir / "video" / f"_{name}"
    h, w = frames_bgr[0].shape[:2]
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_bgr:
        vw.write(cv2.resize(f, (w, h)))
    vw.release()
    how = h264(tmp, cat_dir / "video" / name)
    tmp.unlink(missing_ok=True)
    return how


def pad_to(img, h):
    return img if img.shape[0] >= h else np.vstack([img, np.full((h - img.shape[0], img.shape[1], 3), 28, np.uint8)])


def do_videos(threads):
    cat = Category("videos", "Parking video sample (per-frame OCR overlay + agent result)")
    o, cam = make_agent(threads)
    ocr = o.hub.get("ocr")
    notes = []
    for v in G["videos"]:
        path = ROOT / v["path"]
        cam.set_view([path])
        tr = o.handle_audio(story_wav("remember_parking"))
        o.handle_text("no", speak=False)
        t = v["truth"]
        rd = o.tools.last_visual
        resp_ok = all(str(x) in tr.response for x in (t["zone"], t["bay_raw"]))
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 10
        out = []
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            lines = ocr.run(fr)
            p = pm.extract_frame(group_rows(lines))
            fok = (p.zone == t["zone"] and p.bay_raw == t["bay_raw"] and p.floor == t["floor"])
            secs = [("Command (ground truth)", story_text("remember_parking")), ("ASR transcript", tr.transcript),
                    ("OCR lines", "; ".join(f"{l.text} ({l.confidence:.2f})" for l in lines) or "(none)"),
                    ("This frame parsed", f"floor={p.floor} zone={p.zone} bay={p.bay_raw}  ({'correct' if fok else 'wrong/incomplete'})"),
                    ("Response (agent, sampled frames)", tr.response),
                    ("Ground truth", f"floor {t['floor']} zone {t['zone']} bay {t['bay_raw']}")]
            img = render(annotate(fr, ocr_lines=lines), f"{Path(path).name} frame {i}", secs, "PASS" if resp_ok else "FAIL",
                         [("frame ok" if fok else "frame wrong", "PASS" if fok else "FAIL")])
            out.append(img)
            if i % 5 == 0:
                cat.add(f"{Path(path).stem}/frame{i:03d}", img, "PASS" if resp_ok else "FAIL", f"frame {i}",
                        video=f"{Path(path).stem}_annotated.mp4")
            i += 1
        H = max(x.shape[0] for x in out)
        how = write_video([pad_to(x, H) for x in out], f"{Path(path).stem}_annotated.mp4", cat.dir, fps)
        notes.append(f"{Path(path).name}: {i} frames annotated -> video/{Path(path).stem}_annotated.mp4 ({how}); "
                     f"agent response {'matches' if resp_ok else 'does NOT match'} the ground truth; every 5th frame shown as a still")
    o.close()
    return cat.finish(notes)


def do_demos(threads):
    cat = Category("demos", "Demo user stories (scripted audio, restart, confirmation)")
    notes = []
    for sc in ("parking", "object_memory", "price_comparison"):
        res = json.loads((ROOT / "outputs" / "demo" / sc / "result.json").read_text())
        frames = []
        for t in res["turns"]:
            if "wav" not in t:
                continue
            ann = ROOT / t["annotated"] if t.get("annotated") else None
            base = cv2.imread(str(ann)) if ann and ann.exists() else np.full((540, 960, 3), 40, np.uint8)
            secs = [("Command (ground truth)", story_text(t["wav"])), ("ASR transcript", t["transcript"]),
                    ("Intent / tool", f"{t['intent']} / {t['tool']}  entities={t['entities']}"),
                    ("Models", ", ".join(t["models_invoked"]) or "none (DB only)"),
                    ("Response", t["response"]), ("Expected", t["expected"] or "(any)"),
                    ("Checks", f"response_ok={t['response_ok']} db_ok={t['db_ok']} no_camera_ok={t['no_camera_ok']} "
                               f"first-audio {t['compute_ms_to_first_audio']} ms  sim time {t.get('sim_time')}")]
            key = f"{sc}/step{t['step']:02d}_{t['wav']}"
            img = render(base, key, secs, "PASS" if t["passed"] else "FAIL")
            cat.add(key, img, "PASS" if t["passed"] else "FAIL", f"{sc} {t['wav']}", video=f"{sc}_eval.mp4")
            frames.append(img)
        H = max(x.shape[0] for x in frames)
        seq = []
        for f in frames:
            seq += [pad_to(f, H)] * 25            # 2.5 s per turn at 10 fps
        how = write_video(seq, f"{sc}_eval.mp4", cat.dir, 10)
        notes.append(f"{sc}: {res['n_passed']}/{res['n_turns']} turns passed -> video/{sc}_eval.mp4 ({how}); "
                     f"original demo video: reports/demo_outputs/{sc}/{sc}_demo.mp4")
    return cat.finish(notes)


def top_index(cats):
    rows = "".join(
        f'<tr><td><a href="{c["name"]}/index.html">{html.escape(c["title"])}</a></td><td>{c["n"]}</td><td style="color:#f66">{c["fail"]}</td>'
        f'<td style="color:#6c6">{c["pass"]}</td><td>{c["info"] + c["ref"]}</td><td><a href="{c["name"]}/contact_sheet.png">PNG</a></td></tr>'
        for c in cats)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B Recall visual evaluation</title><style>body{{font-family:system-ui,sans-serif;background:#111;color:#ddd;margin:12px}}
a{{color:#8cf}} td,th{{padding:6px 10px;border-bottom:1px solid #333}}</style></head><body>
<h2>B Recall — visual evaluation of all samples</h2>
<p>Overlays show the command (ground truth + ASR transcript where audio exists), detection / OCR boxes with scores,
parsed fields, the agent response, ground truth and a PASS/FAIL badge. All predictions come from real CPU inference.
Samples are synthetic (parking signs, price labels, COIL-100 composites) plus 22 Wikimedia Commons photos.</p>
<table><tr><th>Category</th><th>overlays</th><th>FAIL</th><th>PASS</th><th>info/ref</th><th>contact sheet</th></tr>{rows}</table>
{''.join(f'<h3>{html.escape(c["title"])}</h3><ul>' + ''.join(f'<li>{html.escape(s)}</li>' for s in c["summary"]) + '</ul>' for c in cats)}
</body></html>"""
    (OUT / "index.html").write_text(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["parking", "objects", "products", "videos", "demos"])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fns = {"parking": do_parking, "objects": do_objects, "products": do_products, "videos": do_videos, "demos": do_demos}
    summ_path = OUT / "summary.json"
    allc = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    for k in a.only:
        r = fns[k](a.threads)
        allc[k] = r
        print(f"{k}: {r['n']} overlays, {r['fail']} FAIL, {r['pass']} PASS, {r['info'] + r['ref']} info/ref")
    summ_path.write_text(json.dumps(allc, indent=1))
    order = ["parking", "objects", "products", "videos", "demos"]
    top_index([allc[k] for k in order if k in allc])


if __name__ == "__main__":
    main()
