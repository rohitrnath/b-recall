"""Automatic sample generation for B Recall.

ALL parking signs, price labels and scene backgrounds generated here are SYNTHETIC
(rendered with PIL/OpenCV) and labelled as such in samples/ground_truth.json.
Object images come from REAL photographs: the COIL-100 turntable dataset (Columbia University,
research use) and CC-licensed Wikimedia Commons photos (attribution in samples/objects/real/ATTRIBUTION.json);
they are composited onto synthetic backgrounds ("synthetic composite of real photo").
Audio commands are synthesised offline with Piper TTS (synthetic speech).

Ground truth is written by this generator ONLY; inference code never reads it.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "samples"
COIL = ROOT / "data_cache" / "coil-100"
COMMONS = ROOT / "data_cache" / "commons"
FONTS = {
    "dejavu_bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "liberation_bold": "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "narrow_bold": "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
    "mono_bold": "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "serif_bold": "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "dejavu": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
}
rng = np.random.default_rng(1234)
random.seed(1234)


def font(name, size):
    p = FONTS.get(name, FONTS["dejavu_bold"])
    return ImageFont.truetype(p if Path(p).exists() else FONTS["dejavu_bold"], size)


# --------------------------------------------------------------------------- backgrounds
def concrete(w=1280, h=720, tone=125):
    base = rng.normal(tone, 12, (h // 8, w // 8)).astype(np.float32)
    base = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    base += rng.normal(0, 6, (h, w))
    img = np.clip(np.stack([base, base, base * 0.98], -1), 0, 255).astype(np.uint8)
    return img


def wood(w=1280, h=720):
    x = np.linspace(0, 1, w)[None, :].repeat(h, 0)
    y = np.linspace(0, 1, h)[:, None].repeat(w, 1)
    grain = np.sin((x * 40 + np.sin(y * 6) * 2) * math.pi) * 0.5 + 0.5
    grain = cv2.GaussianBlur(grain.astype(np.float32), (0, 0), 3)
    r = 120 + 50 * grain; g = 80 + 35 * grain; b = 45 + 20 * grain
    img = np.stack([b, g, r], -1) + rng.normal(0, 4, (h, w, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def shelf(w=1280, h=720):
    img = np.full((h, w, 3), (215, 222, 226), np.float32)
    img += rng.normal(0, 3, (h, w, 1))
    for yy in (int(h * 0.78),):
        cv2.rectangle(img, (0, yy), (w, yy + 28), (170, 180, 190), -1)
        cv2.line(img, (0, yy), (w, yy), (120, 130, 140), 2)
    tile = 80
    for xx in range(0, w, tile):
        cv2.line(img, (xx, 0), (xx, int(h * 0.78)), (200, 205, 210), 1)
    return np.clip(img, 0, 255).astype(np.uint8)


def counter(w=1280, h=720):
    img = np.full((h, w, 3), (95, 105, 110), np.float32) + rng.normal(0, 10, (h, w, 1))
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    return np.clip(img, 0, 255).astype(np.uint8)


BACKGROUNDS = {"study desk": wood, "kitchen shelf": shelf, "counter": counter}


# --------------------------------------------------------------------------- augmentations
def perspective(img, strength=0.12, seed=0):
    r = np.random.default_rng(seed)
    h, w = img.shape[:2]
    d = strength * min(w, h)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + r.uniform(-d, d, (4, 2)).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def motion_blur(img, k=9, angle=0):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= ker.sum()
    return cv2.filter2D(img, -1, ker)


def brightness(img, alpha=1.0, beta=0):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def noise(img, sigma=6):
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- parking signs
def render_pillar(lines, style):
    """lines: list of (text, rel_size). Returns BGR 1280x720 synthetic pillar scene."""
    W, H = 1280, 720
    bg = concrete(W, H, tone=style.get("wall", 120))
    img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    pw = style.get("pillar_w", 460)
    px = style.get("x", (W - pw) // 2)
    d.rectangle([px, 0, px + pw, H], fill=style.get("pillar", (200, 200, 195)))
    sx0, sy0, sx1, sy1 = px + 30, style.get("sign_top", 110), px + pw - 30, style.get("sign_bottom", 610)
    d.rounded_rectangle([sx0, sy0, sx1, sy1], 18, fill=style["sign"])
    if style.get("stripe"):
        d.rectangle([sx0, sy0, sx1, sy0 + 24], fill=style["stripe"])
    total = sum(s for _, s in lines)
    y = sy0 + 50
    avail = (sy1 - sy0 - 80)
    for text, s in lines:
        size = int(avail * s / total * 0.78)
        f = font(style["font"], size)
        while d.textlength(text, font=f) > (sx1 - sx0 - 30) and size > 20:
            size -= 4
            f = font(style["font"], size)
        d.text(((sx0 + sx1) / 2, y + avail * s / total / 2), text, font=f, fill=style["ink"], anchor="mm")
        y += avail * s / total
    for extra in style.get("extras", []):   # second sign (e.g. neighbouring bay number)
        ex, ey, text, size = extra
        f = font(style["font"], size)
        bw = d.textlength(text, font=f) + 40
        d.rounded_rectangle([ex, ey, ex + bw, ey + size + 40], 12, fill=style["sign"])
        d.text((ex + bw / 2, ey + (size + 40) / 2), text, font=f, fill=style["ink"], anchor="mm")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


YELLOW = dict(sign=(245, 200, 30), ink=(15, 15, 15), pillar=(205, 205, 200))
BLUE = dict(sign=(20, 70, 160), ink=(255, 255, 255), pillar=(190, 195, 200))
GREEN = dict(sign=(20, 120, 60), ink=(255, 255, 255), pillar=(200, 200, 190))
WHITE = dict(sign=(240, 240, 240), ink=(180, 20, 20), pillar=(160, 160, 155), stripe=(200, 30, 30))
DARK = dict(sign=(30, 30, 35), ink=(250, 220, 40), pillar=(150, 150, 150))

PARKING_SIGNS = [
    # id, lines, style, ground truth
    ("p01_b2_c_047", [("B2", 1.3), ("ZONE C", 1.0), ("BAY 047", 1.0)], {**YELLOW, "font": "dejavu_bold"},
     dict(floor="B2", zone="C", bay_raw="047", bay=47)),
    ("p02_b2_c_042", [("B2", 1.2), ("C-042", 1.4)], {**YELLOW, "font": "dejavu_bold"},
     dict(floor="B2", zone="C", bay_raw="042", bay=42)),
    ("p03_b1_a_012", [("B1", 1.2), ("ZONE A", 1.0), ("BAY 012", 1.0)], {**BLUE, "font": "liberation_bold"},
     dict(floor="B1", zone="A", bay_raw="012", bay=12)),
    ("p04_p3_d_118", [("P3", 1.2), ("ZONE D", 1.0), ("118", 1.5)], {**GREEN, "font": "narrow_bold"},
     dict(floor="P3", zone="D", bay_raw="118", bay=118)),
    ("p05_l2_b_205", [("LEVEL 2", 1.0), ("ZONE B", 1.0), ("BAY 205", 1.1)], {**WHITE, "font": "liberation_bold"},
     dict(floor="L2", zone="B", bay_raw="205", bay=205)),
    ("p06_b3_e_009", [("B3", 1.2), ("ZONE E", 1.0), ("BAY 009", 1.0)], {**DARK, "font": "dejavu_bold"},
     dict(floor="B3", zone="E", bay_raw="009", bay=9)),
    ("p07_b1_s_080", [("B1", 1.2), ("ZONE S", 1.0), ("BAY 080", 1.0)], {**YELLOW, "font": "mono_bold"},
     dict(floor="B1", zone="S", bay_raw="080", bay=80)),
    ("p08_lg_f_031", [("LG", 1.2), ("ZONE F", 1.0), ("BAY 031", 1.0)], {**BLUE, "font": "serif_bold"},
     dict(floor="LG", zone="F", bay_raw="031", bay=31)),
    ("p09_b2_pillar14", [("B2", 1.3), ("PILLAR 14", 1.0)], {**WHITE, "font": "dejavu_bold"},
     dict(floor="B2", zone=None, bay_raw=None, bay=None, landmark="pillar 14")),
    ("p10_b4_g_116", [("B4", 1.2), ("ZONE G", 1.0), ("BAY 116", 1.0)], {**GREEN, "font": "dejavu_bold"},
     dict(floor="B4", zone="G", bay_raw="116", bay=116)),
    ("p11_p1_h_064", [("P1", 1.2), ("ZONE H", 1.0), ("BAY 064", 1.0)], {**DARK, "font": "liberation_bold"},
     dict(floor="P1", zone="H", bay_raw="064", bay=64)),
    ("p12_b2_c_047_c048", [("B2", 1.0), ("C-047", 1.2)], {**YELLOW, "font": "dejavu_bold", "x": 200,
                                                         "extras": [(820, 300, "C-048", 120)]},
     dict(floor="B2", zone="C", bay_raw="047", bay=47, expect="ambiguous_multiple_numbers")),
]
NEGATIVE_SIGNS = [
    ("n01_exit", [("EXIT", 1.2), ("LIFT LOBBY", 0.8)], {**GREEN, "font": "dejavu_bold"}),
    ("n02_no_parking", [("NO", 1.0), ("PARKING", 1.0)], {**WHITE, "font": "liberation_bold"}),
    ("n03_blank", [], {**YELLOW, "font": "dejavu_bold"}),
]


def parking_frames(base, seed):
    """5 frames as the user looks at the pillar: clean, perspective, motion blur, lighting, perspective+noise."""
    return [
        ("clean", base),
        ("perspective", perspective(base, 0.10, seed)),
        ("motion_blur", motion_blur(base, 7, 10)),
        ("dark", brightness(base, 0.55, -10)),
        ("persp_noise_bright", noise(brightness(perspective(base, 0.08, seed + 1), 1.25, 20), 8)),
    ]


def gen_parking(gt):
    out = SAMPLES / "parking"
    if out.exists():
        shutil.rmtree(out)
    entries = []
    for i, (sid, lines, style, truth) in enumerate(PARKING_SIGNS):
        base = render_pillar(lines, style)
        for cond, frames in [("normal", parking_frames(base, i * 10)),
                             ("hard_blur", [(f"blur{k}", motion_blur(base, 17 + 4 * k, 15 * k)) for k in range(5)]),
                             ("hard_lowlight", [(f"low{k}", noise(brightness(base, 0.28, -5), 10)) for k in range(5)]),
                             ("hard_perspective", [(f"persp{k}", perspective(base, 0.22, 100 + k)) for k in range(5)])]:
            d = out / sid / cond
            d.mkdir(parents=True, exist_ok=True)
            paths = []
            for k, (name, im) in enumerate(frames):
                p = d / f"f{k}_{name}.jpg"
                cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
                paths.append(str(p.relative_to(ROOT)))
            entries.append({"id": f"{sid}/{cond}", "sign": sid, "condition": cond, "frames": paths,
                            "truth": {**{"landmark": None, "expect": "read"}, **truth}, "synthetic": True})
    # conflicting-frame case: 3 frames show BAY 047, 2 frames the neighbouring pillar BAY 048
    b47 = render_pillar([("B2", 1.3), ("ZONE C", 1.0), ("BAY 047", 1.0)], {**YELLOW, "font": "dejavu_bold"})
    b48 = render_pillar([("B2", 1.3), ("ZONE C", 1.0), ("BAY 048", 1.0)], {**YELLOW, "font": "dejavu_bold"})
    d = out / "p13_conflict_047_vs_048" / "normal"
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, im in enumerate([b47, perspective(b48, 0.08, 7), b47, motion_blur(b47, 7, 5), perspective(b48, 0.06, 9)]):
        p = d / f"f{k}.jpg"
        cv2.imwrite(str(p), im)
        paths.append(str(p.relative_to(ROOT)))
    entries.append({"id": "p13_conflict_047_vs_048/normal", "sign": "p13_conflict_047_vs_048", "condition": "conflicting_frames",
                    "frames": paths, "truth": dict(floor="B2", zone="C", bay_raw="047", bay=47, landmark=None, expect="read"),
                    "synthetic": True})
    for sid, lines, style in NEGATIVE_SIGNS:
        base = render_pillar(lines, style) if lines else concrete()
        d = out / sid / "normal"
        d.mkdir(parents=True, exist_ok=True)
        paths = []
        for k, (name, im) in enumerate(parking_frames(base, 77)):
            p = d / f"f{k}_{name}.jpg"
            cv2.imwrite(str(p), im)
            paths.append(str(p.relative_to(ROOT)))
        entries.append({"id": f"{sid}/normal", "sign": sid, "condition": "negative", "frames": paths,
                        "truth": dict(floor=None, zone=None, bay_raw=None, bay=None, landmark=None, expect="none"),
                        "synthetic": True})
    gt["parking"] = entries
    # sample video (replay source): slow pan over the main pillar
    vid = SAMPLES / "videos"
    vid.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(vid / "parking_b2_c_047.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    base = render_pillar([("B2", 1.3), ("ZONE C", 1.0), ("BAY 047", 1.0)], {**YELLOW, "font": "dejavu_bold"})
    for t in range(30):
        M = np.float32([[1, 0, (t - 15) * 6], [0, 1, math.sin(t / 4) * 8]])
        fr = cv2.warpAffine(base, M, (1280, 720), borderMode=cv2.BORDER_REFLECT)
        if t % 7 == 3:
            fr = motion_blur(fr, 9, 0)
        vw.write(fr)
    vw.release()
    gt["videos"] = [{"path": "samples/videos/parking_b2_c_047.mp4", "truth": dict(floor="B2", zone="C", bay_raw="047"),
                     "synthetic": True}]


# --------------------------------------------------------------------------- objects
def coil(obj, angle):
    im = cv2.imread(str(COIL / f"obj{obj}__{angle}.png"))
    if im is None:
        raise FileNotFoundError(f"COIL obj{obj}__{angle}.png")
    return im


def coil_mask(im):
    """Foreground mask for a COIL-100 image (dark, slightly noisy studio background)."""
    mx = cv2.GaussianBlur(im.max(axis=2), (3, 3), 0)
    border = np.concatenate([mx[:3].ravel(), mx[-3:].ravel(), mx[:, :3].ravel(), mx[:, -3:].ravel()])
    thr = float(np.median(border)) + 18
    m = (mx > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(lab == k, 255, 0).astype(np.uint8)
    # fill interior holes (dark labels / shadows inside the object)
    h, w = m.shape
    ff = cv2.bitwise_not(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0))
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 0)   # background reachable from outside
    m = cv2.bitwise_or(m, ff[1:-1, 1:-1])
    return cv2.GaussianBlur(m, (3, 3), 0)


def paste(bg, obj_bgr, mask, cx, base_y, height, light=1.0):
    ys, xs = np.where(mask > 128)
    if len(xs) == 0:
        return bg
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    o, m = obj_bgr[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    s = height / o.shape[0]
    o = cv2.resize(o, (max(2, int(o.shape[1] * s)), int(height)), interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(m, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_LINEAR)
    o = brightness(o, light, 0)
    h, w = o.shape[:2]
    x = int(cx - w / 2); y = int(base_y - h)
    H, W = bg.shape[:2]
    xa, ya, xb, yb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if xb <= xa or yb <= ya:
        return bg
    oo = o[ya - y:yb - y, xa - x:xb - x].astype(np.float32)
    mm = (m[ya - y:yb - y, xa - x:xb - x].astype(np.float32) / 255.0)[..., None]
    # soft contact shadow
    sh = bg.copy()
    cv2.ellipse(sh, (int(cx), int(base_y)), (int(w * 0.45), max(4, int(h * 0.04))), 0, 0, 360, (40, 40, 40), -1)
    bg = cv2.addWeighted(sh, 0.35, bg, 0.65, 0)
    region = bg[ya:yb, xa:xb].astype(np.float32)
    bg[ya:yb, xa:xb] = (oo * mm + region * (1 - mm)).astype(np.uint8)
    return bg


def scene(place, items, light=1.0, seed=0):
    """items: list of (obj_bgr, mask, cx_rel, height_px)."""
    bg = BACKGROUNDS[place]()
    base_y = int(bg.shape[0] * (0.78 if place == "kitchen shelf" else 0.86))
    for o, m, cx, hgt in items:
        bg = paste(bg, o, m, cx * bg.shape[1], base_y, hgt)
    if light != 1.0:
        bg = brightness(bg, light, 0)
    return noise(bg, 3)


# object splits (COIL ids). Test-gallery and calibration-gallery objects are disjoint.
STORY_BOTTLE = 13
TEST_GALLERY = [13, 5, 22, 88, 16, 43, 59, 62, 93, 31]
TEST_UNKNOWN = [64, 61, 92, 33, 10, 45, 81, 89, 49, 7, 1, 54]
CAL_GALLERY = [24, 50, 18, 11, 26, 71, 9, 79]
CAL_UNKNOWN = [99, 29, 32, 65, 96, 72, 70, 87, 39, 46]
REG_ANGLES = [0, 30, 330]
QUERY_ANGLES = [60, 90, 120, 180, 240, 300]
COIL_NAMES = {13: "white lotion bottle", 5: "pill bottle", 22: "deodorant bottle", 88: "blue bottle",
              16: "tulip mug", 43: "watermelon mug", 59: "orange mug", 62: "red can", 93: "orange can", 31: "tablet box",
              24: "orange pill bottle", 50: "cream bottle", 18: "white cup", 11: "wooden cup", 26: "green tin",
              71: "red tin", 9: "floss box", 79: "yellow box"}
COIL_CATEGORY = {13: "bottle", 5: "bottle", 22: "bottle", 88: "bottle", 16: "cup", 43: "cup", 59: "cup", 62: "can",
                 93: "can", 31: "box", 24: "bottle", 50: "bottle", 18: "cup", 11: "cup", 26: "can", 71: "can",
                 9: "box", 79: "box", 64: "bottle", 61: "bottle", 92: "bottle", 33: "bottle", 10: "cup", 45: "cup",
                 81: "cup", 89: "cup", 49: "can", 7: "can", 1: "box", 54: "box", 99: "can", 29: "can", 32: "can",
                 65: "box", 96: "box", 72: "tub", 70: "tub", 87: "tin", 39: "tin", 46: "box"}


def obj_item(obj, angle, cx=0.5, h=330):
    im = coil(obj, angle)
    return (im, coil_mask(im), cx, h)


def gen_objects(gt):
    out = SAMPLES / "objects"
    for sub in ("story", "gallery", "queries", "calibration"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
    entries = {"story": {}, "test_gallery": {}, "test_queries": [], "cal_gallery": {}, "cal_queries": [], "real": {}}

    def save(img, rel):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return str(p.relative_to(ROOT))

    # ---- story: work bottle on study desk (3 views), then kitchen shelf with distractors
    reg = [save(scene("study desk", [obj_item(STORY_BOTTLE, a, 0.5, 360)], 1.0), f"story/register_desk_{a}.jpg")
           for a in REG_ANGLES]
    shelf_view = save(scene("kitchen shelf", [obj_item(64, 20, 0.22, 300), obj_item(STORY_BOTTLE, 60, 0.52, 320),
                                              obj_item(43, 45, 0.80, 220)], 0.9), "story/scan_kitchen_shelf.jpg")
    shelf_none = save(scene("kitchen shelf", [obj_item(64, 20, 0.3, 300), obj_item(43, 45, 0.7, 220)], 0.9),
                      "story/scan_kitchen_shelf_without_bottle.jpg")
    is_this = save(scene("kitchen shelf", [obj_item(STORY_BOTTLE, 300, 0.5, 380)], 1.1), "story/is_this_my_bottle.jpg")
    not_this = save(scene("kitchen shelf", [obj_item(61, 300, 0.5, 380)], 1.1), "story/is_this_my_bottle_negative.jpg")
    entries["story"] = {"object": "work bottle", "coil_id": STORY_BOTTLE, "register": reg, "scan_shelf": shelf_view,
                        "scan_shelf_without": shelf_none, "is_this": is_this, "is_this_negative": not_this,
                        "register_location": "on your study desk", "scan_location": "on the kitchen shelf",
                        "distractors_in_scan": [64, 43]}

    # ---- galleries & queries
    def build(gallery, unknown, split):
        gal = {}
        qs = []
        for obj in gallery:
            gal[str(obj)] = [save(scene("study desk", [obj_item(obj, a, 0.5, 340)]), f"{split}/gallery/obj{obj}_{a}.jpg")
                             for a in REG_ANGLES]
        k = 0
        conds = [("viewpoint", 1.0, 340), ("distance_far", 1.0, 170), ("distance_near", 1.0, 470),
                 ("lighting_dark", 0.55, 330), ("lighting_bright", 1.35, 330), ("viewpoint", 1.0, 300)]
        for obj in gallery + unknown:
            for i, a in enumerate(QUERY_ANGLES):
                cname, light, h = conds[i % len(conds)]
                place = "kitchen shelf" if i % 2 else "counter"
                items = [obj_item(obj, a, 0.5, h)]
                img = scene(place, items, light)
                qs.append({"path": save(img, f"{split}/queries/obj{obj}_{a}_{cname}.jpg"), "coil_id": obj,
                           "truth": obj if obj in gallery else None, "condition": cname, "angle": a,
                           "category": COIL_CATEGORY.get(obj, "object")})
                k += 1
        return gal, qs

    entries["test_gallery"], entries["test_queries"] = build(TEST_GALLERY, TEST_UNKNOWN, "queries_test")
    entries["cal_gallery"], entries["cal_queries"] = build(CAL_GALLERY, CAL_UNKNOWN, "calibration")
    entries["names"] = {str(k): v for k, v in COIL_NAMES.items()}
    entries["category"] = {str(k): v for k, v in COIL_CATEGORY.items()}
    gt["objects"] = entries


REAL_PICK = {  # file in data_cache/commons -> (object id, category, view)
    "wallet_11.jpg": ("wallet_A", "wallet", "view1"), "wallet_12.jpg": ("wallet_A", "wallet", "view2"),
    "wallet_13.jpg": ("wallet_B", "wallet", "view1"), "wallet_14.jpg": ("wallet_B", "wallet", "view2"),
    "cup_08.jpg": ("mug_A", "cup", "view1"), "cup_09.jpg": ("mug_A", "cup", "view2"),
    "wallet_05.jpg": ("wallet_C", "wallet", "view1"), "wallet_06.jpg": ("wallet_D", "wallet", "view1"),
    "backpack_04.jpg": ("backpack_A", "bag", "view1"), "backpack_07.jpg": ("backpack_B", "bag", "view1"),
    "backpack_09.jpg": ("backpack_C", "bag", "view1"), "handbag_06.jpg": ("handbag_A", "bag", "view1"),
    "handbag_11.jpg": ("handbag_B", "bag", "view1"), "phone_03.jpg": ("phone_A", "phone", "view1"),
    "phone_11.jpg": ("phone_B", "phone", "view1"), "phone_13.jpg": ("phone_C", "phone", "view1"),
    "bottle_10.jpg": ("bottle_A", "bottle", "view1"), "bottle_11.jpg": ("bottle_B", "bottle", "view1"),
    "bottle_12.jpg": ("bottle_C", "bottle", "view1"), "cup_03.jpg": ("mug_B", "cup", "view1"),
    "cup_14.jpg": ("mug_C", "cup", "view1"), "cup_15.jpg": ("mug_D", "cup", "view1"),
}


def gen_real(gt):
    out = SAMPLES / "objects" / "real"
    out.mkdir(parents=True, exist_ok=True)
    cand = json.loads((ROOT / "data_cache" / "commons_candidates.json").read_text())
    attrib = []
    items = []
    for fn, (oid, cat, view) in REAL_PICK.items():
        src = COMMONS / fn
        if not src.exists():
            continue
        k, idx = fn.rsplit("_", 1)[0], int(fn.rsplit("_", 1)[1].split(".")[0])
        meta = cand[k][idx]
        dst = out / f"{oid}_{view}.jpg"
        shutil.copy(src, dst)
        attrib.append({"file": dst.name, "title": meta["title"], "license": meta["lic"], "artist": meta["artist"],
                       "source": meta["page"]})
        items.append({"path": str(dst.relative_to(ROOT)), "object": oid, "category": cat, "view": view,
                      "kind": "real_photo"})
        # synthetic augmentation of the real photo (different crop/scale/lighting) as an extra query view
        im = cv2.imread(str(src))
        h, w = im.shape[:2]
        aug = im[int(h * 0.06):int(h * 0.94), int(w * 0.08):int(w * 0.92)]
        aug = perspective(brightness(aug, 0.8, 10), 0.05, idx)
        p2 = out / "augmented" / f"{oid}_{view}_aug.jpg"
        p2.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p2), aug)
        items.append({"path": str(p2.relative_to(ROOT)), "object": oid, "category": cat, "view": view + "_aug",
                      "kind": "synthetic_augmentation_of_real_photo"})
    (out / "ATTRIBUTION.json").write_text(json.dumps(attrib, indent=1))
    gt["objects"]["real"] = items


# --------------------------------------------------------------------------- products
PRODUCTS = [
    # id, package (title, colour), label lines, truth
    ("pr01_coffee_500_499", ("EXAMPLE", (60, 30, 20)), ["Example Coffee", "500 g", "INR 499"],
     dict(name="Example Coffee", qty="500", unit="g", price="499", currency="INR", mrp=None)),
    ("pr02_coffee_500_449", ("EXAMPLE", (60, 30, 20)), ["Example Coffee", "500 g", "INR 449"],
     dict(name="Example Coffee", qty="500", unit="g", price="449", currency="INR", mrp=None)),
    ("pr03_coffee_decaf_500_520", ("EXAMPLE", (40, 90, 60)), ["Example Coffee Decaf", "500 g", "INR 520"],
     dict(name="Example Coffee Decaf", qty="500", unit="g", price="520", currency="INR", mrp=None)),
    ("pr04_coffee_250_260", ("EXAMPLE", (60, 30, 20)), ["Example Coffee", "250 g", "INR 260"],
     dict(name="Example Coffee", qty="250", unit="g", price="260", currency="INR", mrp=None)),
    ("pr05_coffee_mrp_offer", ("EXAMPLE", (60, 30, 20)), ["Example Coffee", "500 g", "MRP \u20b9550", "OFFER \u20b9449"],
     dict(name="Example Coffee", qty="500", unit="g", price="449", currency="INR", mrp="550")),
    ("pr06_coffee_multi_price", ("EXAMPLE", (60, 30, 20)), ["Example Coffee", "500 g", "Rs 499  Rs 449"],
     dict(name="Example Coffee", qty="500", unit="g", price=None, currency="INR", mrp=None, expect="ambiguous")),
    ("pr07_coffee_missing_price", ("EXAMPLE", (60, 30, 20)), ["Example Coffee", "500 g"],
     dict(name="Example Coffee", qty="500", unit="g", price=None, currency=None, mrp=None, expect="missing_price")),
    ("pr08_coffee_missing_currency", ("EXAMPLE", (60, 30, 20)), ["Example Coffee", "500 g", "Price: 449"],
     dict(name="Example Coffee", qty="500", unit="g", price="449", currency=None, mrp=None)),
    ("pr09_sample_tea_zero", ("SAMPLE", (30, 110, 140)), ["Sample Tea", "100 g", "INR 0"],
     dict(name="Sample Tea", qty="100", unit="g", price="0", currency="INR", mrp=None)),
    ("pr10_sample_tea_50", ("SAMPLE", (30, 110, 140)), ["Sample Tea", "100 g", "INR 50"],
     dict(name="Sample Tea", qty="100", unit="g", price="50", currency="INR", mrp=None)),
    ("pr11_sunrise_tea_180", ("SUNRISE", (20, 80, 170)), ["Sunrise Tea", "250 g", "\u20b9180"],
     dict(name="Sunrise Tea", qty="250", unit="g", price="180", currency="INR", mrp=None)),
    ("pr12_sunrise_tea_195", ("SUNRISE", (20, 80, 170)), ["Sunrise Tea", "250 g", "\u20b9195"],
     dict(name="Sunrise Tea", qty="250", unit="g", price="195", currency="INR", mrp=None)),
    ("pr13_daily_milk", ("DAILY", (200, 200, 210)), ["Daily Milk", "1 L", "Rs. 68"],
     dict(name="Daily Milk", qty="1000", unit="ml", price="68", currency="INR", mrp=None)),
    ("pr14_crunchy_oats", ("CRUNCHY", (40, 160, 200)), ["Crunchy Oats", "1 kg", "INR 349.50"],
     dict(name="Crunchy Oats", qty="1000", unit="g", price="349.50", currency="INR", mrp=None)),
]


def render_product(pkg, label_lines, font_name="dejavu_bold"):
    W, H = 1280, 720
    bg = shelf(W, H)
    img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    title, col = pkg
    rgb = tuple(int(c) for c in col[::-1])
    d.rounded_rectangle([380, 90, 760, 560], 24, fill=rgb)                       # package
    for k in range(6):
        d.ellipse([420 + k * 50, 400 + (k % 2) * 30, 470 + k * 50, 450 + (k % 2) * 30], fill=tuple(min(255, c + 60) for c in rgb))
    lum = sum(rgb) / 3
    d.text((570, 200), title, font=font("serif_bold", 52), fill=(255, 255, 255) if lum < 150 else (20, 20, 20), anchor="mm")
    d.rectangle([800, 360, 1210, 600], fill=(255, 255, 250), outline=(90, 90, 90), width=3)   # shelf price label
    n = max(1, len(label_lines))
    y = 360 + 240 / (n + 1)
    for i, line in enumerate(label_lines):
        size = 46 if i == 0 else 40
        f = font(font_name, size)
        while d.textlength(line, font=f) > 390 and size > 18:
            size -= 2
            f = font(font_name, size)
        d.text((1005, y), line, font=f, fill=(10, 10, 10), anchor="mm")
        y += 240 / (n + 1)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def gen_products(gt):
    out = SAMPLES / "products"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    entries = []
    for i, (pid, pkg, lines, truth) in enumerate(PRODUCTS):
        base = render_product(pkg, lines)
        f0 = out / f"{pid}_f0.jpg"
        f1 = out / f"{pid}_f1.jpg"
        cv2.imwrite(str(f0), base)
        cv2.imwrite(str(f1), noise(perspective(brightness(base, 0.9, 5), 0.05, i), 4))
        entries.append({"id": pid, "frames": [str(f0.relative_to(ROOT)), str(f1.relative_to(ROOT))],
                        "truth": {"expect": "read", **truth}, "synthetic": True})
        # hard variant: blurred + dark label (tests incorrect OCR handling)
        fh = out / f"{pid}_hard.jpg"
        cv2.imwrite(str(fh), noise(brightness(motion_blur(base, 13, 0), 0.6, 0), 8))
        entries.append({"id": pid + "_hard", "frames": [str(fh.relative_to(ROOT))], "truth": {"expect": "read", **truth},
                        "synthetic": True, "condition": "hard_blur_dark"})
    gt["products"] = entries


# --------------------------------------------------------------------------- audio
COMMANDS = {
    # intent: (train/dev phrasings, held-out test phrasings)
    "remember_parking": (["Remember where I parked.", "Remember my parking spot.", "Save my parking location."],
                         ["Please remember where I parked my car."]),
    "recall_parking": (["Where did I park my car?", "Where did I park?"], ["Where is my car parked?"]),
    "verify_parking": (["Is this where I parked?"], ["Is this my parking spot?"]),
    "clear_parking": (["Clear my parking location."], ["Forget where I parked."]),
    "register_object": (["Remember my work bottle on my study desk.", "Remember my wallet on the table."],
                        ["Remember my blue mug on the kitchen shelf."]),
    "scan_scene": (["Scan the kitchen shelf.", "Scan the study desk."], ["Look at the kitchen shelf."]),
    "recall_object": (["Where did I leave my work bottle?", "Where is my wallet?"], ["Where did I put my keys?"]),
    "recognize_object": (["Is this my bottle?", "Is this my work bottle?"], ["Is this my wallet?"]),
    "last_seen_object": (["When did you last see my bottle?"], ["When did you see my wallet?"]),
    "list_memories": (["What objects do you remember?"], ["What do you remember?"]),
    "forget_memory": (["Forget my work bottle."], ["Delete my wallet."]),
    "remember_product_price": (["Remember the price of this product."], ["Save the price of this."]),
    "compare_product_price": (["Is this cheaper than last time?"], ["Is this more expensive than last time?"]),
    "confirm": (["Yes.", "Yes, please.", "Okay."], ["Sure."]),
    "cancel": (["No.", "Cancel."], ["No, don't."]),
}
ENTITIES = {
    "Remember my work bottle on my study desk.": {"object": "work bottle", "location": "on your study desk"},
    "Remember my wallet on the table.": {"object": "wallet", "location": "on the table"},
    "Remember my blue mug on the kitchen shelf.": {"object": "blue mug", "location": "on the kitchen shelf"},
    "Scan the kitchen shelf.": {"location": "on the kitchen shelf"},
    "Scan the study desk.": {"location": "on the study desk"},
    "Look at the kitchen shelf.": {"location": "on the kitchen shelf"},
    "Where did I leave my work bottle?": {"object": "work bottle"},
    "Where is my wallet?": {"object": "wallet"},
    "Where did I put my keys?": {"object": "keys"},
    "Is this my bottle?": {"object": "bottle"},
    "Is this my work bottle?": {"object": "work bottle"},
    "Is this my wallet?": {"object": "wallet"},
    "When did you last see my bottle?": {"object": "bottle"},
    "When did you see my wallet?": {"object": "wallet"},
    "Forget my work bottle.": {"object": "work bottle"},
    "Delete my wallet.": {"object": "wallet"},
}


def norm_transcript(t):
    import re

    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower())).strip()


def gen_audio(gt, tts_model):
    from b_recall.audio.audio_capture import save_wav
    from b_recall.audio.speech_synthesis import PiperTTS

    out = SAMPLES / "audio"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tts = PiperTTS(tts_model)
    if not tts.available:
        print("Piper unavailable - audio samples skipped")
        return
    entries = []
    voices = [("normal", 1.0, 0.667), ("slow", 1.18, 0.5), ("fast", 0.88, 0.8)]
    k = 0
    for intent, (train, test) in COMMANDS.items():
        for split, phrases in (("dev", train), ("heldout", test)):
            for ph in phrases:
                for vname, ls, ns in voices:
                    for noise_db in (None, 20, 10):
                        if split == "dev" and noise_db == 10 and vname != "normal":
                            continue
                        from piper_tts import SynthesisConfig

                        data = b"".join(c.audio_int16_bytes for c in tts.voice.synthesize(ph, syn_config=SynthesisConfig(length_scale=ls, noise_scale=ns)))
                        a = np.frombuffer(data, "<i2").astype(np.float32) / 32768
                        a = np.concatenate([np.zeros(int(0.25 * tts.sr), np.float32), a, np.zeros(int(0.35 * tts.sr), np.float32)])
                        if noise_db is not None:      # background noise (pink-ish) at the given SNR
                            n = np.cumsum(rng.normal(0, 1, a.size)).astype(np.float32)
                            n = n - np.convolve(n, np.ones(200) / 200, mode="same")
                            n += rng.normal(0, 1, a.size).astype(np.float32)
                            p_sig = np.mean(a ** 2) + 1e-9
                            n *= math.sqrt(p_sig / (np.mean(n ** 2) * 10 ** (noise_db / 10)))
                            a = np.clip(a + n, -1, 1)
                        name = f"{k:03d}_{intent}_{split}_{vname}_{'clean' if noise_db is None else f'snr{noise_db}'}.wav"
                        save_wav(out / name, a, tts.sr)
                        entries.append({"path": f"samples/audio/{name}", "text": ph, "transcript": norm_transcript(ph),
                                        "intent": intent, "entities": ENTITIES.get(ph, {}), "split": split,
                                        "voice": vname, "snr_db": noise_db, "synthetic": True})
                        k += 1
    # story command files used by the end-to-end demos (normal voice, clean)
    story = {
        "remember_parking": "Remember where I parked.", "recall_parking": "Where did I park my car?",
        "verify_parking": "Is this where I parked?", "clear_parking": "Clear my parking location.",
        "register_bottle": "Remember my work bottle on my study desk.", "scan_kitchen": "Scan the kitchen shelf.",
        "recall_bottle": "Where did I leave my work bottle?", "is_this_bottle": "Is this my bottle?",
        "list_objects": "What objects do you remember?", "forget_bottle": "Forget my work bottle.",
        "last_seen_bottle": "When did you last see my bottle?", "remember_price": "Remember the price of this product.",
        "compare_price": "Is this cheaper than last time?", "yes": "Yes.", "no": "No.",
    }
    sd = out / "story"
    sd.mkdir()
    st = {}
    for key, ph in story.items():
        a, sr = tts.audio_array(ph)
        a = np.concatenate([np.zeros(int(0.25 * sr), np.float32), a, np.zeros(int(0.35 * sr), np.float32)])
        save_wav(sd / f"{key}.wav", a, sr)
        st[key] = {"path": f"samples/audio/story/{key}.wav", "text": ph, "transcript": norm_transcript(ph)}
    gt["audio"] = entries
    gt["audio_story"] = st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-audio", action="store_true")
    args = ap.parse_args()
    if not COIL.exists():
        raise SystemExit("COIL-100 not found: run 'python -m b_recall setup' (downloads data_cache/coil-100)")
    gt = {"_note": "Ground truth written by scripts/generate_samples.py. Never read by inference code.",
          "_licenses": {"coil-100": "Columbia Object Image Library, S. A. Nene, S. K. Nayar, H. Murase (1996); research use",
                        "wikimedia": "see samples/objects/real/ATTRIBUTION.json", "synthetic": "generated, CC0"}}
    gen_parking(gt)
    gen_objects(gt)
    gen_real(gt)
    gen_products(gt)
    if not args.skip_audio:
        gen_audio(gt, ROOT / "models" / "en_US-lessac-medium.onnx")
    elif (SAMPLES / "ground_truth.json").exists():   # keep previously generated audio ground truth
        old = json.loads((SAMPLES / "ground_truth.json").read_text())
        for k in ("audio", "audio_story"):
            if k in old:
                gt[k] = old[k]
    (SAMPLES / "ground_truth.json").write_text(json.dumps(gt, indent=1))
    n_img = sum(1 for _ in SAMPLES.rglob("*.jpg"))
    n_wav = sum(1 for _ in SAMPLES.rglob("*.wav"))
    print(f"samples written: {n_img} images, {n_wav} wav files -> {SAMPLES}")


if __name__ == "__main__":
    main()
