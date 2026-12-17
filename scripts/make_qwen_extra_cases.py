"""Adds frozen extra cases missing from the original fixtures: glare on parking signs and on a price label.
Deterministic (seeded OpenCV overlays on existing synthetic frames). Output: samples/qwen_extra_cases.json."""
import json
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(7)


def glare(img, strength=0.85):
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    for _ in range(2):
        cx, cy = rng.integers(int(w * 0.3), int(w * 0.7)), rng.integers(int(h * 0.25), int(h * 0.75))
        ax, ay = rng.integers(w // 10, w // 5), rng.integers(h // 12, h // 6)
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), float(rng.integers(0, 180)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=w / 40)
        out = out * (1 - strength * mask[..., None]) + 255 * strength * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


gt = json.loads((R / "samples" / "ground_truth.json").read_text())
pk = {e["id"]: e for e in gt["parking"]}
pr = {e["id"]: e for e in gt["products"]}
out = {"_note": "Added for the Qwen comparison (glare). Frozen before evaluation; synthetic, CC0.", "parking": [], "products": []}
for sid in ["p04_p3_d_118/normal", "p10_b4_g_116/normal", "p11_p1_h_064/normal"]:
    e = pk[sid]
    d = R / "samples" / "parking_extra" / sid.split("/")[0] / "glare"
    d.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, f in enumerate(e["frames"]):
        p = d / f"f{i}_glare.jpg"
        cv2.imwrite(str(p), glare(cv2.imread(str(R / f))), [cv2.IMWRITE_JPEG_QUALITY, 90])
        frames.append(str(p.relative_to(R)))
    out["parking"].append({"id": sid.split("/")[0] + "/glare", "sign": e["sign"], "condition": "glare", "frames": frames,
                           "truth": e["truth"], "synthetic": True})
for pid in ["pr11_sunrise_tea_180", "pr13_daily_milk"]:
    e = pr[pid]
    d = R / "samples" / "products_extra"
    d.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, f in enumerate(e["frames"]):
        p = d / f"{pid}_glare_f{i}.jpg"
        cv2.imwrite(str(p), glare(cv2.imread(str(R / f)), 0.6), [cv2.IMWRITE_JPEG_QUALITY, 90])
        frames.append(str(p.relative_to(R)))
    out["products"].append({"id": pid + "_glare", "frames": frames, "truth": e["truth"], "synthetic": True})
(R / "samples" / "qwen_extra_cases.json").write_text(json.dumps(out, indent=1))
print(len(out["parking"]), "parking +", len(out["products"]), "product glare cases")
