"""Image preprocessing: letterbox, quality assessment, perspective correction, crops."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def letterbox(img: np.ndarray, size: int = 640, color: int = 114):
    """Resize keeping aspect ratio and pad to size x size. Returns (img, ratio, (dx, dy))."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    dx, dy = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[dy:dy + nh, dx:dx + nw] = resized
    return out, r, (dx, dy)


@dataclass
class Quality:
    sharpness: float
    brightness: float
    contrast: float
    score: float
    acceptable: bool
    reasons: list


def assess_quality(img_bgr: np.ndarray, min_sharpness: float = 60.0, min_brightness: float = 40,
                   max_brightness: float = 225) -> Quality:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if g.shape[1] != 640:
        g = cv2.resize(g, (640, int(round(g.shape[0] * 640 / g.shape[1]))), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    bright = float(g.mean())
    contrast = float(g.std())
    reasons = []
    if sharp < min_sharpness:
        reasons.append("blurred")
    if bright < min_brightness:
        reasons.append("too_dark")
    if bright > max_brightness:
        reasons.append("too_bright")
    if contrast < 15:
        reasons.append("low_contrast")
    s_sharp = min(1.0, sharp / (3 * min_sharpness))
    s_bright = 1.0 - min(1.0, abs(bright - 128) / 128)
    score = float(0.7 * s_sharp + 0.3 * s_bright)
    return Quality(sharp, bright, contrast, score, not reasons, reasons)


def order_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def perspective_crop(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Rectify a (possibly skewed) text quadrilateral into an axis-aligned crop."""
    q = order_points(quad)
    w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    w, h = max(w, 2), max(h, 2)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    crop = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if h / max(w, 1) >= 1.5:
        crop = np.rot90(crop)
    return np.ascontiguousarray(crop)


def center_crop(img: np.ndarray, frac: float = 0.5) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Guided centre crop (the user is assumed to look at the object)."""
    h, w = img.shape[:2]
    cw, ch = int(w * frac), int(h * frac)
    x1, y1 = (w - cw) // 2, (h - ch) // 2
    return img[y1:y1 + ch, x1:x1 + cw].copy(), (x1, y1, x1 + cw, y1 + ch)


def crop_box(img: np.ndarray, box, pad: float = 0.08) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - pad * bw)); y1 = int(max(0, y1 - pad * bh))
    x2 = int(min(w, x2 + pad * bw)); y2 = int(min(h, y2 + pad * bh))
    return img[y1:y2, x1:x2].copy()


def object_crop(img: np.ndarray, box) -> np.ndarray:
    """Crop used for embedding: the detector box shrunk inwards (12 % sides, 8 % top, 4 % bottom) so the
    crop is dominated by the object rather than the surrounding background (measured on the story samples:
    target-vs-distractor separation improved vs. the padded box)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    xa, xb = int(max(0, x1 + 0.12 * bw)), int(min(w, x2 - 0.12 * bw))
    ya, yb = int(max(0, y1 + 0.08 * bh)), int(min(h, y2 - 0.04 * bh))
    if xb - xa < 8 or yb - ya < 8:
        return crop_box(img, box, 0.0)
    return img[ya:yb, xa:xb].copy()
