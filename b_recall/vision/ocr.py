"""PP-OCRv5 mobile text detection (DB) + English recognition (CTC) on ONNX Runtime CPU.

Models: ch_PP-OCRv5_det_mobile.onnx (PaddleOCR PP-OCRv5_mobile_det, ONNX export by RapidOCR)
        en_PP-OCRv5_rec_mobile.onnx (PaddleOCR en_PP-OCRv5_mobile_rec, ONNX export by RapidOCR)
Pre/post-processing re-implemented here (DBPostProcess + CTCLabelDecode semantics)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import pyclipper

from b_recall.runtime import create_backend
from b_recall.vision.preprocessing import order_points, perspective_crop


@dataclass
class OcrLine:
    text: str
    confidence: float
    box: list            # 4 x [x, y] in original image coordinates
    det_score: float = 0.0
    char_probs: list = field(default_factory=list)

    @property
    def height(self) -> float:
        b = np.asarray(self.box)
        return float(max(np.linalg.norm(b[0] - b[3]), np.linalg.norm(b[1] - b[2])))

    @property
    def center(self) -> tuple[float, float]:
        b = np.asarray(self.box)
        return float(b[:, 0].mean()), float(b[:, 1].mean())


class TextDetector:
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model_path, threads=1, limit_side=960, thresh=0.3, box_thresh=0.5,
                 unclip_ratio=1.6, min_size=3):
        self.backend = create_backend(model_path, threads=threads)
        self.input_name = self.backend.inputs()[0].name
        self.limit_side, self.thresh, self.box_thresh = limit_side, thresh, box_thresh
        self.unclip_ratio, self.min_size = unclip_ratio, min_size

    def preprocess(self, img_bgr, limit_side=None):
        h, w = img_bgr.shape[:2]
        r = min(1.0, (limit_side or self.limit_side) / max(h, w))
        nh = max(32, int(round(h * r / 32)) * 32)
        nw = max(32, int(round(w * r / 32)) * 32)
        x = cv2.resize(img_bgr, (nw, nh)).astype(np.float32) / 255.0
        x = (x - self.MEAN) / self.STD
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), (h / nh, w / nw)

    def infer(self, x):
        return self.backend.run({self.input_name: x})[0]

    def _unclip(self, box):
        poly = np.asarray(box)
        area = cv2.contourArea(poly.astype(np.float32))
        length = cv2.arcLength(poly.astype(np.float32), True)
        if length == 0:
            return None
        dist = area * self.unclip_ratio / length
        off = pyclipper.PyclipperOffset()
        off.AddPath([tuple(map(int, p)) for p in poly], pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        res = off.Execute(dist)
        if not res:
            return None
        return np.array(res[0], dtype=np.float32)

    def postprocess(self, prob, scale):
        p = prob[0, 0]
        bitmap = (p > self.thresh).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes, scores = [], []
        sh, sw = scale
        for c in contours[:1000]:
            rect = cv2.minAreaRect(c)
            if min(rect[1]) < self.min_size:
                continue
            mask = np.zeros_like(bitmap)
            cv2.fillPoly(mask, [c.reshape(-1, 2)], 1)
            score = float(p[mask.astype(bool)].mean()) if mask.any() else 0.0
            if score < self.box_thresh:
                continue
            expanded = self._unclip(cv2.boxPoints(rect))
            if expanded is None:
                continue
            rect2 = cv2.minAreaRect(expanded)
            if min(rect2[1]) < self.min_size + 2:
                continue
            box = order_points(cv2.boxPoints(rect2))
            box[:, 0] = np.clip(box[:, 0] * sw, 0, p.shape[1] * sw)
            box[:, 1] = np.clip(box[:, 1] * sh, 0, p.shape[0] * sh)
            boxes.append(box)
            scores.append(score)
        order = sorted(range(len(boxes)), key=lambda i: (round(boxes[i][:, 1].min() / 10), boxes[i][:, 0].min()))
        return [boxes[i] for i in order], [scores[i] for i in order]


class TextRecognizer:
    def __init__(self, model_path, threads=1, height=48, max_width=1280):
        self.backend = create_backend(model_path, threads=threads)
        self.input_name = self.backend.inputs()[0].name
        meta = self.backend.metadata()
        chars = meta["character"].split("\n")
        if chars and chars[-1] == "":
            chars = chars[:-1]
        n_out = int(self.backend.outputs()[0].shape[-1])
        self.vocab = ["<blank>"] + chars
        while len(self.vocab) < n_out:     # PaddleOCR use_space_char=True appends ' '
            self.vocab.append(" ")
        self.height, self.max_width = height, max_width

    def preprocess(self, crop_bgr):
        h, w = crop_bgr.shape[:2]
        nw = int(min(self.max_width, max(16, math.ceil(self.height * w / max(h, 1)))))
        x = cv2.resize(crop_bgr, (nw, self.height)).astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def infer(self, x):
        return self.backend.run({self.input_name: x})[0]

    def decode(self, probs):
        p = probs[0]
        idx = p.argmax(1)
        mx = p.max(1)
        chars, confs = [], []
        prev = -1
        for i, (k, c) in enumerate(zip(idx, mx)):
            if k != prev and k != 0:
                chars.append(self.vocab[k]); confs.append(float(c))
            prev = k
        text = "".join(chars).strip()
        return text, (float(np.mean(confs)) if confs else 0.0), confs

    def recognize(self, crop_bgr):
        return self.decode(self.infer(self.preprocess(crop_bgr)))


class OcrEngine:
    def __init__(self, det_path, rec_path, threads=1, profiler=None, min_conf=0.5, **det_kw):
        self.det = TextDetector(det_path, threads=threads, **det_kw)
        self.rec = TextRecognizer(rec_path, threads=threads)
        self.profiler = profiler
        self.min_conf = min_conf

    def _p(self, name, t0):
        if self.profiler is not None:
            self.profiler.add(name, (time.perf_counter_ns() - t0) / 1e6)

    def run(self, img_bgr, *, limit_side=None) -> list[OcrLine]:
        t0 = time.perf_counter_ns()
        x, scale = self.det.preprocess(img_bgr, limit_side)
        prob = self.det.infer(x)
        self._p("ocr_text_detection", t0)
        t0 = time.perf_counter_ns()
        boxes, scores = self.det.postprocess(prob, scale)
        self._p("ocr_postprocessing", t0)
        lines = []
        t0 = time.perf_counter_ns()
        for b, s in zip(boxes, scores):
            crop = perspective_crop(img_bgr, b)            # perspective correction
            text, conf, cp = self.rec.recognize(crop)
            if text and conf >= self.min_conf:
                lines.append(OcrLine(text, conf, b.tolist(), s, cp))
        self._p("ocr_text_recognition", t0)
        return lines
