"""YOLOv8n ONNX detector (CPU EP). Output contract verified: output0 [1, 84, 8400]
= 4 box coords (cx, cy, w, h in 640-letterbox pixels) + 80 COCO class scores (already sigmoid)."""
from __future__ import annotations

import ast
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from b_recall.runtime import create_backend
from b_recall.vision.preprocessing import letterbox


@dataclass
class Detection:
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in original image pixels
    score: float
    class_id: int
    label: str

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][ov <= iou_thr]
    return keep


def classwise_nms(boxes, scores, classes, iou_thr) -> list[int]:
    keep: list[int] = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        keep.extend(idx[k] for k in nms(boxes[idx], scores[idx], iou_thr))
    return sorted(keep, key=lambda i: -scores[i])


class YoloV8Detector:
    def __init__(self, model_path: str | Path, threads: int = 1, conf: float = 0.25, iou_thr: float = 0.45,
                 max_det: int = 50, size: int = 640, profiler=None):
        self.backend = create_backend(model_path, threads=threads)
        meta = self.backend.metadata() if hasattr(self.backend, "metadata") else {}
        self.names = ast.literal_eval(meta["names"]) if "names" in meta else {i: str(i) for i in range(80)}
        inp = self.backend.inputs()[0]
        out = self.backend.outputs()[0]
        assert inp.shape[1:] == [3, size, size], f"unexpected input {inp.shape}"
        assert out.shape[1] == 4 + len(self.names), f"unexpected output {out.shape}"
        self.input_name = inp.name
        self.conf, self.iou_thr, self.max_det, self.size = conf, iou_thr, max_det, size
        self.profiler = profiler

    def _p(self, name, t0):
        if self.profiler is not None:
            self.profiler.add(name, (time.perf_counter_ns() - t0) / 1e6)

    def preprocess(self, img_bgr: np.ndarray):
        lb, r, pad = letterbox(img_bgr, self.size)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0   # RGB, [0,1]
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])                    # NCHW
        return x, r, pad

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.backend.run({self.input_name: x})[0]

    def postprocess(self, out: np.ndarray, r: float, pad, shape) -> list[Detection]:
        p = out[0].T                                     # [8400, 84]
        cls_scores = p[:, 4:]
        cls = cls_scores.argmax(1)
        sc = cls_scores[np.arange(len(cls)), cls]
        m = sc >= self.conf
        if not m.any():
            return []
        p, cls, sc = p[m], cls[m], sc[m]
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        keep = classwise_nms(boxes, sc, cls, self.iou_thr)[: self.max_det]
        H, W = shape[:2]
        dets = []
        for i in keep:
            b = boxes[i].copy()
            b[[0, 2]] = (b[[0, 2]] - pad[0]) / r          # undo letterbox
            b[[1, 3]] = (b[[1, 3]] - pad[1]) / r
            b = np.clip(b, 0, [W, H, W, H])
            dets.append(Detection(tuple(float(v) for v in b), float(sc[i]), int(cls[i]), self.names[int(cls[i])]))
        return dets

    def detect(self, img_bgr: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter_ns()
        x, r, pad = self.preprocess(img_bgr)
        self._p("det_preprocess", t0)
        t0 = time.perf_counter_ns()
        out = self.infer(x)
        self._p("object_detection", t0)
        t0 = time.perf_counter_ns()
        dets = self.postprocess(out, r, pad, img_bgr.shape)
        self._p("nms", t0)
        return dets
