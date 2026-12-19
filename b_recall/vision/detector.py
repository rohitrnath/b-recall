"""COCO detector backends. Boxes are always returned in original-image coordinates."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from b_recall.runtime import create_backend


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


class _YoloDetector:
    def _p(self, name, t0):
        if self.profiler is not None:
            self.profiler.add(name, (time.perf_counter_ns() - t0) / 1e6)

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.backend.run({self.input_name: x})[0]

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


DEFAULT_DETECTOR = "yolox-s"
_COCO = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|"
    "parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|backpack|umbrella|"
    "handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|"
    "surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|"
    "broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|"
    "mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|"
    "teddy bear|hair drier|toothbrush"
).split("|")


def coco80() -> dict:
    return dict(enumerate(_COCO))


class YoloXDetector(_YoloDetector):
    """Megvii 0.1.1rc0 ONNX exports. Decode raw, anchor-free P3/P4/P5 outputs."""

    def __init__(self, model_path, threads=1, conf=.35, iou_thr=.45, max_det=50, profiler=None):
        self.backend = create_backend(model_path, threads=threads)
        inp, out = self.backend.inputs()[0], self.backend.outputs()[0]
        self.size = inp.shape[-1]
        if self.size not in (416, 640) or list(inp.shape) != [1, 3, self.size, self.size]:
            raise ValueError(f"Unsupported YOLOX input {inp.shape}")
        self.input_name, self.names = inp.name, coco80()
        self.conf, self.iou_thr, self.max_det, self.profiler = conf, iou_thr, max_det, profiler
        grids, strides = [], []
        for stride in (8, 16, 32):
            side = self.size // stride
            y, x = np.mgrid[:side, :side]
            grids.append(np.stack([x, y], axis=-1).reshape(-1, 2))
            strides.append(np.full((side * side, 1), stride, dtype=np.float32))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides)
        if list(out.shape) != [1, len(self.grid), 85]:
            raise ValueError(f"Unsupported YOLOX output {out.shape}")

    def preprocess(self, img_bgr):
        # Megvii uses BGR in [0,255] with padding only to the right and below.
        h, w = img_bgr.shape[:2]
        r = self.size / max(h, w)
        nh, nw = max(1, int(h * r)), max(1, int(w * r))
        padded = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32), r, (0, 0)

    def postprocess(self, out, r, pad, shape):
        rows = out[0]
        # Objectness and conditional class probabilities are already sigmoid outputs.
        idx = np.flatnonzero(rows[:, 4] >= self.conf)
        scores = rows[idx, 4:5] * rows[idx, 5:]
        cls = scores.argmax(axis=1)
        score = scores[np.arange(len(idx)), cls]
        passed = score >= self.conf
        idx, score, cls = idx[passed], score[passed], cls[passed]
        if not len(idx):
            return []
        centers = (rows[idx, :2] + self.grid[idx]) * self.strides[idx]
        half = np.exp(rows[idx, 2:4]) * self.strides[idx] / 2
        boxes = np.concatenate([centers - half, centers + half], axis=1) / r
        h, w = shape[:2]
        result = []
        for i in classwise_nms(boxes, score, cls, self.iou_thr):
            box = np.clip(boxes[i], 0, [w, h, w, h])
            if box[2] > box[0] and box[3] > box[1]:
                label = int(cls[i])
                result.append(Detection(tuple(map(float, box)), float(score[i]), label, self.names[label]))
                if len(result) >= self.max_det:
                    break
        return result


def make_detector(settings, threads: int = 1, profiler=None):
    path = settings.models_dir / settings.get("detector.model")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m b_recall setup")
    model = YoloXDetector(path, threads=threads, conf=settings.get("detector.conf_threshold"),
                          iou_thr=settings.get("detector.iou_threshold"),
                          max_det=settings.get("detector.max_detections"), profiler=profiler)
    model.name = DEFAULT_DETECTOR
    return model
