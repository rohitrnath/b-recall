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


# ---------------------------------------------------------------------------------------------------------------
# Alternative detectors (docs/Detector_Comparison.md). All run on ONNX Runtime CPU through the same backend layer.
#   yolo_raw     : YOLOv8/YOLO11 head [1, 84, 8400] -> class-wise NMS (YoloV8Detector above)
#   ultra_e2e    : Ultralytics YOLO26 end-to-end head [1, N, 6] = x1,y1,x2,y2 (letterbox px), score, class; NMS-free
#   ultra_rtdetr : Ultralytics RT-DETR [1, 300, 6] = cx,cy,w,h (normalised, stretched 640 input), score, class; NMS-free
#   hf_detr      : transformers D-FINE / RT-DETRv2: logits [1, Q, 80] (sigmoid) + pred_boxes [1, Q, 4] cxcywh normalised;
#                  input = bilinear stretch to 640x640, RGB / 255, no mean/std (RTDetrImageProcessor config); NMS-free
DETECTORS = {
    "yolov8n": ("yolov8n.onnx", "yolo_raw"),
    "yolo11n": ("detectors/yolo11n.onnx", "yolo_raw"),
    "yolo26n": ("detectors/yolo26n.onnx", "ultra_e2e"),
    "yolo26s": ("detectors/yolo26s.onnx", "ultra_e2e"),
    "rtdetr-l": ("detectors/rtdetr-l.onnx", "ultra_rtdetr"),
    "dfine-n": ("detectors/dfine-n.onnx", "hf_detr"),
    "rtdetrv2-s": ("detectors/rtdetrv2-s.onnx", "hf_detr"),
}
COCO80 = None


def coco80() -> dict:
    global COCO80
    if COCO80 is None:
        from b_recall.config import load_settings

        b = create_backend(load_settings().models_dir / "yolov8n.onnx", threads=1)
        COCO80 = ast.literal_eval(b.metadata()["names"])
    return COCO80


class NmsFreeDetector:
    """Ultralytics end-to-end (YOLO26), Ultralytics RT-DETR and transformers DETR-family models: no NMS."""

    def __init__(self, model_path, kind: str, threads: int = 1, conf: float = 0.25, max_det: int = 50, size: int = 640,
                 profiler=None, **_):
        self.backend = create_backend(model_path, threads=threads)
        self.kind = kind
        meta = self.backend.metadata() if hasattr(self.backend, "metadata") else {}
        self.names = ast.literal_eval(meta["names"]) if "names" in meta else coco80()
        self.inputs = [i.name for i in self.backend.inputs()]
        self.conf, self.max_det, self.size, self.profiler = conf, max_det, size, profiler

    _p = YoloV8Detector._p

    def preprocess(self, img):
        if self.kind == "ultra_e2e":
            lb, r, pad = letterbox(img, self.size)
        else:
            lb, r, pad = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR), None, None
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), r, pad

    def infer(self, x):
        return self.backend.run({self.inputs[0]: x})

    def postprocess(self, outs, r, pad, shape):
        H, W = shape[:2]
        if self.kind == "hf_detr":
            logits, boxes = outs[0][0], outs[1][0]
            prob = 1.0 / (1.0 + np.exp(-logits))
            flat = prob.ravel()
            k = min(300, flat.size)
            idx = np.argpartition(-flat, k - 1)[:k]
            idx = idx[np.argsort(-flat[idx])]
            sc, q, cls = flat[idx], idx // prob.shape[1], idx % prob.shape[1]
            cxcywh = boxes[q]
        else:
            o = outs[0][0]
            o = o[np.argsort(-o[:, 4])]
            sc, cls = o[:, 4], o[:, 5].astype(int)
            cxcywh = o[:, :4]
        m = sc >= self.conf
        sc, cls, b = sc[m][: self.max_det], cls[m][: self.max_det], cxcywh[m][: self.max_det].astype(np.float64)
        if self.kind == "ultra_e2e":                       # x1y1x2y2 in letterbox pixels
            b[:, [0, 2]] = (b[:, [0, 2]] - pad[0]) / r
            b[:, [1, 3]] = (b[:, [1, 3]] - pad[1]) / r
        else:                                              # normalised cxcywh of the stretched image
            cx, cy, w, h = b[:, 0] * W, b[:, 1] * H, b[:, 2] * W, b[:, 3] * H
            b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        b = np.clip(b, 0, [W, H, W, H])
        return [Detection(tuple(float(v) for v in bb), float(s), int(c), self.names.get(int(c), str(int(c))))
                for bb, s, c in zip(b, sc, cls)]

    def detect(self, img):
        t0 = time.perf_counter_ns()
        x, r, pad = self.preprocess(img)
        self._p("det_preprocess", t0)
        t0 = time.perf_counter_ns()
        outs = self.infer(x)
        self._p("object_detection", t0)
        t0 = time.perf_counter_ns()
        dets = self.postprocess(outs, r, pad, img.shape)
        self._p("nms", t0)                                  # post-processing stage (no NMS for these models)
        return dets


def make_detector(settings, threads: int = 1, profiler=None, name: str | None = None, conf=None, iou_thr=None,
                  max_det=None):
    """Detector factory: settings detector.type (default yolov8n) or an explicit name from DETECTORS."""
    name = name or settings.get("detector.type") or "yolov8n"
    rel, kind = DETECTORS[name]
    if name == "yolov8n":
        rel = settings.get("detector.model") or rel
    path = settings.models_dir / rel
    if not path.exists():
        raise FileNotFoundError(f"detector weights missing: {path} (see scripts/export_detectors.py)")
    conf = settings.get("detector.conf_threshold") if conf is None else conf
    iou_thr = settings.get("detector.iou_threshold") if iou_thr is None else iou_thr
    max_det = settings.get("detector.max_detections") if max_det is None else max_det
    if kind == "yolo_raw":
        d = YoloV8Detector(path, threads=threads, conf=conf, iou_thr=iou_thr, max_det=max_det, profiler=profiler)
    else:
        d = NmsFreeDetector(path, kind, threads=threads, conf=conf, max_det=max_det, profiler=profiler)
    d.name = name
    return d
