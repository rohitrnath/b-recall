"""Shared helpers for calibration / evaluation / benchmarks (real model inference)."""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

from b_recall.config import REPO_ROOT, load_settings
from b_recall.skills import object_memory as om
from b_recall.vision.preprocessing import center_crop, object_crop

S = load_settings()
REPORTS = REPO_ROOT / "reports"
RAW = REPORTS / "raw"


def gt() -> dict:
    return json.loads((REPO_ROOT / "samples" / "ground_truth.json").read_text())


def img(p):
    return cv2.imread(str(REPO_ROOT / p))


class ObjectModels:
    def __init__(self, threads=4, encoder="mobilenet_v3_small"):
        from b_recall.vision.detector import YoloV8Detector
        from b_recall.vision.embedder import MobileNetV3Embedder, TinyClipEmbedder

        self.det = YoloV8Detector(S.models_dir / S.get("detector.model"), threads=threads,
                                  conf=S.get("detector.conf_threshold"), iou_thr=S.get("detector.iou_threshold"))
        self.encoder = encoder
        if encoder == "tinyclip":
            self.emb = TinyClipEmbedder(S.models_dir / S.get("tinyclip.vision_model"), threads=threads)
        else:
            self.emb = MobileNetV3Embedder(S.models_dir / S.get("embedder.model"), threads=threads)
        self.ignore = set(S.get("detector.ignore_classes"))
        self._cache: dict = {}

    def vector(self, path, mode="yolo", name=""):
        """mode=yolo: detector-selected object crop (centre crop fallback); mode=center: guided centre crop only."""
        key = (str(path), mode, name)
        if key in self._cache:
            return self._cache[key]
        im = img(path)
        how = "guided_center_crop"
        if mode == "yolo":
            dets = self.det.detect(im)
            t, how = om.select_target(dets, name, im.shape, self.ignore)
            crop = object_crop(im, t.box) if t is not None else center_crop(im, 0.5)[0]
            if t is None:
                how = "guided_center_crop(fallback)"
        else:
            crop = center_crop(im, 0.5)[0]
        v = self.emb.embed(crop)
        self._cache[key] = (v, how)
        return v, how


def cal_key(encoder: str) -> str:
    return "object_matching" if encoder == "mobilenet_v3_small" else f"object_matching_{encoder}"


def suffix(encoder: str) -> str:
    return "" if encoder == "mobilenet_v3_small" else f"_{encoder}"


def owner_scores(gallery: dict, q: np.ndarray, n_refs: int = 3) -> dict:
    return {oid: max(float(q @ r) for r in refs[:n_refs]) for oid, refs in gallery.items()}


def env_info(threads=None) -> dict:
    import psutil

    info = {"cpu_model": "unknown", "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True), "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 2),
            "ram_available_gb": round(psutil.virtual_memory().available / 1e9, 2), "os": platform.platform(),
            "python": sys.version.split()[0], "threads": threads}
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        info["cpu_model"] = platform.processor()
    vers = {}
    for m in ["numpy", "onnxruntime", "ai_edge_litert", "vosk", "cv2", "piper", "scipy", "psutil"]:
        try:
            mod = __import__(m)
            vers[m] = getattr(mod, "__version__", "?")
        except Exception as e:
            vers[m] = f"unavailable ({e.__class__.__name__})"
    try:
        from importlib.metadata import version
        vers["piper-tts"] = version("piper-tts"); vers["ai-edge-litert"] = version("ai-edge-litert")
        vers["vosk"] = version("vosk")
    except Exception:
        pass
    info["libraries"] = vers
    try:
        info["load_average_1_5_15"] = os.getloadavg()
        info["note"] = "shared VM: other workloads may run concurrently; load average recorded at benchmark start"
    except OSError:
        pass
    return info


def save(name: str, obj) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p
