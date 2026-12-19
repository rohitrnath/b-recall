"""MobileNetV3-Small image embedder (MediaPipe, float32 TFLite) on LiteRT CPU.

Contract (from the model metadata): input [1,224,224,3] float32 RGB in [0,1];
output [1,1024] float32 feature vector. We L2-normalise and use cosine similarity."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from b_recall.runtime import create_backend

ENCODER_ID = "mediapipe/mobilenet_v3_small/float32/1"


def l2n(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def square_pad(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, img.shape[2])
    color = [int(c) for c in np.median(border, axis=0)]
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=color)


class MobileNetV3Embedder:
    encoder_id = ENCODER_ID
    version = "1"

    def __init__(self, model_path: str | Path, threads: int = 1, profiler=None):
        self.backend = create_backend(model_path, threads=threads)
        inp = self.backend.inputs()[0]
        out = self.backend.outputs()[0]
        self.size = int(inp.shape[1])
        self.dim = int(out.shape[-1])
        self.input_name = inp.name
        self.profiler = profiler

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        sq = square_pad(crop_bgr)
        x = cv2.resize(sq, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(x[None])

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        x = self.preprocess(crop_bgr)
        t0 = time.perf_counter_ns()
        v = self.backend.run({self.input_name: x})[0][0]
        if self.profiler is not None:
            self.profiler.add("embedding_extraction", (time.perf_counter_ns() - t0) / 1e6)
        return l2n(v)


def encoder_spec(settings) -> tuple[str, int]:
    return ENCODER_ID, 1024


def make_embedder(settings, threads: int = 1, profiler=None):
    return MobileNetV3Embedder(settings.models_dir / settings.get("embedder.model"), threads=threads, profiler=profiler)
