"""Camera / image acquisition. Live OpenCV camera and headless replay sources.

Every source counts its activations so tests can prove that recall-only commands
never turn the camera on.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray            # BGR uint8
    captured_at: float           # unix seconds (capture timestamp)
    source: str
    acquire_ms: float = 0.0
    decode_ms: float = 0.0


class CameraSource:
    activations: int = 0

    def capture(self, n: int = 1) -> list[Frame]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class ReplayCamera(CameraSource):
    """Replays a fixed list of image files (or video frames). The list stands in for
    what the glasses camera would see when the agent asks for frames."""

    def __init__(self, paths: list[str | Path] | None = None, clock=time.time):
        self.paths = [Path(p) for p in (paths or [])]
        self.activations = 0
        self.clock = clock
        self.age_s = 0.0          # test hook: replayed frames carry a capture time this many seconds old

    def set_view(self, paths: list[str | Path]) -> None:
        self.paths = [Path(p) for p in paths]

    def capture(self, n: int = 1) -> list[Frame]:
        self.activations += 1
        out: list[Frame] = []
        sel = self.paths[:n] if n else self.paths
        for p in sel:
            t0 = time.perf_counter_ns()
            if p.suffix.lower() in {".mp4", ".avi", ".mov"}:
                out.extend(_video_frames(p, n - len(out), self.clock))
                continue
            buf = np.fromfile(str(p), dtype=np.uint8)          # acquisition (file read)
            t1 = time.perf_counter_ns()
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)            # decoding
            t2 = time.perf_counter_ns()
            if img is None:
                continue
            out.append(Frame(img, self.clock() - self.age_s, str(p), (t1 - t0) / 1e6, (t2 - t1) / 1e6))
        return out


def _video_frames(path: Path, n: int, clock) -> list[Frame]:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = np.linspace(0, total - 1, max(1, n)).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        t0 = time.perf_counter_ns()
        ok, img = cap.read()
        if ok:
            frames.append(Frame(img, clock(), f"{path}#{i}", (time.perf_counter_ns() - t0) / 1e6, 0.0))
    cap.release()
    return frames


class OpenCVCamera(CameraSource):
    """One on-demand camera request at a time. A stuck driver cannot spawn unlimited workers."""
    def __init__(self, index=0, width=1280, height=720, clock=time.time, timeout_s=3.0):
        import threading

        self.index, self.width, self.height = index, width, height
        self.clock, self.timeout_s = clock, timeout_s
        self.activations = 0
        self.last_frame = None
        self._busy = threading.Lock()
        self._closed = threading.Event()

    def capture(self, n=1, gap_s=0.08):
        import threading

        self.activations += 1
        self.last_frame = None
        if self._closed.is_set() or not self._busy.acquire(blocking=False):
            return []
        done, cancelled = threading.Event(), threading.Event()
        result = []

        def read():
            cap = None
            try:
                cap = cv2.VideoCapture(self.index)
                if not cap.isOpened():
                    return
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for i in range(n + 3):  # discard initial auto-exposure frames
                    if cancelled.is_set() or self._closed.is_set():
                        return
                    t = time.perf_counter_ns()
                    ok, img = cap.read()
                    if i >= 3 and ok and img is not None:
                        result.append(Frame(img, self.clock(), f"camera:{self.index}",
                                            (time.perf_counter_ns() - t) / 1e6))
                    if 3 <= i < n + 2 and cancelled.wait(gap_s):
                        return
            except (cv2.error, OSError, RuntimeError):
                result.clear()
            finally:
                try:
                    if cap is not None:
                        cap.release()
                finally:
                    self._busy.release()
                    done.set()

        threading.Thread(target=read, name="camera-burst", daemon=True).start()
        if not done.wait(self.timeout_s):
            cancelled.set()
            return []
        if result:
            self.last_frame = result[-1].image
        return result

    def close(self):
        self._closed.set()
        self.last_frame = None
