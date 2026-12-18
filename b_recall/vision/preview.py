"""One camera owner for both preview and on-demand agent snapshots."""
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from b_recall.vision.camera import CameraSource, Frame


class PreviewCamera(CameraSource):
    """Latest frame wins. Tool calls sample distinct new frames without pausing the reader."""

    def __init__(self, index=0, file=None, timeout=3.0):
        self.index = index
        self.file = Path(file).resolve(strict=True) if file else None
        self.still = None
        if self.file:
            if not self.file.is_file():
                raise ValueError("Choose a local image or video file")
            if self.file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                self.still = cv2.imdecode(np.fromfile(self.file, dtype=np.uint8), cv2.IMREAD_COLOR)
                if self.still is None:
                    raise ValueError("Could not decode the preview image")
            elif self.file.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
                raise ValueError("Unsupported preview file type")
        self.source = "Replay" if self.file else f"Camera {index}"
        self.timeout = timeout
        self.activations = 0   # Tool requests only. Preview runs continuously.
        self.done = threading.Event()
        self.changed = threading.Condition()
        self._seq = 0
        self._stamp = 0.0
        self._frame = None
        self._thread = threading.Thread(target=self._read, name="preview-camera", daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self.done.set()
        with self.changed:
            self._frame = None
            self.changed.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def latest(self):
        with self.changed:
            return self._seq, self._frame if time.monotonic() - self._stamp < 1.0 else None

    def capture(self, n=1, gap_s=0.08):
        self.activations += 1
        deadline = time.monotonic() + self.timeout
        frames = []
        with self.changed:
            seq, after = self._seq, time.monotonic()
            while len(frames) < n and not self.done.is_set():
                if self._seq != seq and self._frame is not None and self._stamp >= after:
                    frames.append(self._frame)
                    seq, after = self._seq, self._stamp + gap_s
                    if self.still is not None:
                        break  # one image is one piece of evidence
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.changed.wait(remaining)
        return [] if self.done.is_set() else frames

    def _read(self):
        while not self.done.is_set():
            cap = None
            try:
                period = 1 / 15
                if self.still is None:
                    cap = cv2.VideoCapture(str(self.file) if self.file else self.index)
                    if not cap.isOpened():
                        raise OSError("Camera unavailable")
                    if self.file:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        period = 1 / fps if 1 <= fps <= 120 else 1 / 30
                    else:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        period = 0
                while not self.done.is_set():
                    start = time.monotonic()
                    if cap is None:
                        image = self.still
                    else:
                        ok, image = cap.read()
                        if not ok and self.file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, image = cap.read()
                        if not ok or image is None or not image.size:
                            break
                    now = time.monotonic()
                    with self.changed:
                        if self.done.is_set():
                            return
                        self._frame = Frame(image, time.time(), self.source, (now - start) * 1000)
                        self._stamp = now
                        self._seq += 1
                        self.changed.notify_all()
                    self.done.wait(max(0, period - (now - start)))
            except (OSError, cv2.error, RuntimeError):
                pass  # leave the UI active so a reconnected camera can be opened
            finally:
                with self.changed:
                    self._frame = None
                    self.changed.notify_all()
                if cap is not None:
                    cap.release()
            self.done.wait(1.)
