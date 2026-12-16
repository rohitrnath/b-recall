"""Live desktop mode: webcam + push-to-talk microphone (or typed commands), with an OpenCV HUD.

    python -m b_recall live [--camera 0] [--push-to-talk] [--threads 4] [--db path]

* The camera is opened only when a tool needs frames (privacy: camera off by default).
* With --push-to-talk the microphone is recorded (optional 'sounddevice' package) and decoded by Vosk.
  Without it, commands are typed on stdin and the HUD marks them "typed" (ASR is skipped, not faked).
* If no display is available (headless box), HUD frames are written to outputs/live/ instead of shown.
* If the webcam cannot be opened, live mode says so and continues; vision commands then answer that no frame was
  captured. Nothing is mocked.
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from b_recall.config import REPO_ROOT, load_settings


def _camera_available(index: int) -> bool:
    cap = cv2.VideoCapture(index)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return bool(ok)


def _display_available() -> bool:
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.name == "nt"):
        return False
    try:  # opencv-python-headless has no GUI backend
        cv2.namedWindow("B Recall")
        return True
    except cv2.error:
        return False


def run_live(camera_index: int = 0, push_to_talk: bool = False, threads: int = 4, db: str | None = None) -> int:
    import psutil

    from b_recall.agent.orchestrator import Orchestrator
    from b_recall.audio.speech_synthesis import play_wav
    from b_recall.ui.overlay import hud
    from b_recall.vision.camera import OpenCVCamera, ReplayCamera

    s = load_settings()
    if _camera_available(camera_index):
        cam = OpenCVCamera(camera_index)
        print(f"[live] webcam {camera_index} available (opened only on demand)")
    else:
        cam = ReplayCamera([])
        print(f"[live] WARNING: webcam {camera_index} could not be opened; vision commands will report no frame.")
    show = _display_available()
    out = REPO_ROOT / "outputs" / "live"
    out.mkdir(parents=True, exist_ok=True)
    if not show:
        print(f"[live] no display detected; HUD frames are written to {out}")
    o = Orchestrator(s, db, cam, threads=threads, tts=True, out_dir=out / "wav",
                     event_log=out / "execution_log.jsonl")
    proc = psutil.Process()
    print("[live] ready. Commands: 'Remember where I parked', 'Where did I park my car?', 'Remember this as my "
          "work bottle', 'Is this my work bottle?', 'Remember this price', 'Compare this price', 'yes' / 'no'. "
          "Type 'quit' to exit.")
    try:
        while True:
            try:
                if push_to_talk:
                    from b_recall.audio.audio_capture import record_push_to_talk, save_wav
                    audio, sr = record_push_to_talk()
                    tmp = Path(tempfile.mkdtemp()) / "cmd.wav"
                    save_wav(tmp, audio, sr)
                    tr = o.handle_audio(tmp)
                    source = "microphone"
                else:
                    text = input("you> ").strip()
                    if not text:
                        continue
                    if text.lower() in ("quit", "exit", "q"):
                        break
                    tr = o.handle_text(text)
                    source = "typed (ASR skipped)"
            except (EOFError, KeyboardInterrupt):
                break
            print(f"b-recall> {tr.response}")
            print(f"          intent={tr.intent} models={tr.models_invoked} first-audio={tr.compute_ms:.0f} ms")
            if tr.output_wav:
                play_wav(tr.output_wav)
            frame = getattr(cam, "last_frame", None)
            base = frame if frame is not None else np.zeros((720, 960, 3), np.uint8)
            info = {"transcript": f"{tr.transcript}  [{source}]", "intent": tr.intent, "state": tr.state.get("state", ""),
                    "models": tr.models_invoked, "backend": f"CPU ({threads} threads)",
                    "similarity": tr.extra.get("similarity", "-"), "memory": tr.extra.get("memory", "-"),
                    "response": tr.response, "stages": {k: round(v, 1) for k, v in tr.stages_ms.items()},
                    "e2e_ms": round(tr.compute_ms, 1), "cpu_percent": psutil.cpu_percent(),
                    "rss_mb": round(proc.memory_info().rss / 2**20)}
            img = hud(base, info)
            if show:
                cv2.imshow("B Recall", img)
                cv2.waitKey(1)
            else:
                cv2.imwrite(str(out / f"hud_{int(time.time() * 1000)}.jpg"), img)
    finally:
        o.close()
        if show:
            cv2.destroyAllWindows()
    return 0
