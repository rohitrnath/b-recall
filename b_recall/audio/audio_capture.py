"""Audio I/O: WAV loading, resampling to the ASR rate, PCM16 conversion, push-to-talk mic capture."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


class MicGate:
    """Shared flag: while TTS plays, the microphone input is discarded (feedback prevention)."""
    muted = threading.Event()


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return a.mean(axis=1), int(sr)            # mono


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    from math import gcd

    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)   # polyphase, anti-aliased


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def save_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype="PCM_16")


def record_push_to_talk(sr: int = 16000, max_s: float = 8.0) -> tuple[np.ndarray, int]:
    """Hold-to-talk emulation on a desktop: press Enter to start, Enter to stop.
    Requires the optional 'sounddevice' package and a microphone."""
    try:
        import sounddevice as sd  # optional dependency
    except ImportError as e:
        raise RuntimeError("Microphone capture needs 'pip install sounddevice' (optional).") from e
    input("[push-to-talk] press Enter and speak; press Enter again to stop...")
    chunks: list[np.ndarray] = []
    stop = threading.Event()

    def cb(indata, frames, t, status):
        if not MicGate.muted.is_set():
            chunks.append(indata[:, 0].copy())

    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=cb):
        threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
        stop.wait(max_s)
    return (np.concatenate(chunks) if chunks else np.zeros(1, np.float32)), sr
