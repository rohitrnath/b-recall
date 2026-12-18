"""Audio I/O: WAV loading, resampling to the ASR rate, PCM16 conversion, push-to-talk mic capture."""
from __future__ import annotations

import threading
from contextlib import contextmanager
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


@contextmanager
def audio_errors():
    """Normalize device errors while leaving optional audio dependencies lazy."""
    import sounddevice as sd
    try:
        yield sd
    except sd.PortAudioError as exc:
        raise RuntimeError(str(exc)) from exc


def microphone_blocks(stop, sr=16000, block_ms=40):
    """Bound PortAudio backlog. Drop the whole utterance on interruption or overrun."""
    import queue
    import time

    pending = queue.Queue(maxsize=25)
    lost = threading.Event()

    def cb(data, frames, timing, status):
        if status:
            lost.set()
        if not MicGate.muted.is_set():
            try:
                pending.put_nowait((data[:, 0].copy(), time.perf_counter_ns()))
            except queue.Full:
                lost.set()

    with audio_errors() as sd, sd.InputStream(samplerate=sr, channels=1, blocksize=sr * block_ms // 1000,
                        dtype="float32", callback=cb):
        while not stop():
            try:
                block = pending.get(timeout=1.0)
            except queue.Empty as e:
                raise RuntimeError("Microphone stalled") from e
            if lost.is_set():
                raise RuntimeError("Microphone overflow. Please repeat the entire command.")
            yield block


def utterance(blocks, *, hands_free=False, threshold=0.012, sr=16000, max_s=8, silence_s=0.56):
    """Yield (mono float32, arrival_ns, voiced). Keep 240 ms pre-roll in hands-free mode."""
    from collections import deque

    pre = deque()
    started = not hands_free
    samples = quiet = loud = buffered = 0
    for audio, stamp in blocks:
        voiced = float(np.sqrt(np.mean(np.square(audio)))) >= threshold
        if not started:
            pre.append((audio, stamp, voiced))
            buffered += len(audio)
            while len(pre) > 1 and buffered > sr * 0.24:
                buffered -= len(pre.popleft()[0])
            loud = loud + len(audio) if voiced else 0
            if loud < sr * 0.08:
                continue
            started = True
            samples = buffered
            yield from pre
            pre.clear()
            continue
        samples += len(audio)
        quiet = 0 if voiced else quiet + len(audio)
        yield audio, stamp, voiced
        if hands_free and quiet >= silence_s * sr:
            return
        if samples >= max_s * sr:
            # Never treat a truncated utterance as an affirmative.
            raise RuntimeError("Recording limit reached. Please repeat a shorter command.")
