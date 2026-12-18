"""Offline TTS with Piper (en_US-lessac-medium, ONNX). Text-only fallback if unavailable."""
from __future__ import annotations

import shutil
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from b_recall.audio.audio_capture import MicGate, audio_errors


@dataclass
class TtsResult:
    text: str
    wav_path: str | None
    audio_s: float
    first_audio_ms: float | None     # time to first playable chunk
    total_ms: float
    rtf: float
    backend: str


class PiperTTS:
    def __init__(self, model_path: str | Path, enabled: bool = True, threads: int | None = None):
        self.available = False
        self.backend = "text-only"
        self.init_ms = 0.0
        if not enabled:
            return
        try:
            try:
                from piper_tts import PiperVoice  # piper-tts >= 1.3
            except ImportError:
                from piper import PiperVoice
            t0 = time.perf_counter_ns()
            self.voice = PiperVoice.load(str(model_path))
            self.init_ms = (time.perf_counter_ns() - t0) / 1e6
            self.sr = self.voice.config.sample_rate
            self.available = True
            self.backend = "piper-onnxruntime-cpu"
        except Exception as e:  # pragma: no cover - fallback path
            self.error = repr(e)

    def synthesize(self, text: str, out_path: str | Path | None, length_scale: float | None = None,
                   noise_scale: float | None = None, on_pcm=None) -> TtsResult:
        if not self.available:
            if out_path:
                Path(out_path).with_suffix(".txt").write_text(text)
            return TtsResult(text, None, 0.0, None, 0.0, 0.0, "text-only")
        try:
            from piper_tts import SynthesisConfig
        except ImportError:
            from piper import SynthesisConfig
        cfg = SynthesisConfig(length_scale=length_scale, noise_scale=noise_scale)
        t0 = time.perf_counter_ns()
        first = None
        chunks = []
        size = 0
        for ch in self.voice.synthesize(text, syn_config=cfg):
            if first is None:
                first = (time.perf_counter_ns() - t0) / 1e6
            pcm = ch.audio_int16_bytes
            size += len(pcm)
            if on_pcm is not None:
                on_pcm(pcm, self.sr)
            if out_path:
                chunks.append(pcm)
        total = (time.perf_counter_ns() - t0) / 1e6
        data = b"".join(chunks)
        audio_s = size / 2 / self.sr
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out_path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(self.sr)
                w.writeframes(data)
        return TtsResult(text, str(out_path) if out_path else None, audio_s, first, total,
                         (total / 1000) / audio_s if audio_s else 0.0, self.backend)

    def audio_array(self, text: str) -> tuple[np.ndarray, int]:
        data = b"".join(c.audio_int16_bytes for c in self.voice.synthesize(text))
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0, self.sr


def play_wav(path: str | Path) -> bool:
    """Speaker playback (mic muted while playing). Uses sounddevice if present, else aplay/afplay."""
    MicGate.muted.set()
    try:
        try:
            import sounddevice as sd
            import soundfile as sf

            a, sr = sf.read(str(path), dtype="float32")
            sd.play(a, sr); sd.wait()
            return True
        except Exception:
            for player in ("aplay", "afplay", "paplay"):
                if shutil.which(player):
                    subprocess.run([player, str(path)], check=False, capture_output=True)
                    return True
        return False
    finally:
        MicGate.muted.clear()


def speak_live(tts, text, on_first=None):
    """Write each chunk as it arrives. Return the first output write timestamp, before DAC latency."""
    with audio_errors() as sd:
        return _play_chunks(tts, text, sd, on_first)


def _play_chunks(tts, text, sd, on_first=None):
    stream = first = None

    def play(pcm, sr):
        nonlocal stream, first
        if stream is None:
            stream = sd.RawOutputStream(samplerate=sr, channels=1, dtype="int16")
            stream.start()
        if first is None:
            first = time.perf_counter_ns()
            if on_first:
                on_first(first)
        stream.write(pcm)

    MicGate.muted.set()
    try:
        tts.synthesize(text, None, on_pcm=play)
        return first
    finally:
        try:
            if stream is not None:
                try:
                    stream.stop()  # blocking drain
                finally:
                    stream.close()
        finally:
            MicGate.muted.clear()
