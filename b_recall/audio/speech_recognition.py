"""Offline ASR with Vosk (Kaldi). Reads the model's expected sample rate from conf/mfcc.conf."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from b_recall.audio.audio_capture import resample, to_pcm16


@dataclass
class AsrResult:
    text: str
    audio_s: float
    processing_ms: float
    rtf: float
    first_partial_ms: float | None
    endpoint_ms: float | None        # time from end of audio to final result
    mode: str


def model_sample_rate(model_dir: str | Path) -> int:
    conf = Path(model_dir) / "conf" / "mfcc.conf"
    if conf.exists():
        m = re.search(r"--sample-frequency=(\d+)", conf.read_text())
        if m:
            return int(m.group(1))
    return 16000


class VoskASR:
    def __init__(self, model_dir: str | Path, mode: str = "restricted", vocabulary: list[str] | None = None,
                 chunk_s: float = 0.2):
        from vosk import Model, SetLogLevel

        SetLogLevel(-1)
        t0 = time.perf_counter_ns()
        self.model = Model(str(model_dir))
        self.init_ms = (time.perf_counter_ns() - t0) / 1e6
        self.sr = model_sample_rate(model_dir)
        self.mode = mode
        self.vocabulary = sorted(set(vocabulary or []))
        self.chunk = int(self.sr * chunk_s)

    def _recognizer(self, mode: str):
        from vosk import KaldiRecognizer

        if mode == "restricted" and self.vocabulary:
            return KaldiRecognizer(self.model, self.sr, json.dumps(self.vocabulary + ["[unk]"]))
        return KaldiRecognizer(self.model, self.sr)

    def transcribe(self, audio: np.ndarray, sr: int, mode: str | None = None) -> AsrResult:
        mode = mode or self.mode
        x = resample(audio, sr, self.sr)
        pcm = to_pcm16(x)
        rec = self._recognizer(mode)
        t0 = time.perf_counter_ns()
        first = None
        step = self.chunk * 2
        parts = []
        for i in range(0, len(pcm), step):
            if rec.AcceptWaveform(pcm[i:i + step]):
                parts.append(json.loads(rec.Result()).get("text", ""))
            elif first is None:
                p = json.loads(rec.PartialResult()).get("partial", "")
                if p:
                    first = (time.perf_counter_ns() - t0) / 1e6
        t_end_audio = time.perf_counter_ns()
        res = json.loads(rec.FinalResult())
        t1 = time.perf_counter_ns()
        text = " ".join([*parts, res.get("text", "")]).strip()
        text = re.sub(r"\s+", " ", text)
        proc = (t1 - t0) / 1e6
        dur = len(x) / self.sr
        return AsrResult(text, dur, proc, (proc / 1000) / dur if dur else 0.0, first,
                         (t1 - t_end_audio) / 1e6, mode)

    def stream(self, blocks, sr=16000, partial=None):
        """Incrementally decode a live utterance. Keep every Vosk endpoint and any [unk] token."""
        rec = self._recognizer(self.mode)
        parts, last = [], ""
        first = start = end = voiced = None
        samples = 0
        for audio, stamp, active in blocks:
            if start is None:
                start = stamp
            end = stamp
            if active:
                voiced = stamp
            samples += len(audio)
            pcm = to_pcm16(resample(audio, sr, self.sr))
            if rec.AcceptWaveform(pcm):
                parts.append(json.loads(rec.Result()).get("text", ""))
                current = ""
            else:
                current = json.loads(rec.PartialResult()).get("partial", "")
            text = " ".join(" ".join([*parts, current]).split())
            if text and text != last:
                if first is None:
                    first = (time.perf_counter_ns() - start) / 1e6
                if partial:
                    partial(text)
                last = text
        if end is None:
            return None, None
        parts.append(json.loads(rec.FinalResult()).get("text", ""))
        done = time.perf_counter_ns()
        elapsed = (done - start) / 1e6
        dur = samples / sr
        return AsrResult(" ".join(" ".join(parts).split()), dur, elapsed, elapsed / (1000 * dur),
                         first, (done - end) / 1e6, self.mode), voiced or end
