"""Replay synthetic story utterances as 40 ms input blocks and verify intent + entity accuracy."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b_recall.agent.intent_parser import parse
from b_recall.agent.orchestrator import Orchestrator
from b_recall.audio.audio_capture import load_wav, resample, utterance
from b_recall.config import load_settings
from b_recall.live import strip_wake


def chunks(audio):
    for i in range(0, len(audio), 640):
        yield audio[i:i+640], time.perf_counter_ns()


def check(o, x, mode):
    stream = utterance(chunks(np.pad(x, (3200, 12000))), hands_free=mode == "voice")
    result, _ = o.asr.stream(stream)
    text = result.text if result else ""
    return strip_wake(text, "hey recall") if mode == "voice" else text


def main():
    samples = json.loads((ROOT / "samples/ground_truth.json").read_text())["audio_story"]
    o = Orchestrator(load_settings(), ":memory:", threads=4)
    o.asr.vocabulary = sorted(set(o.asr.vocabulary + ["hey recall"]))
    rows = []
    try:
        for key, entry in samples.items():
            x, sr = load_wav(ROOT / entry["path"])
            x = resample(x, sr, 16000)
            expected = parse(entry["transcript"])
            for mode in ["ptt", "voice"]:
                if mode == "voice":
                    # Test a continuous phrase. These 15 wake-prefixed utterances are newly synthesized.
                    y, sr = o.tts.audio_array("Hey recall, " + entry["text"])
                    x = resample(y, sr, 16000)
                text = check(o, x, mode)
                actual = parse(text)
                rows.append(dict(key=key, mode=mode, transcript=text, intent=actual.name, expected=expected.name,
                                 ok=(actual.name, actual.entities) == (expected.name, expected.entities)))
        print(json.dumps(rows, indent=1))
    finally:
        o.close()


if __name__ == "__main__":
    main()
