"""Pass Piper-generated commands through the live Vosk stream one block at a time."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b_recall.agent.intent_parser import parse
from b_recall.agent.orchestrator import Orchestrator
from b_recall.audio.audio_capture import resample
from scripts.check_streaming import check

CASES = [
    ("Capture an image", "save_photo"), ("Take a photo", "save_photo"), ("Yes", "confirm"),
    ("What was the vehicle number in the image you captured", "ask_photo"),
    ("What was the vehicle number", "ask_photo"),
    ("Read the text in the last photo", "ask_photo"), ("What is in this photo", "ask_photo"),
    ("List my photos", "list_photos"), ("Delete the last photo", "delete_photo"),
]


def main():
    agent = Orchestrator(db_path=":memory:", threads=4)
    cases = []
    try:
        agent.asr.vocabulary = sorted(set(agent.asr.vocabulary + ["hey recall"]))
        for prompt, expected in CASES:
            audio, sr = agent.tts.audio_array(prompt + ".")
            decoded = check(agent, resample(audio, sr, 16000), "ptt")
            it, ref = parse(decoded), parse(prompt)
            cases.append(dict(prompt=prompt, expected=expected, transcript=decoded, intent=it.name,
                              ok=it.name == expected and it.entities.get("kind") == ref.entities.get("kind")))
        print(json.dumps(cases, indent=1))
    finally:
        agent.close()


if __name__ == "__main__":
    main()
