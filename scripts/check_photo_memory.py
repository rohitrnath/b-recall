"""Offline save/restart/query benchmark. Use --fetch once to cache public test photos."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b_recall.agent.orchestrator import Orchestrator
from b_recall.config import load_settings
from b_recall.main import _block_network
from b_recall.setup_models import fetch, sha256
from b_recall.vision.camera import ReplayCamera

PLATES = [
    ("4/4a/Karnataka_India_registration_plate_KA-19-P-8488.jpg", "KA19P8488",
     "cb67a0fe2a02eb319a6ea08625472e20a8cbc60f080d42dbe623c9eaf2387b92"),
    ("c/ce/Karnataka_India_registration_plate_KA_19_EQ_1316.jpg", "KA19EQ1316",
     "4aa1b4bf4e916bba65b9899531dbac40269cfdb6dc026ef465f933b55185830d"),
    ("8/8b/India_Karnataka_bilingual_license_plate.jpg", "KA04G891",
     "c2ec4bded36a02ab576fbfb0ba0b36ad4116e849cb71d02440da4e2dacc42d9a"),
    ("e/ec/Indian_registration_1991.jpg", "KA29R8522",
     "3421556da25633cad8b870727f17e19908b5e57ca0434dad34da5e93f36cad1b"),
]
QUESTIONS = [
    ("bottle_A_view1.jpg", "What colour is the bottle in the last photo?"),
    ("wallet_A_view1.jpg", "What surface is the wallet resting on in the saved image?"),
    ("backpack_A_view1.jpg", "What is in the last photo?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/photo_memory.json")
    args = ap.parse_args()
    cache = ROOT / "outputs/photo_fixtures"
    for i, (src, _, digest) in enumerate(PLATES):
        if args.fetch:
            fetch({"name": src, "file": f"{i}.jpg", "sha256": digest,
                   "url": "https://upload.wikimedia.org/wikipedia/commons/" + src}, cache)
        if not (cache / f"{i}.jpg").exists() or sha256(cache / f"{i}.jpg") != digest:
            raise SystemExit("Run with --fetch to cache the four photos first")
    _block_network()
    s = load_settings({"agent": {"live": True, "intent_parser": "rules-qwen35"},
                       "photos": {"use_vlm": args.vision}})
    trials = []
    with tempfile.TemporaryDirectory() as temp:
        db = Path(temp) / "test.db"
        for i, (filename, expected, _) in enumerate(PLATES + [(name, None, None) for name, _ in QUESTIONS]):
            path = cache / f"{i}.jpg" if expected else ROOT / "samples/objects/real" / filename
            agent = Orchestrator(s, db, ReplayCamera([path]), threads=4, tts=False)
            try:
                request = agent.handle_text("Capture an image")
                commit = agent.handle_text("yes")
                assert request.state["pending"] == "save_photo" and commit.extra["outcome"] == "confirmed"
            finally:
                agent.close()
            # Restart with no frames. The only source of evidence is the explicitly saved image.
            agent = Orchestrator(s, db, ReplayCamera([]), threads=4, tts=False)
            try:
                questions = ["What was the vehicle number in the image you captured?"]
                if not expected:
                    questions.append("What objects are in the last photo?")
                    if args.vision:
                        questions.append(QUESTIONS[i-len(PLATES)][1])
                for q in questions:
                    turn = agent.handle_text(q)
                    assert not turn.camera_activated and turn.extra["photo_id"] == i+1
                    actual = turn.extra.get("plate")
                    trials.append(dict(photo=filename, question=q, expected_plate=expected, plate=actual,
                                       response=turn.response, ms=round(turn.total_ms, 1),
                                       camera=turn.camera_activated, models=turn.models_invoked))
                    print(trials[-1], flush=True)
            finally:
                agent.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(trials, indent=2) + "\n")


if __name__ == "__main__":
    main()
