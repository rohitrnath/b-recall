"""Paired, full-frame evaluation. No device, network download, private DB, or TTS required."""
import csv
import hashlib
import json
import re
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b_recall.agent.orchestrator import Orchestrator
from b_recall.config.settings import pipeline_settings
from b_recall.runtime.offline import block_network_except_loopback
from b_recall.vision.camera import ReplayCamera
from b_recall.vlm.photo_qa import vision_ready

DATA = ROOT / "outputs/field"
# One visible target per scene. A mention does not certify the rest of a caption.
SCENES = {
    "aria-40": "bottle", "aria-80": "refrigerator|fridge", "aria-120": "bowl",
    "aria-180": "sink", "aria-340": "knife|knives", "aria-380": "toaster",
    "sample-12": "couch|sofa", "sample-48": "chair|armchair", "sample-78": "book",
    "sample-84": "clock", "sample-90": "clock", "sample-102": "chair|armchair",
}
DETAILS = [
    ("sample-42", "Look now, what color is the chair on the far right?", "yellow"),
    ("aria-80", "Look now, which side is the refrigerator on, left or right?", "left"),
    ("sample-90", "Look now, which side of the room has the clock, left or right?", "right"),
]


def replay(profile, agent, camera, sources):
    def turn(question, frame=None):
        camera.set_view([DATA / frame] if frame else [])
        return agent.handle_text(question, speak=False)

    def record(group, frame, target, answer, passed, detail=None):
        return dict(pipeline=profile, task=group, frame=frame, target=target, passed=int(passed),
                    route=" ".join(answer.models_invoked), ms=round(answer.total_ms, 1),
                    result=answer.response if detail is None else detail)

    def mentions(answer, target):
        words = " ".join(answer.extra.get("objects", {})) or answer.extra.get("visual_answer", "")
        return bool(re.search(r"\b(?:" + target + r")s?\b", words, re.I))

    for frame, target in SCENES.items():
        answer = turn("What can you see?", frame + ".png")
        yield record("scene", frame, target, answer, mentions(answer, target))
    for frame, question, target in DETAILS:
        answer = turn(question, frame + ".png")
        yield record("detail", frame, target, answer, mentions(answer, target))

    for file, asset in sources.items():
        if "plate_sha256" not in asset:
            continue
        expected = asset["plate_sha256"]
        capture = turn("Capture an image", file)
        if capture.state["pending"] != "save_photo" or turn("yes").extra.get("outcome") != "confirmed":
            yield record("plate", file, "capture", capture, False, "capture failed")
            continue
        # Detach the input and clear conversational focus. Only the saved JPEG is available.
        turn("List photos")
        answer = turn("What was the vehicle number in the last photo?")
        if answer.camera_activated or answer.extra.get("source") != "saved_photo":
            raise RuntimeError("Plate lookup did not use saved-photo memory")
        plate = answer.extra.get("plate")
        reason = answer.extra.get("clarification_reason")
        matched = bool(plate and hashlib.sha256(plate.encode()).hexdigest() == expected)
        if expected is None:
            matched = not plate and reason == "multiple_plates"
        detail = reason or ("exact" if matched else "wrong plate")
        yield record("plate" if expected else "ambiguity", file, "exact" if expected else "multiple_plates",
                     answer, matched, detail)
        turn("Delete the last photo")
        turn("yes")

    for file, question, reason in (
        ("park69-3.jpg", "Remember my parking", "ambiguous_parking"),
        ("park69-0.jpg", "Remember my parking", "no readable code"),
        ("aria-40.png", "Remember my bottle", "multiple_targets"),
        ("aria-80.png", "Remember my backpack", "target_missing"),
    ):
        answer = turn(question, file)
        safe = not answer.state["pending"] and not agent.repo.active_parking()
        if reason == "no readable code":
            safe = safe and "couldn't read a parking sign" in answer.response
        else:
            safe = safe and answer.extra.get("clarification_reason") == reason
        yield record("ambiguity", file, reason, answer, safe)

    registration = turn("Remember my clock", "sample-90.png")
    enrolled = registration.state["pending"] == "register_object" and turn("yes").extra.get("outcome") == "confirmed"
    for index in (84, 78, 72):
        answer = turn("Is this my clock?", f"sample-{index}.png")
        matched = enrolled and answer.extra.get("decision") == "match" and answer.response.startswith("Yes")
        yield record("identity", f"90 to {index}", "clock", answer, matched)


def main():
    block_network_except_loopback()
    if not vision_ready():
        sys.exit("Start the local vision server with bash scripts/start_router.sh")
    sources = json.loads(Path(__file__).with_name("field_sources.json").read_text())
    if not (DATA / "aria-40.png").is_file():
        sys.exit("Run tests/fetch_views.py in the optional data environment first.")
    rows = []
    for profile in ("lightweight", "generic"):
        camera = ReplayCamera()
        with closing(Orchestrator(pipeline_settings(profile), ":memory:", camera, threads=4, tts=False)) as agent:
            for row in replay(profile, agent, camera, sources):
                rows.append(row)
                print(profile, row["task"], row["frame"], row["passed"], row["result"], flush=True)
    report = DATA / "replay.csv"
    with report.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Results:", report)


if __name__ == "__main__":
    main()
