"""Paired microbenchmark. Run from repo root. See docs/Live_Demo.md for the original revision."""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from b_recall.agent.orchestrator import Orchestrator
from b_recall.config import load_settings
from b_recall.main import _block_network
from b_recall.vision.camera import ReplayCamera

# Score exact action AND normalized slots. This is a development set, not a generalization test.
CASES = [
    ("Remember where I parked", "remember_parking", {}),
    ("Where did I park my car?", "recall_parking", {}),
    ("Is this where I parked?", "verify_parking", {}),
    ("Remember this as my work bottle on my study desk", "register_object",
     {"object": "work bottle", "location": "on your study desk"}),
    ("Where is my work bottle?", "recall_object", {"object": "work bottle"}),
    ("Is this my wallet?", "recognize_object", {"object": "wallet"}),
    ("Scan the kitchen shelf", "scan_scene", {"location": "on the kitchen shelf"}),
    ("When did you last see my keys?", "last_seen_object", {"object": "keys"}),
    ("Remember this price", "remember_product_price", {}),
    ("Compare this price", "compare_product_price", {}),
    ("What did I ask you to remember?", "list_memories", {}),
    ("Have you seen this before?", "recognize_object", {}),
    ("Can you locate my wallet?", "recall_object", {"object": "wallet"}),
    ("Help me track down my keys", "recall_object", {"object": "keys"}),
    ("Remind me where my mug is", "recall_object", {"object": "mug"}),
    ("Take me back to the parked car", "recall_parking", {}),
    ("Which bay did I leave the car in?", "recall_parking", {}),
    ("Is this a better deal?", "compare_product_price", {}),
    ("Does this cost less today?", "compare_product_price", {}),
    ("Show me my saved items", "list_memories", {}),
    ("Do you recognize this?", "recognize_object", {}),
    ("Record the price on this tag", "remember_product_price", {}),
    ("Inspect the kitchen shelf", "scan_scene", {"location": "on the kitchen shelf"}),
    ("Log my wallet in the drawer", "register_object", {"object": "wallet", "location": "in the drawer"}),
    ("yes please", "confirm", {}),
    ("yes, no, cancel", "cancel", {}),
    ("don't save this", "cancel", {}),
    ("cancel", "cancel", {}),
    ("clear my parking location", "clear_parking", {}),
    ("forget my wallet", "forget_memory", {"object": "wallet"}),
    ("play music", "unknown", {}),
    ("what is the weather", "unknown", {}),
    ("order a pizza", "unknown", {}),
    ("call my mother", "unknown", {}),
]


def run_routes(o):
    rows = []
    for text, name, slots in CASES:
        start = time.perf_counter()
        it = o.parser.parse(text)
        duration = (time.perf_counter() - start) * 1000
        rows.append(dict(text=text, expected=[name, slots], actual=[it.name, it.entities], route=it.rule,
                         proposal=getattr(o.parser, "proposal", None), ok=it.name == name and it.entities == slots, ms=round(duration, 3)))
    return rows


# Each identity gets a separate DB. Same-image checks only verify wiring. Exclude wallet_B_view2
# (different product in attribution). Distractors are different physical objects of the same class.
PHOTOS = {
    "mug": ["A2", "B1", "C1", "D1"],
    "wallet": ["A2", "B1", "C1", "D1"],
    "bottle": ["B1", "C1"],
    "backpack": ["B1", "C1"],
    "handbag": ["B1"],
}


def run_photos(settings):
    rows = []
    for noun, queries in PHOTOS.items():
        cam = ReplayCamera()
        o = Orchestrator(settings, ":memory:", cam, threads=4, tts=False)
        try:
            def show(code):
                path = ROOT / "samples/objects/real" / f"{noun}_{code[0]}_view{code[1]}.jpg"
                assert path.exists(), path
                cam.set_view([path])
                return path.name
            show("A1")
            start = o.handle_text(f"Remember my {noun} on the desk")
            confirm = o.handle_text("yes")
            recall = o.handle_text(f"Where is my {noun}?")
            saved = confirm.extra.get("outcome") == "confirmed"
            rows.append(dict(item=noun, trial="enrol", intent=start.intent, saved=saved,
                             recall_ok="on the desk" in recall.response and not recall.camera_activated,
                             route=start.extra.get("intent_route"), ms=round(start.total_ms, 1)))
            for code in ["A1", *queries]:
                file = show(code)
                tr = o.handle_text(f"Is this my {noun}?")
                decision = tr.extra.get("decision") or tr.extra.get("clarification_reason", "no_decision")
                rows.append(dict(item=noun, file=file, trial={"A1": "control", "A2": "new_view"}.get(code, "different"),
                                 expected=code.startswith("A"), decision=decision, score=tr.extra.get("score"),
                                 intent=tr.intent, route=tr.extra.get("intent_route"), ms=round(tr.total_ms, 1)))
        finally:
            o.close()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["original", "rules", "qwen35", "rules-qwen35"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--part", choices=["routes", "photos", "both"], default="both")
    args = parser.parse_args()
    _block_network()
    s = load_settings()
    if args.mode != "original":
        s.set("agent.intent_parser", args.mode)
        s.set("agent.live", True)
        s.set("router.timeout_s", 60)  # measure full inference even on slow test hosts
    result = dict(mode=args.mode, python=platform.python_version(), architecture=platform.machine())
    if args.part != "photos":
        o = Orchestrator(s, ":memory:", ReplayCamera(), threads=4, tts=False)
        try:
            if "qwen35" in args.mode:
                start = time.perf_counter()
                o.parser.classify("warm up")
                result["warmup_ms"] = round((time.perf_counter()-start)*1000, 1)
            rows = result["routes"] = run_routes(o)
            print(args.mode, sum(r["ok"] for r in rows), "/", len(rows), "median ms",
                  statistics.median(r["ms"] for r in rows), flush=True)
        finally:
            o.close()
    if args.part != "routes":
        result["photos"] = run_photos(s)
    for row in result.get("routes", []) + result.get("photos", []):
        if row["route"] == "qwen35:fallback:unavailable":
            raise RuntimeError("Model unavailable during benchmark")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
