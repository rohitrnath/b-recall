"""Headless end-to-end demonstrations of the three user stories.

Pipeline per turn: WAV -> Vosk ASR -> intent -> camera replay -> model inference -> extraction
-> confirmation -> SQLite -> response -> Piper TTS -> output WAV.
A simulated clock (SimClock) gives deterministic timestamps (e.g. 2:35 PM); it is a simulation and
is labelled as such in the report. Model inference is always real."""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from b_recall.agent.orchestrator import Orchestrator
from b_recall.agent.state_machine import SimClock
from b_recall.config import REPO_ROOT, load_settings
from b_recall.ui.overlay import annotate, hud
from b_recall.utils.profiler import peak_rss_mb, rss_mb
from b_recall.vision.camera import ReplayCamera

S = REPO_ROOT / "samples"


def _today(h, m):
    d = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
    return d.timestamp()


def _wav(key):
    return S / "audio" / "story" / f"{key}.wav"


def _gt():
    return json.loads((S / "ground_truth.json").read_text())


def saved_bay(repo):
    """Bay of the active parking record, or None when nothing is saved (a failed save must be a failed
    check, not a TypeError that aborts the whole workflow replay)."""
    return (repo.active_parking() or {}).get("bay")


def parking_steps(gt):
    pk = {e["id"]: e for e in gt["parking"]}
    f = lambda k: [REPO_ROOT / p for p in pk[k]["frames"]]
    return [
        dict(wav="remember_parking", frames=f("p01_b2_c_047/normal"), at=(14, 35),
             expect="You parked on basement level two, zone C, near bay 047. Should I remember this?"),
        dict(wav="yes", advance=3, expect="saved your parking location", db=lambda r: saved_bay(r) == 47),
        dict(restart=True),
        dict(wav="recall_parking", advance=3600, frames=[],
             expect="You parked on basement level two, zone C, near bay 047, at 2:35 PM.", no_camera=True),
        dict(wav="verify_parking", frames=f("p02_b2_c_042/normal"), advance=60,
             expect="This is C-042. Your saved parking location is C-047."),
        dict(wav="verify_parking", frames=f("p01_b2_c_047/hard_perspective"), advance=60,
             expect="Yes. This is C-047, your saved parking location."),
        dict(wav="remember_parking", frames=f("p03_b1_a_012/normal"), advance=60,
             expect="You parked on basement level one, zone A, near bay 012. This will replace your previous parking location. Should I remember this?"),
        dict(wav="yes", advance=12, expect="timed out", db=lambda r: saved_bay(r) == 47,
             note="confirmation after 12 s > 10 s timeout: memory must not change"),
    ]


def object_steps(gt, backend="baseline"):
    st = gt["objects"]["story"]
    reenrol = backend in ("qwen", "lfm")     # qwen keeps enrolment views in memory only: lost on restart by design
    p = lambda x: [REPO_ROOT / x] if isinstance(x, str) else [REPO_ROOT / y for y in x]
    return [
        dict(wav="register_bottle", frames=p(st["register"]), at=(17, 10),
             expect="Should I remember this as your work bottle on your study desk?"),
        dict(wav="yes", advance=2, expect="remember your work bottle", db=lambda r: len(r.list_objects()) == 1),
        dict(wav="scan_kitchen", frames=p(st["scan_shelf"]), at=(18, 30),
             expect="This looks like your work bottle. Should I update its location to the kitchen shelf?"),
        dict(wav="yes", advance=2, expect="updated the location",
             db=lambda r: r.latest_confirmed(r.find_object("work bottle")["id"])["location"] == "on the kitchen shelf"),
        dict(restart=True),
        dict(wav="recall_bottle", advance=600, frames=[],
             expect="You last confirmed your work bottle on the kitchen shelf at 6:30 PM.", no_camera=True),
        dict(wav="is_this_bottle", frames=p(st["is_this"]), advance=30,
             expect="Please show me your work bottle again" if reenrol else "Yes, this looks like your work bottle.",
             note="qwen: reference photos are not persisted, so visual re-identification after restart asks for re-enrolment" if reenrol else None),
        dict(wav="is_this_bottle", frames=p(st["is_this_negative"]), advance=30,
             expect="Please show me your work bottle again" if reenrol else "I don't think this is your work bottle."),
        dict(wav="list_objects", advance=5, frames=[], expect="I remember 1 object: your work bottle."),
        dict(wav="last_seen_bottle", advance=5, frames=[], expect="I last saw your work bottle"),
        dict(wav="forget_bottle", advance=5, frames=[], expect="Should I forget your work bottle?"),
        dict(wav="no", advance=2, expect="keep your work bottle", db=lambda r: len(r.list_objects()) == 1),
    ]


def price_steps(gt):
    pr = {e["id"]: e for e in gt["products"]}
    f = lambda k: [REPO_ROOT / p for p in pr[k]["frames"]]
    return [
        dict(wav="remember_price", frames=f("pr01_coffee_500_499"), at=(11, 0),
             expect="Example Coffee, 500 g, 499 rupees. Should I remember this price?"),
        dict(wav="yes", advance=2, expect="saved the price", db=lambda r: len(r.list_products()) == 1),
        dict(restart=True),
        dict(wav="compare_price", frames=f("pr02_coffee_500_449"), at=(19, 0),
             expect="The previous price was 499 rupees. The current price is 449 rupees. You can save 50 rupees, approximately 10.02 percent."),
        dict(wav="compare_price", frames=f("pr03_coffee_decaf_500_520"), advance=30,
             expect="I don't have a previous price for Example Coffee Decaf."),
        dict(wav="no", advance=2, expect="", db=lambda r: len(r.list_products()) == 1),
        dict(wav="compare_price", frames=f("pr04_coffee_250_260"), advance=30,
             expect="Should I compare the price per 100 g?"),
        dict(wav="yes", advance=2, expect="Per 100 g, the previous price was 99.80 and the current price is 104"),
    ]


SCENARIOS = {"parking": parking_steps, "object_memory": object_steps, "price_comparison": price_steps}


def run_scenario(name: str, threads: int = 4, out_root: Path | None = None, tts: bool = True,
                 asr_mode: str = "restricted", verbose: bool = True, backend: str = "baseline",
                 orchestrator: str = "rules") -> dict:
    gt = _gt()
    steps = SCENARIOS[name](gt, backend) if name == "object_memory" else SCENARIOS[name](gt)
    root = out_root or REPO_ROOT / "outputs" / "demo"
    if orchestrator != "rules":
        root = root / orchestrator
    out = (root / name) if backend == "baseline" else (root / backend / name)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    db = out / "demo.db"            # separate demonstration database
    clock = SimClock(_today(9, 0))
    cam = ReplayCamera([], clock=clock)
    settings = load_settings({"perception": {"mode": backend}, "qwen": {"log_dir": str(out)}, "lfm": {"log_dir": str(out)}})

    settings.set("agent.intent_parser", orchestrator)

    def make():
        return Orchestrator(settings, db, cam, clock, threads=threads, tts=tts, asr_mode=asr_mode, out_dir=out / "wav",
                            event_log=out / "execution_log.jsonl")

    orch = make()
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(None)
    turns = []
    restarts = 0
    qwen_peak = [0.0]

    def _note_qwen(o):
        q = o.hub._m.get("qwen")
        if q is not None:
            qwen_peak[0] = max(qwen_peak[0], q.server.hwm_mb() or 0.0)
    for i, st in enumerate(steps):
        if st.get("restart"):
            _note_qwen(orch)
            orch.close()
            orch = make()                  # application restart: new orchestrator, models reloaded lazily
            restarts += 1
            turns.append({"step": i, "restart": True})
            if verbose:
                print("   --- application restart ---")
            continue
        if "at" in st:
            clock.t = _today(*st["at"])
        clock.advance(st.get("advance", 0))
        if "frames" in st:
            cam.set_view(st["frames"])
        tr = orch.handle_audio(_wav(st["wav"]), tag=f"{i:02d}_{st['wav']}")
        ok = st["expect"] in tr.response
        db_ok = st["db"](orch.repo) if "db" in st else None
        cam_ok = (not tr.camera_activated and not orch.hub.qwen_loaded()) if st.get("no_camera") else None
        passed = ok and (db_ok in (None, True)) and (cam_ok in (None, True))
        cpu = proc.cpu_percent(None)
        rec = {"step": i, "wav": st["wav"], "transcript": tr.transcript, "intent": tr.intent, "entities": tr.entities,
               "tool": tr.tool, "models_invoked": tr.models_invoked, "camera_activated": tr.camera_activated,
               "response": tr.response, "expected": st["expect"], "response_ok": ok, "db_ok": db_ok,
               "no_camera_ok": cam_ok, "passed": passed, "compute_ms_to_first_audio": round(tr.compute_ms, 1),
               "total_ms": round(tr.total_ms, 1), "stages_ms": {k: round(v, 2) for k, v in tr.stages_ms.items()},
               "asr": tr.asr, "tts": {k: v for k, v in (tr.tts or {}).items() if k != "text"}, "output_wav": tr.output_wav,
               "state": tr.state, "note": st.get("note"), "perception_mode": backend,
               "qwen_calls": [{k: c.get(k) for k in ("task", "valid", "error", "total_ms", "prompt_tokens", "output_tokens",
                                                     "ttft_ms", "raw")} for c in tr.extra.get("qwen_calls", [])],
               "clarification": tr.extra.get("clarification", False), "sim_time": datetime.fromtimestamp(clock()).strftime("%H:%M:%S")}
        turns.append(rec)
        # annotated output image (vision turns)
        vis = orch.tools.last_visual if tr.camera_activated else None
        img = None
        if vis:
            if vis["kind"] == "ocr":
                im0, lines = vis["frames"][0]
                img = annotate(im0, ocr_lines=lines)
            elif vis["kind"] == "objects":
                im0, dets, box = vis["frames"][0]
                img = annotate(im0, detections=dets, target_box=box)
            else:
                im0, dets, box = vis["frames"][0]
                img = annotate(im0, detections=dets, matches=vis.get("results"))
        if img is None:
            img = np.full((720, 1280, 3), 40, np.uint8)
            cv2.putText(img, "camera OFF (memory retrieval only)", (300, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
        sim = "-"
        ex = tr.extra
        if "matches" in ex and ex["matches"]:
            sim = ", ".join(f"{m['name']}={m['score']:.3f}" if m.get("score") is not None
                            else f"{m['name']} (qwen3vl selection)" for m in ex["matches"])
        elif ex.get("score") is not None:
            sim = f"{ex['score']:.3f} ({ex.get('decision')})"
        mem = json.dumps(orch.db.counts())
        panel = hud(img, {"transcript": tr.transcript, "intent": tr.intent, "state": tr.state["state"],
                          "models": tr.models_invoked, "backend": {"baseline": "onnxruntime-cpu + litert-cpu (XNNPACK)",
                                                                   "qwen": "llama.cpp CPU (Qwen3-VL-4B Q4_K_M)",
                                                                   "hybrid": "llama.cpp CPU labels + litert/onnxruntime objects",
                                                                   "lfm": "llama.cpp CPU (LFM3-VL-2B Q4_K_M)",
                                                                   "lfm-hybrid": "llama.cpp CPU LFM3-VL labels + litert/onnxruntime objects",
                                                                   "lfm-router": "OCR parking + llama.cpp CPU LFM3-VL shopping labels (rules parser) + litert/onnxruntime objects"}[backend],
                          "similarity": sim, "memory": mem, "response": tr.response,
                          "stages": tr.stages_ms, "e2e": tr.compute_ms, "cpu": cpu, "rss": rss_mb()})
        ip = out / "annotated" / f"step{i:02d}_{st['wav']}.jpg"
        ip.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(ip), panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rec["annotated"] = str(ip.relative_to(REPO_ROOT, walk_up=True))
        if verbose:
            mark = "PASS" if passed else "FAIL"
            print(f"[{mark}] {st['wav']:<17s} heard='{tr.transcript}' -> {tr.intent} | models={tr.models_invoked} "
                  f"| {tr.compute_ms:.0f} ms\n        B Recall: {tr.response}")
    _note_qwen(orch)
    orch.close()
    # sample output video of the annotated steps
    frames = sorted((out / "annotated").glob("*.jpg"))
    if frames:
        f0 = cv2.imread(str(frames[0]))
        vw = cv2.VideoWriter(str(out / f"{name}_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 1, (f0.shape[1], f0.shape[0]))
        for fp in frames:
            im = cv2.imread(str(fp))
            for _ in range(2):
                vw.write(cv2.resize(im, (f0.shape[1], f0.shape[0])))
        vw.release()
    res = {"scenario": name, "backend": backend, "threads": threads, "asr_mode": asr_mode, "restarts": restarts,
           "qwen_server_peak_rss_mb": round(qwen_peak[0], 1) or None,
           "passed": all(t.get("passed", True) for t in turns), "n_turns": sum(1 for t in turns if "wav" in t),
           "n_passed": sum(1 for t in turns if t.get("passed")), "peak_rss_mb": round(peak_rss_mb(), 1),
           "clock": "SimClock (simulated wall-clock for deterministic timestamps)", "turns": turns}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return res
