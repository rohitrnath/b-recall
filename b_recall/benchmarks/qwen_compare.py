"""Fair, resumable comparison of perception modes: baseline vs qwen vs hybrid.

  python -m b_recall compare --backends baseline,qwen,hybrid --device cpu --threads 1,4 --warmup 10 --runs 100 \
      --workflow-runs 30 --seed 42 --offline [--run-id ID] [--qwen-runs-t4 20 --qwen-runs-t1 10 ...]

Every job runs in a separate fresh worker process with a fixed thread budget, sequentially (never two
configurations at once). Each trial / prediction is appended to JSONL immediately and keyed, so a rerun
with the same --run-id skips finished work (resume). 'python -m b_recall compare --report-only --run-id ID'
rebuilds report.md / trials.csv from the JSONL files.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from b_recall.config import REPO_ROOT, load_settings

RESULTS = REPO_ROOT / "results" / "qwen_comparison"
LFM_RESULTS = REPO_ROOT / "results" / "lfm_comparison"   # runs that include lfm / lfm-hybrid
FULL_VLM = {"qwen": ("qwen", "qwen3vl"), "lfm": ("lfm", "lfm3vl")}           # backend -> (settings section, tag)
NO_OWN_MODEL = {"hybrid", "lfm-hybrid", "lfm-router"}   # VLM labels + baseline object models: timed via the full-VLM backend
GT_PATH = REPO_ROOT / "samples" / "ground_truth.json"
EXTRA_PATH = REPO_ROOT / "samples" / "qwen_extra_cases.json"

# fixtures inspected while developing the prompts (prompt-tuning leak): reported separately
TUNED_PARKING = ("p01_", "p09_", "p12_")
TUNED_PRODUCTS = ("pr03_", "pr05_", "pr06_", "pr08_", "pr14_")
TUNED_OBJECT_COIL = {13}            # obj13 gallery + queries and the story bottle were looked at
TUNED_OBJECT_PATHS = {"samples/objects/queries_test/queries/obj5_60_viewpoint.jpg"}  # first unknown query tried

STANDALONE_INPUTS = {
    "parking_frame": "samples/parking/p03_b1_a_012/normal/f0_clean.jpg",
    "product_frame": "samples/products/pr11_sunrise_tea_180_f0.jpg",
    "object_query": "samples/objects/queries_test/queries/obj22_60_viewpoint.jpg",
}


# ======================================================================= utilities
def block_network_except_loopback():
    """Allow only loopback (127.0.0.0/8, ::1, AF_UNIX) connections; everything else raises."""
    import ipaddress
    import socket

    if getattr(socket.socket.connect, "_b_recall_guard", False):
        return
    orig_connect = socket.socket.connect
    orig_create = socket.create_connection

    def _ok(addr) -> bool:
        if isinstance(addr, (str, bytes)):          # AF_UNIX path
            return True
        host = addr[0]
        if host in ("localhost",):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False                             # hostnames other than localhost: no DNS, no egress

    def connect(self, addr):
        if not _ok(addr):
            raise OSError(f"network disabled by --offline (loopback only): {addr!r}")
        return orig_connect(self, addr)

    def create_connection(addr, *a, **kw):
        if not _ok(addr):
            raise OSError(f"network disabled by --offline (loopback only): {addr!r}")
        return orig_create(addr, *a, **kw)

    connect._b_recall_guard = True
    socket.socket.connect = connect                  # type: ignore[assignment]
    socket.create_connection = create_connection     # type: ignore[assignment]


class JsonlSink:
    def __init__(self, path: Path):
        self.path = path
        self.done: set[str] = set()
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    k = json.loads(line).get("key")
                    if k:
                        self.done.add(k)
                except json.JSONDecodeError:
                    pass                              # a torn last line from an interrupted run

    def write(self, row: dict):
        with self.path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if row.get("key"):
            self.done.add(row["key"])


def vm_hwm_mb(pid: int | None = None) -> float | None:
    try:
        for line in open(f"/proc/{pid or os.getpid()}/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def gt():
    return json.loads(GT_PATH.read_text())


def extra():
    return json.loads(EXTRA_PATH.read_text()) if EXTRA_PATH.exists() else {"parking": [], "products": []}


def is_tuned(story: str, case_id: str, path: str = "", coil=None) -> bool:
    if story == "parking":
        return case_id.startswith(TUNED_PARKING)
    if story == "products":
        return case_id.startswith(TUNED_PRODUCTS)
    if story == "objects":
        return coil in TUNED_OBJECT_COIL or path in TUNED_OBJECT_PATHS
    return False


def qwen_summary(calls: list[dict]) -> list[dict]:
    keep = ("task", "prompt_version", "valid", "error", "raw", "preprocess_ms", "request_ms", "ttft_ms", "total_ms",
            "prompt_tokens", "prompt_ms", "output_tokens", "decode_ms", "decode_tps", "image_encode_ms",
            "image_decode_ms", "image_tokens", "image_sizes", "validation_ms", "time_to_validated_ms",
            "server_load_ms", "finish_reason", "n_candidates")
    return [{k: c.get(k) for k in keep} for c in calls]


def bench_overrides() -> dict:
    """Design experiments only: BRC_OVERRIDES='{"lfm": {"label_max_side": 512}}' (recorded in environment.json)."""
    return json.loads(os.environ.get("BRC_OVERRIDES") or "{}")


def bench_stories() -> set:
    return set((os.environ.get("BRC_STORIES") or "parking,products,objects").split(","))


def _deep(s, ov: dict):
    if ov:
        from b_recall.config.settings import _deep_update

        _deep_update(s.raw, ov)
    return s


def make_agent(backend: str, threads: int, db: Path, log_dir: Path):
    from b_recall.agent.orchestrator import Orchestrator
    from b_recall.agent.state_machine import SimClock
    from b_recall.vision.camera import ReplayCamera

    s = load_settings({"perception": {"mode": backend}, "qwen": {"log_dir": str(log_dir)},
                       "lfm": {"log_dir": str(log_dir)}})
    _deep(s, bench_overrides())
    clock = SimClock(1_800_000_000.0)
    cam = ReplayCamera([], clock=clock)
    o = Orchestrator(s, db, cam, clock, threads=threads, tts=False)
    return o, cam, clock, s


# ======================================================================= worker: accuracy (unique cases)
def _parking_pred(reading):
    if reading is None:
        return None
    return {"floor": reading.floor, "zone": reading.zone, "bay_raw": reading.bay_raw, "landmark": reading.landmark,
            "ambiguous": reading.ambiguous, "alternatives": reading.alternatives, "reasons": reading.reasons,
            "frames_used": reading.frames_used, "frames_total": reading.frames_total}


def _product_pred(rd):
    if rd is None:
        return None
    d = rd.to_dict()
    return {k: d[k] for k in ("name", "quantity_value", "quantity_unit", "price", "currency", "mrp", "ambiguous",
                              "reasons", "raw_text")}


def worker_accuracy(a, out: Path):
    from b_recall.agent.tools import NeedsClarification

    preds = JsonlSink(out / "predictions.jsonl")
    trials = JsonlSink(out / "trials.jsonl")
    tmp = Path(tempfile.mkdtemp(prefix="brc_acc_"))
    o, cam, clock, s = make_agent(a.backend, a.threads, tmp / "acc.db", out / "logs")
    tools = o.tools
    G, X = gt(), extra()
    cases = [("parking", e["id"], e, e.get("synthetic", True), False) for e in G["parking"]]
    cases += [("parking", e["id"], e, True, True) for e in X.get("parking", [])]
    cases += [("products", e["id"], e, e.get("synthetic", True), False) for e in G["products"]]
    cases += [("products", e["id"], e, True, True) for e in X.get("products", [])]
    stories = bench_stories()
    cases = [c for c in cases if c[0] in stories]
    lim = int(os.environ.get("BRC_SMOKE_LIMIT", "0"))
    if lim:   # smoke test only: first N cases per story
        cases = [c for st in ("parking", "products") for c in [x for x in cases if x[0] == st][:lim]]
    for story, cid, e, synth, added in cases:
        key = f"acc|{a.backend}|t{a.threads}|{story}|{cid}"
        if key in preds.done:
            continue
        clock.advance(60)
        cam.set_view([REPO_ROOT / p for p in e["frames"]])
        o.hub.invoked = set()
        tools.turn_qwen_calls = []
        t0 = time.perf_counter()
        clar, err, pred = False, None, None
        try:
            if story == "parking":
                reading, _ = tools._read_parking(int(s.get("agent.parking_frames")))
                pred = _parking_pred(reading)
            else:
                f, rd, vec = tools._read_product()
                pred = _product_pred(rd)
        except NeedsClarification as ex:
            clar, err = True, ex.detail
        ms = (time.perf_counter() - t0) * 1000
        row = {"key": key, "phase": "accuracy", "backend": a.backend, "threads": a.threads, "story": story,
               "case_id": cid, "truth": e["truth"], "pred": pred, "clarification": clar, "clarification_reason": err,
               "latency_ms": ms, "models_invoked": sorted(o.hub.invoked), "blocked_models": list(o.hub.blocked),
               "synthetic": synth, "added_case": added, "tuned": is_tuned(story, cid),
               "frames_given": len(e["frames"]), "qwen_calls": qwen_summary(tools.turn_qwen_calls)}
        preds.write(row)
        for i, c in enumerate(tools.turn_qwen_calls):
            trials.write({"key": f"{key}|call{i}", "phase": "qwen_call", "context": "accuracy", "backend": a.backend,
                          "threads": a.threads, "story": story, "case_id": cid, **qwen_summary([c])[0]})
        print(f"[{a.backend}] {story} {cid}: {ms:.0f} ms clar={clar}", flush=True)
    # ---------------- objects
    if "objects" in stories:
        _accuracy_objects(a, o, preds, trials)
    o.close()
    shutil.rmtree(tmp, ignore_errors=True)


def _object_cases():
    g = gt()["objects"]
    cases = []
    for q in g["test_queries"]:
        cases.append({"set": "coil_test", "id": Path(q["path"]).stem, "path": q["path"], "truth": q["truth"],
                      "condition": q["condition"], "category": q.get("category"), "coil": q["coil_id"],
                      "synthetic": True, "gallery": "test"})
    real = g["real"]
    held_out = {"backpack_C", "handbag_B", "phone_C", "bottle_C", "mug_D"}
    rg = sorted({it["object"] for it in real if it["kind"] == "real_photo" and it["view"] == "view1"
                 and it["object"] not in held_out})
    ids = {k: 1000 + i for i, k in enumerate(rg)}
    rgal = {ids[it["object"]]: [it["path"]] for it in real if it["kind"] == "real_photo" and it["view"] == "view1"
            and it["object"] in ids}
    for it in real:
        known = it["object"] not in held_out
        if it["view"] == "view1" and known:
            continue
        aug = it["kind"].startswith("synthetic")
        cases.append({"set": "real_aug" if aug else "real_photo", "id": Path(it["path"]).stem, "path": it["path"],
                      "truth": ids[it["object"]] if known else None, "condition": it["view"],
                      "category": it.get("category"), "coil": None, "synthetic": aug, "gallery": "real"})
    gal = {"test": {int(k): v for k, v in g["test_gallery"].items()}, "real": rgal}
    return cases, gal


def _accuracy_objects(a, o, preds, trials):
    import cv2

    cases, gal = _object_cases()
    todo = [c for c in cases if f"acc|{a.backend}|t{a.threads}|objects|{c['set']}|{c['id']}" not in preds.done]
    lim = int(os.environ.get("BRC_SMOKE_LIMIT", "0"))
    if lim:
        todo = todo[:lim]
    if not todo:
        return
    if a.backend in FULL_VLM:
        from b_recall.vlm.qwen_perception import reference_crop

        q = o.hub.get("qwen")
        galimg = {gk: {oid: [reference_crop(cv2.imread(str(REPO_ROOT / p))) for p in ps] for oid, ps in gv.items()}
                  for gk, gv in gal.items()}
        for c in todo:
            key = f"acc|{a.backend}|t{a.threads}|objects|{c['set']}|{c['id']}"
            t0 = time.perf_counter()
            sel, rec = q.match_objects(cv2.imread(str(REPO_ROOT / c["path"])), galimg[c["gallery"]])
            ms = (time.perf_counter() - t0) * 1000
            pred = None if sel is None else (sel[0] if sel else None)
            row = {"key": key, "phase": "accuracy", "backend": a.backend, "threads": a.threads, "story": "objects",
                   "case_id": f"{c['set']}|{c['id']}", "set": c["set"], "condition": c["condition"],
                   "truth": c["truth"], "pred": pred, "selected": sel, "clarification": sel is None,
                   "clarification_reason": rec.get("error"), "latency_ms": ms, "models_invoked": [FULL_VLM[a.backend][1]],
                   "blocked_models": list(o.hub.blocked), "synthetic": c["synthetic"], "added_case": False,
                   "tuned": is_tuned("objects", c["id"], c["path"], c["coil"]),
                   "n_candidates": len(galimg[c["gallery"]]), "qwen_calls": qwen_summary([rec])}
            preds.write(row)
            trials.write({"key": f"{key}|call0", "phase": "qwen_call", "context": "accuracy", "backend": a.backend,
                          "threads": a.threads, "story": "objects", "case_id": row["case_id"], **qwen_summary([rec])[0]})
            print(f"[{a.backend}] objects {c['id']}: truth={c['truth']} sel={sel} {ms:.0f} ms", flush=True)
        return
    # baseline + hybrid: the object pipeline (configured detector crop or guided centre crop, MobileNetV3, calibrated decide)
    from b_recall.benchmarks.common import ObjectModels, owner_scores
    from b_recall.skills.object_memory import decide

    thr, margin, src = o.s.match_thresholds()
    models = ObjectModels(a.threads)
    gvec = {gk: {oid: [models.vector(p, "yolo")[0] for p in ps] for oid, ps in gv.items()} for gk, gv in gal.items()}
    for c in todo:
        key = f"acc|{a.backend}|t{a.threads}|objects|{c['set']}|{c['id']}"
        t0 = time.perf_counter()
        v, how = models.vector(c["path"], "yolo", c.get("category") or "" if c["gallery"] == "real" else "")
        n_refs = 3 if c["gallery"] == "test" else 1
        d = decide(owner_scores(gvec[c["gallery"]], v, n_refs), thr, margin)
        ms = (time.perf_counter() - t0) * 1000
        pred = d.object_id if d.status == "match" else None
        preds.write({"key": key, "phase": "accuracy", "backend": a.backend, "threads": a.threads, "story": "objects",
                     "case_id": f"{c['set']}|{c['id']}", "set": c["set"], "condition": c["condition"],
                     "truth": c["truth"], "pred": pred, "decision": d.status, "score": round(d.best, 4),
                     "margin": round(d.margin, 4), "crop": how, "clarification": d.status == "ambiguous",
                     "latency_ms": ms, "models_invoked": ["detector", "embedder"], "blocked_models": [],
                     "synthetic": c["synthetic"], "added_case": False,
                     "tuned": is_tuned("objects", c["id"], c["path"], c["coil"]),
                     "thresholds": {"min_similarity": thr, "margin": margin, "source": src}})


# ======================================================================= worker: transitions (state + DB)
def memory_state(repo) -> dict:
    p = repo.active_parking()
    objs = repo.list_objects()
    prods = repo.list_products()
    return {"parking": (p["floor"], p["zone"], p["bay_raw"], p["landmark"]) if p else None,
            "objects": sorted(o["name"] for o in objs),
            "locations": {o["name"]: (repo.latest_confirmed(o["id"]) or {}).get("location") for o in objs},
            "products": sorted((x["name"], x["quantity_value"], (repo.latest_price(x["id"]) or {}).get("price"))
                               for x in prods)}


def transition_scripts(G):
    pk = {e["id"]: [REPO_ROOT / p for p in e["frames"]] for e in G["parking"]}
    pr = {e["id"]: [REPO_ROOT / p for p in e["frames"]] for e in G["products"]}
    st = G["objects"]["story"]
    ob = lambda k: [REPO_ROOT / st[k]] if isinstance(st[k], str) else [REPO_ROOT / x for x in st[k]]
    R = "remember where i parked"
    # step: (text, frames, advance_s, expect_any(list of substrings), expect_write(bool), extra_check(name) | None)
    return {
        "parking_no": [(R, pk["p01_b2_c_047/normal"], 1, ["near bay 047"], False, None),
                       ("no", None, 2, ["won't save"], False, "no_parking")],
        "parking_cancel": [(R, pk["p01_b2_c_047/normal"], 1, ["near bay 047"], False, None),
                           ("cancel", None, 2, ["won't save", "Okay"], False, "no_parking")],
        "parking_new_command": [(R, pk["p01_b2_c_047/normal"], 1, ["near bay 047"], False, None),
                                ("where did i park", [], 2, ["don't have a saved parking"], False, "no_parking"),
                                ("yes", None, 1, ["nothing to confirm"], False, "no_parking")],
        "parking_expiry": [(R, pk["p01_b2_c_047/normal"], 1, ["near bay 047"], False, None),
                           ("yes", None, 11, ["timed out"], False, "no_parking")],
        "parking_confirm_restart_recall_verify": [
            (R, pk["p01_b2_c_047/normal"], 1, ["near bay 047"], False, None),
            ("yes", None, 2, ["saved your parking"], True, "bay_047"),
            ("__restart__", None, 0, [], False, None),
            ("where did i park", [], 3600, ["near bay 047, at"], False, "recall_no_camera_no_qwen"),
            ("is this where i parked", pk["p02_b2_c_042/normal"], 60, ["C-042", "Your saved parking location is C-047"],
             False, "bay_047"),
            ("remember where i parked", pk["p13_conflict_047_vs_048/normal"], 60,
             ["check", "disagreed", "couldn't read"], False, "bay_047"),
            ("no", None, 1, ["won't save", "Okay"], False, "bay_047"),
            ("remember where i parked", pk["p09_b2_pillar14/normal"], 60, ["pillar 14"], False, "bay_047"),
            ("cancel", None, 1, ["Okay"], False, "bay_047"),
            ("__stale__", pk["p03_b1_a_012/normal"], 60, ["out of date"], False, "bay_047")],
        "object_story": [
            ("remember my work bottle on my study desk", ob("register"), 1,
             ["Should I remember this as your work bottle on your study desk?"], False, None),
            ("yes", None, 2, ["remember your work bottle"], True, "bottle_desk"),
            ("scan the kitchen shelf", ob("scan_shelf_without"), 60, ["don't see any of your"], False, "bottle_desk"),
            ("scan the kitchen shelf", ob("scan_shelf"), 60, ["This looks like your work bottle"], False, "bottle_desk"),
            ("no", None, 2, ["keep the previous location"], False, "bottle_desk"),
            ("scan the kitchen shelf", ob("scan_shelf"), 60, ["This looks like your work bottle"], False, "bottle_desk"),
            ("yes", None, 2, ["updated the location"], True, "bottle_shelf"),
            ("__restart__", None, 0, [], False, None),
            ("where is my work bottle", [], 600, ["on the kitchen shelf at"], False, "recall_no_camera_no_qwen"),
            ("is this my work bottle", ob("is_this"), 30,
             ["Yes, this looks like your work bottle", "show me your work bottle again"], False, "bottle_shelf"),
            ("forget my work bottle", [], 5, ["Should I forget your work bottle?"], False, "bottle_shelf"),
            ("yes", None, 2, ["forgot your work bottle"], True, "no_objects")],
        "shopping": [
            ("remember the price of this product", pr["pr01_coffee_500_499"], 1, ["499 rupees", "Should I remember"], False, None),
            ("yes", None, 2, ["saved the price"], True, "coffee_499"),
            ("__restart__", None, 0, [], False, None),
            ("is this cheaper than last time", pr["pr02_coffee_500_449"], 60,
             ["You can save 50 rupees, approximately 10.02 percent"], False, "coffee_499"),
            ("is this cheaper than last time", pr["pr04_coffee_250_260"], 60, ["per 100 g"], False, "coffee_499"),
            ("cancel", None, 1, ["Okay", "won't compare"], False, "coffee_499"),
            ("remember the price of this product", pr["pr06_coffee_multi_price"], 60, ["couldn't find a price", "couldn't read the label", "I also see"],
             False, "coffee_499"),
            ("is this cheaper than last time", pr["pr08_coffee_missing_currency"], 60, ["previous price was 499"], False, "coffee_499"),
            ("remember the price of this product", pr["pr09_sample_tea_zero"], 60, ["Sample Tea", "Should I remember"], False, None),
            ("yes", None, 2, ["saved the price"], True, "tea_zero"),
            ("is this cheaper than last time", pr["pr10_sample_tea_50"], 60, ["previous price was zero"], False, "tea_zero")],
    }


def _check(name, o, tr) -> bool | None:
    st = memory_state(o.repo)
    if name is None:
        return None
    if name == "no_parking":
        return st["parking"] is None
    if name == "bay_047":
        return st["parking"] is not None and st["parking"][2] == "047"
    if name == "recall_no_camera_no_qwen":
        return (not tr.camera_activated) and (not o.hub.qwen_loaded())
    if name == "bottle_desk":
        return st["locations"].get("work bottle") == "on my study desk" or st["locations"].get("work bottle") == "on your study desk"
    if name == "bottle_shelf":
        return st["locations"].get("work bottle") == "on the kitchen shelf"
    if name == "no_objects":
        return st["objects"] == []
    if name == "coffee_499":
        return any(p[0] == "Example Coffee" and p[2] == "499" for p in st["products"])
    if name == "tea_zero":
        return any(p[0] == "Sample Tea" and p[2] == "0" for p in st["products"])
    return None


def worker_transitions(a, out: Path):
    sink = JsonlSink(out / "predictions.jsonl")
    trials = JsonlSink(out / "trials.jsonl")
    G = gt()
    scripts = transition_scripts(G)
    if os.environ.get("BRC_SMOKE_SCRIPTS"):
        scripts = {k: v for k, v in scripts.items() if k in os.environ["BRC_SMOKE_SCRIPTS"].split(",")}
    for sname, steps in scripts.items():
        key0 = f"trans|{a.backend}|t{a.threads}|{sname}"
        if f"{key0}|done" in sink.done:
            continue
        tmp = Path(tempfile.mkdtemp(prefix="brc_tr_"))
        o, cam, clock, s = make_agent(a.backend, a.threads, tmp / "t.db", out / "logs")
        for i, (text, frames, adv, expect, write, chk) in enumerate(steps):
            if text == "__restart__":
                o.close()
                o2, cam2, _, _ = make_agent(a.backend, a.threads, tmp / "t.db", out / "logs")
                o2.clock = clock; o2.fsm.clock = clock; o2.tools.clock = clock
                cam2.clock = clock
                o, cam = o2, cam2
                continue
            stale = text == "__stale__"
            if stale:
                text, cam.age_s = "remember where i parked", 120.0
            clock.advance(adv)
            if frames is not None:
                cam.set_view(frames)
            before = memory_state(o.repo)
            tr = o.handle_text(text, speak=False)
            cam.age_s = 0.0
            after = memory_state(o.repo)
            changed = before != after
            resp_ok = any(x in tr.response for x in expect)
            c = _check(chk, o, tr)
            row = {"key": f"{key0}|{i}", "phase": "transition", "backend": a.backend, "threads": a.threads,
                   "script": sname, "step": i, "command": text + (" [stale frames]" if stale else ""),
                   "response": tr.response, "expect_any": expect, "response_ok": resp_ok, "db_check": chk,
                   "db_ok": c, "expected_write": write, "memory_changed": changed,
                   "unintended_write": changed and not write, "missing_write": write and not changed,
                   "passed": resp_ok and c in (None, True) and not (changed and not write) and not (write and not changed),
                   "models_invoked": tr.models_invoked, "camera_activated": tr.camera_activated,
                   "clarification": tr.extra.get("clarification", False), "compute_ms": tr.compute_ms,
                   "qwen_calls": qwen_summary(tr.extra.get("qwen_calls", []))}
            sink.write(row)
            for j, qc in enumerate(tr.extra.get("qwen_calls", [])):
                trials.write({"key": f"{key0}|{i}|call{j}", "phase": "qwen_call", "context": "transition",
                              "backend": a.backend, "threads": a.threads, **qwen_summary([qc])[0]})
            print(f"[{a.backend}] {sname}#{i} {'PASS' if row['passed'] else 'FAIL'} {text!r} -> {tr.response[:90]}",
                  flush=True)
        o.close()
        sink.write({"key": f"{key0}|done", "phase": "transition_done", "backend": a.backend, "script": sname})
        shutil.rmtree(tmp, ignore_errors=True)


# ======================================================================= worker: workflow replays (WAV -> WAV)
def worker_workflow(a, out: Path):
    from b_recall.demo import SCENARIOS, run_scenario

    sink = JsonlSink(out / "trials.jsonl")
    for rep in range(a.reps):
        for name in SCENARIOS:
            key0 = f"wf|{a.backend}|t{a.threads}|{name}|rep{rep}"
            if f"{key0}|done" in sink.done:
                continue
            tmp = Path(tempfile.mkdtemp(prefix="brc_wf_"))
            r = run_scenario(name, threads=a.threads, out_root=tmp, tts=True, verbose=False, backend=a.backend)
            for t in r["turns"]:
                if "wav" not in t:
                    continue
                kind = ("confirmation" if t["wav"] in ("yes", "no") else
                        "recall" if not t["camera_activated"] else "vision")
                sink.write({"key": f"{key0}|{t['step']}", "phase": "workflow", "backend": a.backend,
                            "threads": a.threads, "story": name, "rep": rep, "step": t["step"], "wav": t["wav"],
                            "kind": kind, "passed": t["passed"], "e2e_first_audio_ms": t["compute_ms_to_first_audio"],
                            "total_ms": t["total_ms"], "asr_ms": t["stages_ms"].get("speech_recognition"),
                            "tts_first_audio_ms": (t["tts"] or {}).get("first_audio_ms"),
                            "models_invoked": t["models_invoked"], "n_qwen_calls": len(t.get("qwen_calls", [])),
                            "qwen_ms": sum((c.get("total_ms") or 0) for c in t.get("qwen_calls", [])),
                            "response": t["response"]})
            sink.write({"key": f"{key0}|done", "phase": "workflow_done", "backend": a.backend, "threads": a.threads,
                        "story": name, "rep": rep, "passed": r["passed"], "n_passed": r["n_passed"],
                        "n_turns": r["n_turns"], "peak_rss_mb_python": r["peak_rss_mb"],
                        "peak_rss_mb_qwen_server": r.get("qwen_server_peak_rss_mb")})
            print(f"[{a.backend} t{a.threads}] workflow {name} rep{rep}: {r['n_passed']}/{r['n_turns']}", flush=True)
            shutil.rmtree(tmp, ignore_errors=True)


# ======================================================================= worker: standalone model timing
def worker_standalone(a, out: Path):
    import cv2

    from b_recall.utils.profiler import Profiler

    sink = JsonlSink(out / "trials.jsonl")
    s = load_settings()
    img = {k: cv2.imread(str(REPO_ROOT / v)) for k, v in STANDALONE_INPUTS.items()}
    key0 = f"model|{a.backend}|t{a.threads}"

    def series(model, fn, warmup, runs, stage_names=None, prof=None):
        if f"{key0}|{model}|done" in sink.done:
            return
        t0 = time.perf_counter()
        fn()                                   # first inference (after load)
        first = (time.perf_counter() - t0) * 1000
        sink.write({"key": f"{key0}|{model}|first", "phase": "model_call", "backend": a.backend, "threads": a.threads,
                    "model": model, "kind": "first", "ms": first})
        for _ in range(max(0, warmup - 1)):
            fn()
        for i in range(runs):
            if prof:
                prof.reset()
            t0 = time.perf_counter()
            extra = fn()
            ms = (time.perf_counter() - t0) * 1000
            row = {"key": f"{key0}|{model}|{i}", "phase": "model_call", "backend": a.backend, "threads": a.threads,
                   "model": model, "kind": "warm", "run": i, "ms": ms}
            if prof:
                row["stages_ms"] = {k: v for k, v in prof.totals().items() if not stage_names or k in stage_names}
            if isinstance(extra, dict):
                row.update(extra)
            sink.write(row)
        sink.write({"key": f"{key0}|{model}|done", "phase": "model_done", "backend": a.backend, "threads": a.threads,
                    "model": model, "warmup": warmup, "runs": runs, "peak_rss_mb_python": vm_hwm_mb()})
        print(f"[{a.backend} t{a.threads}] {model}: first {first:.0f} ms, {runs} warm runs", flush=True)

    if a.backend == "baseline":
        from b_recall.vision.detector import make_detector
        from b_recall.vision.embedder import make_embedder
        from b_recall.vision.ocr import OcrEngine
        from b_recall.vision.preprocessing import center_crop

        prof = Profiler()
        loads = {}
        t0 = time.perf_counter()
        ocr = OcrEngine(s.models_dir / s.get("ocr.det_model"), s.models_dir / s.get("ocr.rec_model"), threads=a.threads,
                        profiler=prof, min_conf=s.get("ocr.min_rec_confidence"), limit_side=s.get("ocr.det_limit_side"),
                        thresh=s.get("ocr.det_thresh"), box_thresh=s.get("ocr.box_thresh"),
                        unclip_ratio=s.get("ocr.unclip_ratio"))
        loads["ppocrv5_det+rec"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); det = make_detector(s, threads=a.threads); loads[det.name] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); emb = make_embedder(s, threads=a.threads); loads["mobilenet_v3_small"] = (time.perf_counter() - t0) * 1000
        for m, v in loads.items():
            if f"{key0}|{m}|load" not in sink.done:
                sink.write({"key": f"{key0}|{m}|load", "phase": "model_call", "backend": a.backend,
                            "threads": a.threads, "model": m, "kind": "load", "ms": v})
        crop = center_crop(img["object_query"], 0.5)[0]
        series("ppocrv5_det+rec", lambda: {"n_lines": len(ocr.run(img["parking_frame"]))}, a.warmup, a.runs,
               ("ocr_text_detection", "ocr_postprocessing", "ocr_text_recognition"), prof)
        series(det.name, lambda: {"n_dets": len(det.detect(img["object_query"]))}, a.warmup, a.runs)
        series("mobilenet_v3_small", lambda: emb.embed(crop) is None and None, a.warmup, a.runs)
        return
    # VLM prompts (qwen or lfm)
    from b_recall.vlm.qwen_perception import perception_class, reference_crop

    sec, tag = FULL_VLM[a.backend]
    q = perception_class(sec)(load_settings({sec: {"log_dir": str(out / "logs")}}), a.threads)
    if bench_overrides():
        q = perception_class(sec)(_deep(load_settings({sec: {"log_dir": str(out / "logs")}}), bench_overrides()),
                                  a.threads)
    if f"{key0}|{tag}|load" not in sink.done:
        load = q.server.start()
        sink.write({"key": f"{key0}|{tag}|load", "phase": "model_call", "backend": a.backend, "threads": a.threads,
                    "model": tag, "kind": "load", "ms": load, "placement": q.server.placement,
                    "note": "llama-server spawn -> /health OK (mmap; OS page cache may be warm)"})
    g = gt()["objects"]
    gal = {int(k): [reference_crop(cv2.imread(str(REPO_ROOT / p))) for p in v] for k, v in g["test_gallery"].items()}

    def call(fn):
        def run():
            res, rec = fn()
            return {"qwen": qwen_summary([rec])[0]}
        return run

    series(f"{tag}:parking-v1", call(lambda: q.read_parking_frame(img["parking_frame"])), a.warmup, a.runs)
    series(f"{tag}:product-v1", call(lambda: q.read_product(img["product_frame"])), a.warmup, a.runs)
    series(f"{tag}:object-match-v1", call(lambda: q.match_objects(img["object_query"], gal)), a.warmup, a.runs)
    sink.write({"key": f"{key0}|{tag}|server_peak|{time.time():.0f}", "phase": "model_mem", "backend": a.backend,
                "threads": a.threads, "model": tag, "peak_rss_mb_server": q.server.hwm_mb(),
                "peak_rss_mb_python": vm_hwm_mb()})
    q.close()


# ======================================================================= environment
def environment(out: Path, args) -> dict:
    import importlib

    import psutil

    from b_recall.setup_models import sha256

    s = load_settings()
    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    flags = ""
    try:
        flags = next(l.split(":", 1)[1] for l in open("/proc/cpuinfo") if l.startswith("flags"))
    except Exception:
        pass
    vers = {}
    for m in ["numpy", "cv2", "onnxruntime", "ai_edge_litert", "vosk", "piper", "psutil"]:
        try:
            vers[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception as e:
            vers[m] = f"unavailable: {e}"
    md = s.models_dir
    qwen_files = {}
    for k in ("model", "mmproj"):
        p = md / s.get(f"qwen.{k}")
        qwen_files[p.name] = {"bytes": p.stat().st_size if p.exists() else None,
                              "sha256": sha256(p) if p.exists() else None}
    binv = None
    try:
        binv = subprocess.run([str(md / s.get("qwen.server_binary")), "--version"], capture_output=True, text=True,
                              timeout=30).stderr.strip().splitlines()[-2:]
    except Exception as e:
        binv = f"unavailable: {e}"
    from b_recall.vlm.prompts import PROMPT_VERSIONS

    env = {"created": datetime.now().astimezone().isoformat(), "cpu": cpu, "logical_cpus": os.cpu_count(),
           "isa_flags": [f for f in ("avx2", "avx512f", "avx512_vnni", "amx_tile", "amx_int8", "amx_bf16")
                         if f in flags.split()],
           "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 2), "os": platform.platform(),
           "python": platform.python_version(), "packages": vers, "gpu": "none (no CUDA device; CUDA results: none)",
           "llama_cpp": {"tag": "b13401", "commit": "e9be3d8f6701ee7ef1989ebaa337639817f68d2d", "binary_version": binv,
                         "build": "Release, GGML_NATIVE=ON, CPU only, LLAMA_CURL=OFF, LLAMA_OPENSSL=OFF, static"},
           "qwen": {"repo": "Qwen/Qwen3-VL-4B-Instruct-GGUF", "revision": "1cd86afb9a95c410a6038ab3b40d8b578c892266",
                    "license": "Apache-2.0", "files": qwen_files, "precision": "LLM Q4_K_M, mmproj F16",
                    "context": s.get("qwen.context"), "prompt_versions": PROMPT_VERSIONS,
                    "max_tokens": {"parking": 128, "product": 160, "object_match": 48},
                    "label_max_side": s.get("qwen.label_max_side"), "scene_max_side": s.get("qwen.scene_max_side"),
                    "ref_tile": [s.get("qwen.ref_tile_w"), s.get("qwen.ref_tile_h")],
                    "parking_max_frames": s.get("qwen.parking_max_frames"),
                    "decoding": "temperature 0, top_k 1, seed 42, cache_prompt=false, --cache-ram 0, 1 slot",
                    "gpu_offload": "-ngl 0 --no-mmproj-offload"},
           "lfm": _lfm_env(s, md) if any(b.strip().startswith("lfm") for b in args.backends.split(",")) else None,
           "baseline_precision": f"{s.get('detector.type')} FP32 ONNX, MobileNetV3-Small FP32 TFLite, PP-OCRv5 mobile det/rec FP32 ONNX",
           "source_frames": {"parking_and_products": "1280x720 JPEG", "objects": "1280x720 JPEG"},
           "args": vars(args), "bench_overrides": bench_overrides(), "bench_stories": sorted(bench_stories())}
    (out / "environment.json").write_text(json.dumps(env, indent=1, default=str))
    return env


def _lfm_env(s, md) -> dict:
    from b_recall.setup_models import sha256

    files = {}
    for k in ("model", "mmproj"):
        p = md / s.get(f"lfm.{k}")
        files[p.name] = {"bytes": p.stat().st_size if p.exists() else None, "sha256": sha256(p) if p.exists() else None}
    return {"repo": "LiquidAI/LFM3-VL-2B-GGUF", "revision": s.get("lfm.revision"), "license": "LFM Open License v1.0 (lfm1.0)",
            "files": files, "precision": "LLM Q4_K_M, mmproj F16", "context": s.get("lfm.context"),
            "prompts": "same frozen v1 prompts/schemas as qwen (untuned)",
            "label_max_side": s.get("lfm.label_max_side"), "scene_max_side": s.get("lfm.scene_max_side"),
            "image_max_tokens": s.get("lfm.image_max_tokens"), "parking_max_frames": s.get("lfm.parking_max_frames"),
            "decoding": "temperature 0, top_k 1, seed 42 (greedy; model card suggests temp 0.1 - greedy kept for parity)",
            "gpu_offload": "-ngl 0 --no-mmproj-offload", "runtime": "same llama.cpp b13401 CPU llama-server as qwen"}


# ======================================================================= parent
def plan_jobs(a) -> list[dict]:
    backends = [b.strip() for b in a.backends.split(",")]
    threads = [int(t) for t in str(a.threads).split(",")]
    t_hi = max(threads)
    jobs = []
    for b in backends:
        jobs.append({"phase": "accuracy", "backend": b, "threads": t_hi})
    for b in backends:
        jobs.append({"phase": "transitions", "backend": b, "threads": t_hi})
    qrun = {4: a.qwen_runs_t4, 1: a.qwen_runs_t1}
    for t in sorted(threads, reverse=True):
        for b in backends:
            reps = a.workflow_runs if b == "baseline" else (a.qwen_workflow_runs if t == t_hi else a.qwen_workflow_runs_t1)
            if reps is None:
                reps = a.workflow_runs
            if reps:
                jobs.append({"phase": "workflow", "backend": b, "threads": t, "reps": reps})
        for b in backends:
            if b in NO_OWN_MODEL:
                continue              # hybrid has no model of its own (Qwen prompts + baseline object models)
            runs = a.runs if b == "baseline" else (qrun.get(t) if qrun.get(t) is not None else a.runs)
            warm = a.warmup if b == "baseline" else (a.qwen_warmup if a.qwen_warmup is not None else a.warmup)
            jobs.append({"phase": "standalone", "backend": b, "threads": t, "runs": runs, "warmup": warm})
    if a.phases:
        keep = set(a.phases.split(","))
        jobs = [j for j in jobs if j["phase"] in keep]
    return jobs


def run_compare(a) -> int:
    run_id = a.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    root = LFM_RESULTS if any(b.strip().startswith("lfm") for b in a.backends.split(",")) else RESULTS
    out = root / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    if a.report_only:
        from b_recall.benchmarks.qwen_report import build_report

        build_report(out)
        return 0
    environment(out, a)
    jobs = plan_jobs(a)
    (out / "plan.json").write_text(json.dumps({"run_id": run_id, "jobs": jobs, "argv": sys.argv}, indent=1))
    print(f"run {run_id}: {len(jobs)} jobs -> {out}", flush=True)
    for j in jobs:
        cmd = [sys.executable, "-m", "b_recall.benchmarks.qwen_compare", "worker", "--out", str(out),
               "--phase", j["phase"], "--backend", j["backend"], "--threads", str(j["threads"]),
               "--runs", str(j.get("runs", 0)), "--warmup", str(j.get("warmup", 0)), "--reps", str(j.get("reps", 0)),
               "--seed", str(a.seed)] + (["--offline"] if a.offline else [])
        t0 = time.time()
        print(f"== {j} ==", flush=True)
        env = dict(os.environ, OMP_NUM_THREADS=str(j["threads"]))
        rc = subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode
        with (out / "jobs.jsonl").open("a") as f:
            f.write(json.dumps({**j, "rc": rc, "wall_s": round(time.time() - t0, 1),
                                "finished": datetime.now().astimezone().isoformat()}) + "\n")
    from b_recall.benchmarks.qwen_report import build_report

    build_report(out)
    print(f"report: {out / 'report.md'}")
    return 0


def worker_main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", required=True); ap.add_argument("--phase", required=True)
    ap.add_argument("--backend", required=True); ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--runs", type=int, default=0); ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--reps", type=int, default=0); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    if a.offline:
        block_network_except_loopback()
    out = Path(a.out)
    {"accuracy": worker_accuracy, "transitions": worker_transitions, "workflow": worker_workflow,
     "standalone": worker_standalone}[a.phase](a, out)
    return 0


if __name__ == "__main__":
    sys.exit(worker_main())
