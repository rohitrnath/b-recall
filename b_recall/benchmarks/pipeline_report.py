"""Cross-pipeline decision report: baseline, qwen, hybrid, lfm, lfm-hybrid and design variants.

Reads finished/partial comparison runs (predictions.jsonl, trials.jsonl) - never writes into them - and
writes one report. Every number is computed from measured rows; missing measurements print as
"not measured". Cascade rows are COMPOSED offline from measured per-case outputs of two pipelines on the same
cases (policy applied without looking at ground truth); they are labelled as such, not end-to-end runs.

  python -m b_recall.benchmarks.pipeline_report --qwen-run <dir> --lfm-run <dir> [--variant name=dir ...] --out <file>
"""
from __future__ import annotations

import argparse
import json
import statistics as stt
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from b_recall.benchmarks.qwen_report import SCORERS, _load

UNTUNED_NOTE = "untuned = excludes pr03, pr05, pr06, pr08, pr14, p09, p12 and the tuned object set (rows with tuned=false)"


def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def fms(v):
    if v is None:
        return "not measured"
    return f"{v / 1000:.1f} s" if v >= 1000 else f"{v:.0f} ms"


def pc(n, d):
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else "n/a"


def acc_rows(run: Path, backend: str) -> dict:
    rows = [r for r in _load(run / "predictions.jsonl") if r.get("phase") == "accuracy" and r.get("backend") == backend]
    return {(r["story"], r["case_id"]): r for r in rows}


def summarize(rows: dict) -> dict:
    """Accuracy per story (full + untuned), object false accepts, per-case latency p50/p90 per story."""
    out = {}
    by = defaultdict(list)
    for (st, _), r in rows.items():
        by[st].append(r)
    for st, rs in by.items():
        for sub, sel in (("full", rs), ("untuned", [r for r in rs if not r.get("tuned")])):
            sc = [(r, SCORERS[st](r)) for r in sel]
            if st == "parking":
                rd = [o for r, o in sc if r["truth"].get("expect", "read") == "read"]
                out[(st, sub)] = (sum(o["exact"] for o in rd), len(rd))
                out[(st + "_all", sub)] = (sum(o["success"] for _, o in sc), len(sc))
            elif st == "products":
                rd = [o for r, o in sc if r["truth"].get("expect", "read") == "read"]
                out[(st, sub)] = (sum(o["success"] for o in rd), len(rd))
                out[(st + "_all", sub)] = (sum(o["success"] for _, o in sc), len(sc))
            else:
                out[(st, sub)] = (sum(o["success"] for _, o in sc), len(sc))
                un = [o for _, o in sc if not o["known"]]
                out[("objects_fa", sub)] = (sum(o["fa"] for o in un), len(un))
        lat = [r["latency_ms"] for r in rs]
        out[(st, "p50")], out[(st, "p90")] = q(lat, 0.5), q(lat, 0.9)
        out[(st, "n")] = len(rs)
    allrows = list(rows.values())
    out[("all", "p50")], out[("all", "p90")] = q([r["latency_ms"] for r in allrows], .5), q([r["latency_ms"] for r in allrows], .9)
    return out


# ------------------------------------------------------------------ cascades (composition of measured rows)
def needs_vlm_label(r) -> bool:
    """Baseline label reading is not trustworthy -> ask the VLM. Uses only the baseline's own output."""
    p = r.get("pred") or {}
    if r["clarification"] or not p:
        return True
    if r["story"] == "parking":
        return bool(p.get("ambiguous") or p.get("alternatives")) or all(p.get(f) is None for f in ("floor", "zone", "bay_raw"))
    return bool(p.get("ambiguous")) or p.get("price") is None


def cascade_labels(base: dict, vlm: dict) -> dict:
    out = {}
    for k, b in base.items():
        if k[0] not in ("parking", "products") or k not in vlm:
            continue
        if needs_vlm_label(b):
            v = dict(vlm[k]); v["latency_ms"] = b["latency_ms"] + vlm[k]["latency_ms"]; v["cascade"] = "vlm"
            out[k] = v
        else:
            out[k] = dict(b, cascade="baseline")
    return out


def cascade_objects_verify(base: dict, vlm: dict) -> dict:
    """Baseline embedding match must be confirmed by the VLM's anonymous-ID selection, else 'unknown'."""
    out = {}
    for k, b in base.items():
        if k[0] != "objects" or k not in vlm:
            continue
        r = dict(b)
        if b["pred"] is not None:
            r["latency_ms"] = b["latency_ms"] + vlm[k]["latency_ms"]
            if str(vlm[k]["pred"]) != str(b["pred"]):
                r["pred"] = None
            r["cascade"] = "verified"
        out[k] = r
    return out


def cascade_objects_band(base: dict, vlm: dict, thr: float = 0.54, band: float = 0.08) -> dict:
    """VLM decides only when the baseline cosine score is within +-band of the calibrated threshold."""
    out = {}
    for k, b in base.items():
        if k[0] != "objects" or k not in vlm:
            continue
        s = b.get("score")
        if s is not None and abs(float(s) - thr) <= band:
            r = dict(vlm[k]); r["latency_ms"] = b["latency_ms"] + vlm[k]["latency_ms"]; r["cascade"] = "vlm"
        else:
            r = dict(b)
        out[k] = r
    return out


def transcribe_rules(vlm: dict, min_agree: float = 0.5) -> dict:
    """Design variant 'VLM transcribes, rules parse': the VLM's own recorded transcription (sign_lines /
    label_lines of each call, as returned) is fed to the baseline's deterministic parsers
    (parking_memory.extract_frame + consensus, product_memory.extract_product). No extra inference and no OCR:
    re-parsed offline from the raw outputs recorded in the run; latency = the VLM case latency."""
    from b_recall.benchmarks.qwen_compare import _parking_pred, _product_pred
    from b_recall.skills import parking_memory as pm
    from b_recall.skills import product_memory as prm
    from b_recall.skills.text_utils import Row

    def rows_of(raw, key):
        try:
            ls = json.loads(raw or "").get(key) or []
        except Exception:
            return []
        return [Row(text=str(t).strip(), conf=1.0, height=30.0, cx=0.0, cy=40.0 * i) for i, t in enumerate(ls) if str(t).strip()]

    out = {}
    for k, r in vlm.items():
        if k[0] not in ("parking", "products"):
            continue
        calls = r.get("qwen_calls") or []
        n = dict(r, clarification=False, clarification_reason=None)
        if k[0] == "parking":
            reads = [pm.extract_frame(rows_of(c.get("raw"), "sign_lines")) for c in calls]
            n["pred"] = _parking_pred(pm.consensus(reads, None, min_agree)) if reads else None
        else:
            rws = rows_of(calls[0].get("raw"), "label_lines") if calls else []
            n["pred"] = _product_pred(prm.extract_product(rws)) if rws else None
        out[k] = n
    return out


# ------------------------------------------------------------------ timing / memory
def workflow(run: Path, backend: str) -> dict:
    tr = _load(run / "trials.jsonl")
    out = {}
    for t in (4, 1):
        v = [r["e2e_first_audio_ms"] for r in tr if r.get("phase") == "workflow" and r.get("backend") == backend
             and int(r.get("threads", 0)) == t and r.get("kind") == "vision"]
        done = [r for r in tr if r.get("phase") == "workflow_done" and r.get("backend") == backend and int(r.get("threads") or 0) == t]
        out[t] = {"n": len(v), "p50": q(v, .5), "p90": q(v, .9), "reps": len(done),
                  "pass": (sum(1 for d in done if d.get("passed")), len(done)),
                  "rss_py": max([d.get("peak_rss_mb_python") or 0 for d in done], default=None),
                  "rss_srv": max([d.get("peak_rss_mb_qwen_server") or 0 for d in done], default=None)}
    return out


def standalone(run: Path, backend: str) -> dict:
    tr = _load(run / "trials.jsonl")
    g = defaultdict(list)
    mem = {}
    for r in tr:
        if r.get("backend") != backend:
            continue
        if r.get("phase") == "model_call" and r.get("kind") == "warm":
            g[(r["model"], int(r["threads"]))].append(r["ms"])
        if r.get("phase") == "model_mem":
            mem[int(r["threads"])] = r.get("peak_rss_mb_server")
    return {k: {"n": len(v), "p50": q(v, .5), "p90": q(v, .9)} for k, v in g.items()}, mem


CONTENDED_WF = {("lfm_router_20261217", "lfm-router", 4): " (contended: C++ CPU work 19:07:54-19:11:07)"}


def _wf_label(jobs, b, t, d):
    run = None
    planned = [j.get("reps") for j in jobs if j.get("phase") == "workflow" and j.get("backend") == b
               and int(j.get("threads", 0)) == t]
    if not planned and b == "hybrid":
        planned = [5]          # agreed hybrid workflow count (5 per story); interrupted mid-run
    partial = ""
    if planned and planned[0] and d["reps"] < 3 * int(planned[0]):
        partial = f" (partial: {d['reps']} of {3 * int(planned[0])} planned replays; interrupted)"
    elif not planned:
        partial = " (partial: interrupted)"
    cont = ""
    if b == "lfm-router" and t == 4:
        cont = " (contended: C++ CPU work 19:07:54-19:11:07)"
    return partial, cont


def transitions(run: Path, backend: str):
    rs = [r for r in _load(run / "predictions.jsonl") if r.get("phase") == "transition" and r.get("backend") == backend]
    return sum(1 for r in rs if r.get("passed")), len(rs)


def build(a) -> str:
    qrun, lrun = Path(a.qwen_run), Path(a.lfm_run)
    L = []
    w = L.append
    missing: list = []
    pipes = {}   # name -> (rows, source note)
    for b in ("baseline", "qwen", "hybrid"):
        pipes[b] = (acc_rows(qrun, b), qrun.name)
    for b in ("lfm", "lfm-hybrid"):
        pipes[b] = (acc_rows(lrun, b), lrun.name)
    lb = acc_rows(lrun, "baseline")
    variants = []
    for spec in a.variant or []:
        name, d = spec.split("=", 1)
        if not (Path(d) / "predictions.jsonl").exists() and not (Path(d) / "trials.jsonl").exists():
            missing.append(f"{name} ({d})")
            continue
        variants.append(spec)
    for spec in variants:
        name, d = spec.split("=", 1)
        backend = name.split(":")[0]
        pipes[name.split(":", 1)[1] if ":" in name else name] = (acc_rows(Path(d), backend), Path(d).name)
    # cascades (composition)
    comp = {}
    for vlm in ("qwen", "lfm") + tuple(k for k in pipes if k.startswith("lfm+")):
        vr = pipes.get(vlm, ({}, ""))[0]
        base = pipes["baseline"][0] if vlm == "qwen" else (lb or pipes["baseline"][0])
        if not vr:
            continue
        rows = {}
        rows.update(cascade_labels(base, vr))
        rows.update(cascade_objects_verify(base, vr))
        comp[f"cascade[{vlm}]: labels on doubt + object verify"] = rows
        rows2 = {}
        rows2.update(cascade_labels(base, vr))
        rows2.update(cascade_objects_band(base, vr))
        comp[f"cascade[{vlm}]: labels on doubt + objects in score band"] = rows2
    for vlm in [k for k in pipes if k in ("qwen", "lfm") or k.startswith("lfm+")]:
        vr = pipes[vlm][0]
        tr = transcribe_rules(vr)
        if tr:
            objs = {k: v for k, v in vr.items() if k[0] == "objects"}
            comp[f"{vlm} transcribe->rules (labels re-parsed; objects as {vlm})"] = {**tr, **objs}
            base = pipes["baseline"][0] if vlm == "qwen" else (lb or pipes["baseline"][0])
            bobj = {k: v for k, v in base.items() if k[0] == "objects"}
            comp[f"{vlm}-hybrid transcribe->rules (labels re-parsed; objects baseline)"] = {**tr, **bobj}
            comp[f"cascade[{vlm} transcribe->rules]: labels on doubt, objects baseline"] = {**cascade_labels(base, tr), **bobj}
    S = {k: summarize(v[0]) for k, v in pipes.items() if v[0]}
    S.update({k: summarize(v) for k, v in comp.items() if v})

    def cell(s, key, sub):
        v = s.get((key, sub))
        return pc(*v) if v else "not measured"

    w("## Accuracy (4 threads, all cases; per-case latency from the accuracy phase)\n")
    w("**Latency caveat (accuracy phase):** these per-case latencies are indicative only and are not headline "
      "runtimes. lfm accuracy (13:29-14:20 IST) ran alone. lfm-hybrid accuracy (14:20-15:07 IST) overlapped two "
      "other LFM accuracy runs from 14:27 to about 14:36 IST (parking cases p11..n01 took 37-99 s). "
      "lfm+rules accuracy (19:00:44-19:03:05) and the start of lfm-router accuracy (19:03:11-19:04:32) overlapped "
      "C++ project CPU work. Qwen-run latencies: another job shared the VM from about 10:29 IST. Headline runtimes "
      "come only from the isolated timing phases (standalone / workflow) in the clean-runtime table below.\n")
    w(f"Story metrics: parking = exact floor/zone/bay/landmark on readable signs; shopping = name+pack+price+MRP exact "
      f"on readable labels; objects = correct decision over known + unknown queries. {UNTUNED_NOTE}.\n")
    w("| pipeline | parking exact | parking untuned | shopping success | shopping untuned | objects overall | objects untuned | "
      "object false accepts | median / p90 per-case latency (parking, shopping, objects) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for k, s in S.items():
        lat = " ; ".join(f"{fms(s.get((st, 'p50')))} / {fms(s.get((st, 'p90')))}" for st in ("parking", "products", "objects"))
        if k in ("lfm-hybrid", "lfm+rules", "lfm-router") or k.startswith(("lfm+rules", "lfm-router", "cascade[lfm")):
            lat += " (partly contended)"
        elif "lfm" in k:
            lat += " (accuracy phase, indicative)"
        w(f"| {k} | {cell(s, 'parking', 'full')} | {cell(s, 'parking', 'untuned')} | {cell(s, 'products', 'full')} | "
          f"{cell(s, 'products', 'untuned')} | {cell(s, 'objects', 'full')} | {cell(s, 'objects', 'untuned')} | "
          f"{cell(s, 'objects_fa', 'full')} | {lat} |")
    w("")
    w("Secondary (all label cases incl. ambiguous / missing / non-sign, success = correct read or correct refusal):\n")
    w("| pipeline | parking all cases | shopping all cases |")
    w("|---|---|---|")
    for k, s in S.items():
        w(f"| {k} | {cell(s, 'parking_all', 'full')} | {cell(s, 'products_all', 'full')} |")
    w("")
    # cascade trigger rates
    for k, rows in comp.items():
        if not k.startswith("cascade"):
            continue
        n = defaultdict(lambda: [0, 0])
        for (st, _), r in rows.items():
            n[st][1] += 1
            n[st][0] += r.get("cascade") in ("vlm", "verified")
        w(f"- {k}: VLM called on " + ", ".join(f"{st} {a}/{b}" for st, (a, b) in n.items()))
    w("\n'transcribe->rules' rows re-parse the VLM's recorded sign_lines / label_lines with the baseline's "
      "deterministic parsers (no OCR, no extra inference); objects are the VLM's own selections.")
    w("\nCascade rows are composed from the two pipelines' measured per-case outputs on identical inputs; latency = "
      "baseline latency + VLM latency when the VLM is called. Not an end-to-end run.\n")
    # transitions + workflow + standalone
    w("## State transitions and workflow replays\n")
    w("| pipeline | transitions passed | workflow threads | replays | vision turn end-of-speech -> first audio p50 / p90 | "
      "replays passed | peak RSS python / VLM server MB |")
    w("|---|---|---|---|---|---|---|")
    vruns = [(spec.split("=", 1)[0].split(":")[0], Path(spec.split("=", 1)[1])) for spec in variants]
    for b, run in [("baseline", qrun), ("qwen", qrun), ("hybrid", qrun), ("baseline", lrun), ("lfm", lrun),
                   ("lfm-hybrid", lrun)] + vruns:
        tp = transitions(run, b)
        jobs = _load(run / "jobs.jsonl")
        if run.exists() and (run / "plan.json").exists():
            done = {(j.get("phase"), j.get("backend"), int(j.get("threads", 0))) for j in jobs}
            for j in json.loads((run / "plan.json").read_text()).get("jobs", []):
                if (j.get("phase"), j.get("backend"), int(j.get("threads", 0))) not in done:
                    jobs.append({**j, "rc": None, "interrupted": True})
        wf = workflow(run, b)
        shown = False
        for t, d in wf.items():
            if not d["n"]:
                continue
            shown = True
            lab = _wf_label(jobs, b, t, d)
            w(f"| {b} ({run.name}) | {pc(*tp)} | {t} | {d['reps']}{lab[0]} | {fms(d['p50'])} / {fms(d['p90'])}{lab[1]} | "
              f"{pc(*d['pass'])} | {d['rss_py'] or '-'} / {d['rss_srv'] or '-'} |")
        if not shown and tp[1] == 0 and not any(j.get("phase") == "workflow" and j.get("backend") == b for j in jobs):
            continue          # accuracy-only variant run: nothing to show here
        if not shown:
            crashed = [j for j in jobs if j.get("phase") == "workflow" and j.get("backend") == b and j.get("rc")]
            why = " (workflow job crashed: demo.py DB check on unsaved parking, fixed in b9e180e; not rerun)" if crashed else ""
            w(f"| {b} ({run.name}) | {pc(*tp)} | - | not measured{why} | - | - | - |")
    w("")
    w("Workflow labels: 'partial' = fewer completed replays than planned (run interrupted). lfm-router workflow t4 "
      "overlapped C++ CPU work from 19:07:54 to 19:11:07 IST, so it is **contended** and not a headline runtime.\n")
    w("## Standalone per-model timing (warm calls, fresh process per configuration)\n")
    w("| run | model / prompt | threads | n | p50 | p90 |")
    w("|---|---|---|---|---|---|")
    any_sa = False
    for b, run in (("baseline", qrun), ("qwen", qrun), ("baseline", lrun), ("lfm", lrun)):
        sa, mem = standalone(run, b)
        for (m, t), d in sorted(sa.items()):
            any_sa = True
            lab = " (contended: C++ CPU work 18:43-19:00 IST)" if (run == lrun and b == "lfm" and t == 1) else " (clean)"
            w(f"| {run.name} | {m} | {t} | {d['n']} | {fms(d['p50'])}{lab} | {fms(d['p90'])} |")
        for t, v in mem.items():
            if v:
                w(f"| {run.name} | {b} llama-server peak RSS | {t} | - | {v:.0f} MB | |")
    if not any_sa:
        w("| - | not measured | | | | |")
    w("")
    if missing:
        w("Requested variant runs that do not exist (never run): " + ", ".join(missing) + ".\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-run", required=True); ap.add_argument("--lfm-run", required=True)
    ap.add_argument("--variant", action="append", help="backend:label=run_dir, e.g. lfm:lfm+parkv2=results/lfm_comparison/x")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    txt = build(a)
    Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
