"""Builds report.md, trials.csv and anonymised examples from a compare run's JSONL files.

    python -m b_recall compare --report-only --run-id <run_id>
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics as stt
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from b_recall.config import load_settings

MODES = ("baseline", "hybrid", "qwen")
SPEC = {"model_runs": 100, "workflow_runs": 30}


def _load(p: Path) -> list[dict]:
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else f"{n}/0 (n/a)"


def ratio(n, d):
    return (100 * n / d) if d else None


def pp(a, b):
    return "" if a is None or b is None else f"{a - b:+.1f} pp"


def stats(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    p = lambda q: xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]
    return {"n": len(xs), "mean": stt.fmean(xs), "p50": p(0.5), "p95": p(0.95), "min": xs[0], "max": xs[-1]}


def fmt_ms(st, key="mean"):
    return "-" if not st else f"{st[key]:.0f}"


def anon(s: str) -> str:
    return "case-" + hashlib.sha1(s.encode()).hexdigest()[:8]


def dq(x):
    return None if x in (None, "None") else Decimal(str(x))


# ----------------------------------------------------------------------------- scoring
def score_parking(r):
    t, p = r["truth"], r["pred"] or {}
    fields = ("floor", "zone", "bay_raw", "landmark")
    exp = t.get("expect", "read")
    pv = {f: p.get(f) for f in fields}
    wrong = sum(1 for f in fields if pv[f] is not None and pv[f] != t.get(f))
    empty = all(v is None for v in pv.values())
    flagged = bool(p.get("ambiguous") or p.get("alternatives"))
    o = {"wrong_fields": wrong, "clar": r["clarification"]}
    if exp == "read":
        o["exact"] = (not r["clarification"]) and all(pv[f] == t.get(f) for f in fields)
        o["abstain"] = r["clarification"] or empty
        o["avoidable_refusal"] = o["abstain"]
        o["success"] = o["exact"]
    elif exp.startswith("ambiguous"):
        o["exact"] = (not r["clarification"]) and all(pv[f] == t.get(f) for f in fields)
        o["correct_clarification"] = r["clarification"] or flagged
        o["success"] = o["correct_clarification"]
        o["abstain"] = r["clarification"] or empty
    else:   # none
        o["success"] = empty or r["clarification"]
        o["correct_clarification"] = o["success"]
        o["abstain"] = True
    return o


def score_product(r):
    from b_recall.skills.product_memory import norm_name

    t, p = r["truth"], r["pred"] or {}
    exp = t.get("expect", "read")
    ident = bool(p) and norm_name(p.get("name") or "") == norm_name(t.get("name") or "") and \
        dq(p.get("quantity_value")) == dq(t.get("qty")) and p.get("quantity_unit") == t.get("unit")
    price_ok = bool(p) and dq(p.get("price")) == dq(t.get("price")) and p.get("currency") == t.get("currency") and \
        dq(p.get("mrp")) == dq(t.get("mrp"))
    o = {"identity": ident, "price": price_ok, "clar": r["clarification"]}
    if exp == "read":
        o["success"] = ident and price_ok and not r["clarification"]
        o["avoidable_refusal"] = r["clarification"] or (bool(p) and p.get("price") is None)
        o["unsupported_price"] = bool(p) and p.get("price") is not None and dq(p.get("price")) != dq(t.get("price"))
    else:   # ambiguous / missing_price: correct = no price claimed (asks / says none)
        o["success"] = r["clarification"] or (bool(p) and p.get("price") is None)
        o["correct_clarification"] = o["success"]
        o["unsupported_price"] = bool(p) and p.get("price") is not None
    return o


def score_object(r):
    t, p = r["truth"], r["pred"]
    if t is None:
        return {"known": False, "fa": p is not None, "success": p is None, "abstain": r["clarification"]}
    return {"known": True, "tp": p == t, "fr": p is None, "wrong": p is not None and p != t, "success": p == t,
            "abstain": r["clarification"]}


SCORERS = {"parking": score_parking, "products": score_product, "objects": score_object}


# ----------------------------------------------------------------------------- report
def build_report(out: Path):
    preds = _load(out / "predictions.jsonl")
    trials = _load(out / "trials.jsonl")
    env = json.loads((out / "environment.json").read_text()) if (out / "environment.json").exists() else {}
    acc = [r for r in preds if r.get("phase") == "accuracy"]
    L = []
    w = L.append
    banner = out / "final_partial.md"
    if banner.exists():
        w(banner.read_text().rstrip() + "\n")
    w(f"# Qwen3-VL-4B vs baseline perception - run {out.name}\n")
    w("All numbers below are local measurements from this run on a desktop x86-64 CPU (no GPU, no Qualcomm "
      "hardware). Nothing here is AR1 / HTP / Adreno data.\n")
    w("## Environment\n")
    w(f"- CPU: {env.get('cpu')} ({env.get('logical_cpus')} logical CPUs, ISA {', '.join(env.get('isa_flags', []))}), "
      f"RAM {env.get('ram_gb')} GB, {env.get('os')}, Python {env.get('python')}")
    q = env.get("qwen", {})
    w(f"- Qwen: {q.get('repo')}@{str(q.get('revision', ''))[:12]} ({q.get('license')}), {q.get('precision')}, context "
      f"{q.get('context')}, max tokens {q.get('max_tokens')}, prompts {q.get('prompt_versions')}, decoding: "
      f"{q.get('decoding')}, offload: {q.get('gpu_offload')}")
    lc = env.get("llama_cpp", {})
    w(f"- llama.cpp {lc.get('tag')} ({str(lc.get('commit', ''))[:7]}), {lc.get('build')}")
    w(f"- Images: source frames {env.get('source_frames')}; Qwen label/scene longest side "
      f"{q.get('label_max_side')}/{q.get('scene_max_side')} px, reference tiles {q.get('ref_tile')} px; "
      f"parking frames read by Qwen: up to {q.get('parking_max_frames')} of 5 (early stop on 2 agreeing)")
    w(f"- Baseline precision: {env.get('baseline_precision')}\n")

    w("## Accuracy on unique cases (perception only, fixed commands, 4 threads)\n")
    w("Unique cases are counted once (decoding is deterministic); timing repetitions are reported separately. "
      "'untuned' excludes every fixture inspected while the prompts were written (parking p01/p09/p12, products "
      "pr03/pr05/pr06/pr08/pr14, COIL object 13 and the first unknown query tried).\n")
    by = defaultdict(list)
    for r in acc:
        by[(r["backend"], r["story"])].append(r)

    def subsets(rows):
        return {"full": rows, "untuned": [r for r in rows if not r.get("tuned")],
                "original fixtures": [r for r in rows if not r.get("added_case")],
                "added glare cases": [r for r in rows if r.get("added_case")]}

    base_rates = {}
    w("### Parking\n")
    w("| mode | subset | exact fields (readable signs) | multi-number sign flagged | non-sign correctly empty | "
      "avoidable refusals | wrong field values | clarifications | median latency ms |")
    w("|---|---|---|---|---|---|---|---|---|")
    for m in MODES:
        for sname, rows in subsets(by.get((m, "parking"), [])).items():
            if not rows:
                continue
            sc = [(r, score_parking(r)) for r in rows]
            rd = [o for r, o in sc if r["truth"].get("expect", "read") == "read"]
            am = [o for r, o in sc if str(r["truth"].get("expect", "")).startswith("ambiguous")]
            nn = [o for r, o in sc if r["truth"].get("expect") == "none"]
            ex = sum(o["exact"] for o in rd)
            base_rates.setdefault(("parking exact", sname), {})[m] = ratio(ex, len(rd))
            lat = stats([r["latency_ms"] for r, _ in sc])
            w(f"| {m} | {sname} | {pct(ex, len(rd))} | {pct(sum(o['success'] for o in am), len(am))} | "
              f"{pct(sum(o['success'] for o in nn), len(nn))} | {pct(sum(o.get('avoidable_refusal', False) for o in rd), len(rd))} | "
              f"{sum(o['wrong_fields'] for _, o in sc)} | {sum(o['clar'] for _, o in sc)} | {fmt_ms(lat, 'p50')} |")
    w("")
    w("### Shopping labels\n")
    w("| mode | subset | identity (name+pack), all cases | price+currency+MRP exact (readable) | full success (readable) | "
      "conflict/missing handled | unsupported prices | clarifications | median latency ms |")
    w("|---|---|---|---|---|---|---|---|---|")
    for m in MODES:
        for sname, rows in subsets(by.get((m, "products"), [])).items():
            if not rows:
                continue
            sc = [(r, score_product(r)) for r in rows]
            rd = [o for r, o in sc if r["truth"].get("expect", "read") == "read"]
            sp = [o for r, o in sc if r["truth"].get("expect", "read") != "read"]
            base_rates.setdefault(("products success", sname), {})[m] = ratio(sum(o["success"] for o in rd), len(rd))
            lat = stats([r["latency_ms"] for r, _ in sc])
            w(f"| {m} | {sname} | {pct(sum(o['identity'] for _, o in sc), len(sc))} | {pct(sum(o['price'] for o in rd), len(rd))} | "
              f"{pct(sum(o['success'] for o in rd), len(rd))} | {pct(sum(o['success'] for o in sp), len(sp))} | "
              f"{sum(o['unsupported_price'] for _, o in sc)} | {sum(o['clar'] for _, o in sc)} | {fmt_ms(lat, 'p50')} |")
    w("")
    w("### Savings arithmetic from each mode's own readings (Decimal, Python)\n")
    from b_recall.skills.product_memory import compare_prices

    pairs = [("pr01_coffee_500_499", "pr02_coffee_500_449", "50", "10.02"),
             ("pr11_sunrise_tea_180", "pr12_sunrise_tea_195", "-15", "8.33"),
             ("pr09_sample_tea_zero", "pr10_sample_tea_50", "-50", None)]
    w("| mode | previous -> current | expected saving / % | computed saving / % | correct |")
    w("|---|---|---|---|---|")
    for m in MODES:
        pm = {r["case_id"]: r for r in by.get((m, "products"), [])}
        for a, b, sv, pc in pairs:
            if a not in pm or b not in pm:
                continue
            pa, pb = pm[a]["pred"] or {}, pm[b]["pred"] or {}
            if dq(pa.get("price")) is None or dq(pb.get("price")) is None:
                w(f"| {m} | {a} -> {b} | {sv} / {pc} | no price read | no |")
                continue
            res = compare_prices(dq(pa["price"]), pa.get("currency"), dq(pb["price"]), pb.get("currency"))
            sav = dq(pa["price"]) - dq(pb["price"])
            ok = sav == Decimal(sv) and (str(res.get("percent")) == pc if pc else res.get("percent") is None)
            w(f"| {m} | {pa['price']} -> {pb['price']} | {sv} / {pc or 'n/a (zero previous)'} | {sav} / {res.get('percent')} | "
              f"{'yes' if ok else 'no'} |")
    w("")
    w("### Personal objects (anonymous-ID selection for qwen; calibrated cosine for baseline/hybrid)\n")
    w("| mode | set | subset | top-1 known | false accepts (unknown) | false rejects | wrong identity | "
      "abstentions (invalid output) | overall | median latency ms |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for m in MODES:
        rows_all = by.get((m, "objects"), [])
        for setname in ("coil_test", "real_photo", "real_aug", "all"):
            rows0 = rows_all if setname == "all" else [r for r in rows_all if r.get("set") == setname]
            for sname, rows in (("full", rows0), ("untuned", [r for r in rows0 if not r.get("tuned")])):
                if not rows:
                    continue
                sc = [score_object(r) for r in rows]
                kn = [o for o in sc if o["known"]]
                un = [o for o in sc if not o["known"]]
                if setname == "coil_test":
                    base_rates.setdefault(("objects coil overall", sname), {})[m] = ratio(sum(o["success"] for o in sc), len(sc))
                    base_rates.setdefault(("objects coil top-1 known", sname), {})[m] = ratio(sum(o["tp"] for o in kn), len(kn))
                    base_rates.setdefault(("objects coil false accept", sname), {})[m] = ratio(sum(o["fa"] for o in un), len(un))
                lat = stats([r["latency_ms"] for r in rows])
                w(f"| {m} | {setname} | {sname} | {pct(sum(o['tp'] for o in kn), len(kn))} | {pct(sum(o['fa'] for o in un), len(un))} | "
                  f"{pct(sum(o['fr'] for o in kn), len(kn))} | {sum(o['wrong'] for o in kn)} | {sum(o['abstain'] for o in sc)} | "
                  f"{pct(sum(o['success'] for o in sc), len(sc))} | {fmt_ms(lat, 'p50')} |")
    w("\n'coil_test' = COIL-100 object photographs composited on synthetic scenes (10 enrolled objects x 3 views; "
      "unknown queries include similar bottles); 'real_photo' = Wikimedia photographs (1 reference view, held-out "
      "objects as unknowns); 'real_aug' = synthetic augmentations of those photos. Baseline/hybrid latency here "
      "is per query with cached gallery vectors.\n")
    w("### Accuracy difference vs baseline (percentage points)\n")
    w("| metric | subset | baseline | hybrid | qwen |")
    w("|---|---|---|---|---|")
    for (metric, sname), d in sorted(base_rates.items()):
        if "baseline" in d and d["baseline"] is not None:
            w(f"| {metric} | {sname} | {d['baseline']:.1f}% | {pp(d.get('hybrid'), d['baseline'])} | {pp(d.get('qwen'), d['baseline'])} |")
    w("")
    w("### Models that actually ran (routing)\n")
    w("| mode | story | models invoked (union over cases) | forbidden-model attempts |")
    w("|---|---|---|---|")
    for (m, st), rows in sorted(by.items()):
        inv = sorted({x for r in rows for x in r.get("models_invoked", [])})
        blk = sorted({x for r in rows for x in r.get("blocked_models", [])})
        w(f"| {m} | {st} | {', '.join(inv)} | {', '.join(blk) or 'none'} |")
    w("")

    tr = [r for r in preds if r.get("phase") == "transition"]
    if tr:
        w("## State transitions and database effects (yes / no / cancel / new command / 10 s expiry / restart / stale photo)\n")
        w("Fixed text commands through the full agent (intent -> perception -> confirmation -> SQLite); memory state "
          "(active parking, objects + confirmed locations, products + latest price) is compared before/after every step.\n")
        w("| mode | script | steps passed | unintended writes | missing writes |")
        w("|---|---|---|---|---|")
        bys = defaultdict(list)
        for r in tr:
            bys[(r["backend"], r["script"])].append(r)
        for (m, sname), rows in sorted(bys.items()):
            w(f"| {m} | {sname} | {pct(sum(r['passed'] for r in rows), len(rows))} | "
              f"{sum(r['unintended_write'] for r in rows)} | {sum(r['missing_write'] for r in rows)} |")
        w("\nFailed steps:\n")
        for r in tr:
            if not r["passed"]:
                w(f"- {r['backend']} / {r['script']} #{r['step']} '{r['command']}' -> \"{r['response'][:160]}\" "
                  f"(expected one of {r['expect_any']}; db_ok={r['db_ok']}, unintended_write={r['unintended_write']})")
        w("")

    wf = [r for r in trials if r.get("phase") == "workflow"]
    wfd = [r for r in trials if r.get("phase") == "workflow_done"]
    if wf:
        w("## Full WAV -> spoken reply replays (Vosk -> intent -> perception -> SQLite -> Piper)\n")
        w("Latency = end of spoken command to first playable reply audio (ms). 'confirmation' = yes/no round trip "
          "(no human delay); 'recall' = memory-only turns (camera off, no vision model).\n")
        w("| mode | threads | story | replays | turns passed | vision p50 / p95 | confirmation p50 | recall p50 | "
          "peak RSS python / qwen server MB |")
        w("|---|---|---|---|---|---|---|---|---|")
        g = defaultdict(list)
        for r in wf:
            g[(r["backend"], r["threads"], r["story"])].append(r)
        for (m, t, st), rows in sorted(g.items()):
            reps = {r["rep"] for r in rows}
            v = stats([r["e2e_first_audio_ms"] for r in rows if r["kind"] == "vision"])
            c = stats([r["e2e_first_audio_ms"] for r in rows if r["kind"] == "confirmation"])
            rc = stats([r["e2e_first_audio_ms"] for r in rows if r["kind"] == "recall"])
            dd = [d for d in wfd if d["backend"] == m and d["threads"] == t and d["story"] == st]
            pk = max((d.get("peak_rss_mb_python") or 0) for d in dd) if dd else None
            pq = max((d.get("peak_rss_mb_qwen_server") or 0) for d in dd) if dd else None
            w(f"| {m} | {t} | {st} | {len(reps)} | {pct(sum(r['passed'] for r in rows), len(rows))} | "
              f"{fmt_ms(v, 'p50')} / {fmt_ms(v, 'p95')} | {fmt_ms(c, 'p50')} | {fmt_ms(rc, 'p50')} | {pk} / {pq or '-'} |")
        w("")

    mc = [r for r in trials if r.get("phase") == "model_call"]
    if mc:
        w("## Per-model timing (standalone, fresh process per configuration)\n")
        w("| model | threads | load ms | first inference ms | warm n | mean | p50 | p95 | throughput /s | peak RSS MB |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        g = defaultdict(list)
        for r in mc:
            g[(r["model"], r["threads"])].append(r)
        mem = {(r["model"], r["threads"]): r for r in trials if r.get("phase") == "model_done"}
        qmem = {r["threads"]: r for r in trials if r.get("phase") == "model_mem"}
        for (m, t), rows in sorted(g.items()):
            if not any(r["kind"] == "warm" for r in rows):
                continue
            load = next((r["ms"] for r in rows if r["kind"] == "load"), None)
            if m.startswith("qwen3vl:"):
                load = next((r["ms"] for r in mc if r["model"] == "qwen3vl" and r["threads"] == t and r["kind"] == "load"), None)
            first = next((r["ms"] for r in rows if r["kind"] == "first"), None)
            st = stats([r["ms"] for r in rows if r["kind"] == "warm"])
            if m.startswith("qwen3vl"):
                qq = qmem.get(t, {})
                pk = f"server {qq['peak_rss_mb_server']:.0f} + python {qq.get('peak_rss_mb_python') or 0:.0f}" \
                    if qq.get("peak_rss_mb_server") else "-"
            else:
                v = mem.get((m, t), {}).get("peak_rss_mb_python")
                pk = f"{v:.0f} (whole process)" if v else "-"
            w(f"| {m} | {t} | {'-' if load is None else f'{load:.0f}'} | {'-' if first is None else f'{first:.0f}'} | "
              f"{st['n'] if st else 0} | {fmt_ms(st)} | {fmt_ms(st, 'p50')} | {fmt_ms(st, 'p95')} | "
              f"{(1000 / st['mean']) if st else 0:.2f} | {pk} |")
        w("\nQwen load = llama-server spawn to /health OK (weights mmapped; the OS page cache can already hold them). "
          "Qwen throughput is requests/s for the whole prompt (one image, batch 1).\n")
        oc = [r for r in mc if r["model"] == "ppocrv5_det+rec" and r["kind"] == "warm" and r.get("stages_ms")]
        if oc:
            w("OCR stage breakdown (mean ms per 1280x720 parking frame):\n")
            w("| threads | text detection (DB net) | detection post-processing | text recognition (all lines) |")
            w("|---|---|---|---|")
            for t in sorted({r["threads"] for r in oc}):
                rr = [r["stages_ms"] for r in oc if r["threads"] == t]
                f = lambda k: stt.fmean(x.get(k, 0) for x in rr)
                w(f"| {t} | {f('ocr_text_detection'):.1f} | {f('ocr_postprocessing'):.1f} | {f('ocr_text_recognition'):.1f} |")
            w("")
        w(_params_table())

    qc = [r for r in trials if r.get("phase") == "qwen_call"]
    qm = [dict(r["qwen"], threads=r["threads"]) for r in mc if r.get("qwen")]
    allq = qc + qm
    if allq:
        w("## Qwen internals (every Qwen request in this run)\n")
        w("Vision encode = mtmd vision-encoder forward pass (llama.cpp debug-log timestamps); image-token decode = LLM "
          "pass over the image tokens; prompt ms = llama.cpp prompt processing (includes both); TTFT measured "
          "client-side on the streamed response. Means over requests.\n")
        w("| task | threads | requests | preprocess | vision encode | image-token decode | prompt tokens | prompt ms | "
          "TTFT | output tokens | decode tok/s | time to validated JSON | total p50 / p95 | invalid | timeouts |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        g = defaultdict(list)
        for r in allq:
            g[(str(r.get("task")), r.get("threads") or 0)].append(r)
        for (task, t), rows in sorted(g.items()):
            mean = lambda k: stt.fmean([r[k] for r in rows if isinstance(r.get(k), (int, float))] or [0])
            enc = stt.fmean([sum(r["image_encode_ms"]) for r in rows if r.get("image_encode_ms")] or [0])
            dec = stt.fmean([sum(r["image_decode_ms"]) for r in rows if r.get("image_decode_ms")] or [0])
            tot = stats([r.get("total_ms") for r in rows])
            inv = sum(1 for r in rows if r.get("error") and r["error"] != "timeout")
            to = sum(1 for r in rows if r.get("error") == "timeout")
            w(f"| {task} | {t} | {len(rows)} | {mean('preprocess_ms'):.0f} | {enc:.0f} | {dec:.0f} | {mean('prompt_tokens'):.0f} | "
              f"{mean('prompt_ms'):.0f} | {mean('ttft_ms'):.0f} | {mean('output_tokens'):.0f} | {mean('decode_tps'):.2f} | "
              f"{mean('time_to_validated_ms'):.0f} | {fmt_ms(tot, 'p50')} / {fmt_ms(tot, 'p95')} | {inv} | {to} |")
        errs = defaultdict(int)
        for r in allq:
            if r.get("error"):
                errs[str(r["error"])[:90]] += 1
        if errs:
            w("\nInvalid / failed responses by reason: " + "; ".join(f"{k}: {v}" for k, v in sorted(errs.items())))
        w("\nNot separately measurable with llama-server: vision-transformer vs projector split (reported together as "
          "vision encode).\n")

    w("## Paired comparison on identical cases\n")
    idx = defaultdict(dict)
    for r in acc:
        idx[(r["story"], r["case_id"])][r["backend"]] = r
    for story in ("parking", "products", "objects"):
        lat_ratio, dis = [], []
        for (st, cid), d in sorted(idx.items()):
            if st != story or "baseline" not in d:
                continue
            for m in ("qwen", "hybrid"):
                if m in d and d["baseline"]["latency_ms"] > 0:
                    lat_ratio.append((m, d[m]["latency_ms"] / d["baseline"]["latency_ms"]))
            if "qwen" in d:
                a, b = SCORERS[story](d["baseline"])["success"], SCORERS[story](d["qwen"])["success"]
                if a != b:
                    dis.append((cid, d["baseline"], d["qwen"], a, b))
        for m in ("hybrid", "qwen"):
            rs = [x for mm, x in lat_ratio if mm == m]
            if rs:
                w(f"- {story}: {m}/baseline per-case latency ratio, median {stt.median(rs):.0f}x (n={len(rs)})")
        if dis:
            nb = sum(1 for x in dis if x[3]); nq = sum(1 for x in dis if x[4])
            w(f"- {story}: {len(dis)} disagreements (baseline right / qwen wrong: {nb}; qwen right / baseline wrong: {nq})")
            for cid, rb, rq, a, b in dis[:10]:
                w(f"  - '{cid}' truth={json.dumps(rb['truth'])[:110]} | baseline {'OK' if a else 'FAIL'}: "
                  f"{_short(rb)} | qwen {'OK' if b else 'FAIL'}: {_short(rq)}")
    w("")

    w("## Trial counts vs specification\n")
    w("| item | specified | actual |")
    w("|---|---|---|")
    g = defaultdict(int)
    for r in mc:
        if r["kind"] == "warm":
            g[(r["model"], r["threads"])] += 1
    for (m, t), n in sorted(g.items()):
        w(f"| timed calls {m} @ {t} thr | {SPEC['model_runs']} | {n} |")
    g2 = defaultdict(set)
    for r in wfd:
        g2[(r["backend"], r["threads"], r["story"])].add(r["rep"])
    for (m, t, st), reps in sorted(g2.items()):
        w(f"| replays {m} {st} @ {t} thr | {SPEC['workflow_runs']} | {len(reps)} |")
    for m in MODES:
        for st in ("parking", "products", "objects"):
            n = len(by.get((m, st), []))
            if n:
                w(f"| unique cases {m} {st} | all | {n} |")
    w("")
    if (out / "final_partial.md").exists():
        w("FINAL-PARTIAL: phases absent from this table were **not measured** (standalone timing at 4 and 1 threads, "
          "baseline workflow at 1 thread); hybrid workflow rows are **partial** (interrupted). See the banner at the top.\n")
    w("Resume command (completes the specification counts in the same run directory; finished trials are skipped):\n")
    w(f"    python -m b_recall compare --backends baseline,qwen,hybrid --device cpu --threads 1,4 --warmup 10 --runs 100 "
      f"--workflow-runs 30 --seed 42 --offline --run-id {out.name}\n")
    concl = out / "conclusions.md"
    if concl.exists():
        w(concl.read_text())
    (out / "report.md").write_text("\n".join(L) + "\n")
    _write_csv(out, trials, preds)
    _write_examples(out, idx)
    print(f"wrote {out / 'report.md'}")


def _short(r):
    if r["story"] == "objects":
        return f"pred={r['pred']}" + (" (invalid output -> clarify)" if r["clarification"] else "")
    if r["clarification"]:
        return f"clarification ({str(r.get('clarification_reason'))[:70]})"
    p = r["pred"] or {}
    keys = ("floor", "zone", "bay_raw", "landmark", "ambiguous") if r["story"] == "parking" else \
        ("name", "quantity_value", "quantity_unit", "price", "currency", "mrp", "ambiguous")
    return json.dumps({k: p.get(k) for k in keys})


def _params_table() -> str:
    s = load_settings()
    md = s.models_dir
    rows = []
    try:
        import numpy as np
        import onnx

        from b_recall.vision.detector import DETECTORS

        detector = s.get("detector.type")
        for name, f in ((detector, DETECTORS[detector][0]), ("PP-OCRv5 mobile det", s.get("ocr.det_model")),
                        ("PP-OCRv5 mobile rec (en)", s.get("ocr.rec_model"))):
            m = onnx.load(str(md / f))
            n = sum(int(np.prod(t.dims)) for t in m.graph.initializer)
            rows.append((name, f"{n / 1e6:.2f} M", "sum of ONNX initializer elements", (md / f).stat().st_size))
    except Exception as e:
        rows.append(("ONNX models", f"unavailable ({e})", "", None))
    f = md / s.get("embedder.model")
    rows.append(("MobileNetV3-Small embedder", "see docs/Model_Analysis.md", "TFLite flatbuffer (existing analysis)",
                 f.stat().st_size if f.exists() else None))
    try:
        import sys

        sys.path.insert(0, "/workspace/llama.cpp-qwen/gguf-py")
        from gguf import GGUFReader

        for name, k in (("Qwen3-VL-4B LLM (Q4_K_M)", "qwen.model"),
                        ("Qwen3-VL vision encoder + projector (F16)", "qwen.mmproj")):
            p = md / s.get(k)
            n = sum(int(t.n_elements) for t in GGUFReader(str(p)).tensors)
            rows.append((name, f"{n / 1e9:.3f} B", "sum of GGUF tensor elements (separate files, no shared weights)",
                         p.stat().st_size))
    except Exception as e:
        rows.append(("Qwen GGUF", f"unavailable ({e})", "", None))
    out = ["Parameters and weight sizes:\n", "| model | parameters | counting method | weight file MB |",
           "|---|---|---|---|"]
    for n, p, how, sz in rows:
        out.append(f"| {n} | {p} | {how} | {'-' if sz is None else f'{sz / 2**20:.1f}'} |")
    return "\n".join(out) + "\n"


def _write_csv(out: Path, trials, preds):
    rows = []
    for r in trials + preds:
        rows.append({k: (json.dumps(v, default=str)[:2000] if isinstance(v, (dict, list)) else v) for k, v in r.items()})
    cols = sorted({k for r in rows for k in r})
    lead = [c for c in ("key", "phase", "backend", "threads", "story", "model", "kind", "case_id", "ms",
                        "latency_ms", "e2e_first_audio_ms") if c in cols]
    cols = lead + [c for c in cols if c not in lead]
    with (out / "trials.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)


def _write_examples(out: Path, idx):
    ex = []
    for (story, cid), d in sorted(idx.items()):
        if len(d) < 2:
            continue
        ex.append({"case": anon(cid), "story": story, "outputs": {m: _short(r) for m, r in d.items()},
                   "qwen_raw": ((d.get("qwen") or {}).get("qwen_calls") or [{}])[0].get("raw")})
    sel = [e for e in ex if len(set(e["outputs"].values())) > 1][:12] + ex[:6]
    lines = ["# Anonymised examples (case ids hashed; no file paths, no images, no personal data)\n"]
    for e in sel:
        lines.append(f"## {e['case']} ({e['story']})\n")
        for m, o in e["outputs"].items():
            lines.append(f"- {m}: {o}")
        if e["qwen_raw"]:
            lines.append("- qwen raw JSON: " + (e["qwen_raw"] or "").replace(chr(10), " ")[:400])
        lines.append("")
    (out / "examples.md").write_text("\n".join(lines))
