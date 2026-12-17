"""Accuracy evaluation + ablations (real model inference on the generated samples).
Ground truth is only used here, to SCORE predictions after they are made."""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from decimal import Decimal

import numpy as np

from b_recall.benchmarks.calibrate import build, sweep
from b_recall.benchmarks.common import RAW, REPO_ROOT, S, ObjectModels, gt, img, owner_scores, save
from b_recall.skills.object_memory import decide


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
            prev, d[j] = d[j], cur
    return d[len(b)]


def wer(ref, hyp):
    r = ref.split()
    return edit_distance(r, hyp.split()), len(r)


def cer(ref, hyp):
    return edit_distance(list(ref), list(hyp)), max(1, len(ref))


# ------------------------------------------------------------------ speech + intents
def eval_speech():
    from b_recall.agent.intent_parser import grammar_phrases, parse
    from b_recall.audio.audio_capture import load_wav
    from b_recall.audio.speech_recognition import VoskASR

    g = gt()
    asr = VoskASR(S.models_dir / S.get("asr.model"), "restricted", grammar_phrases())
    rows = []
    for e in g["audio"]:
        a, sr = load_wav(REPO_ROOT / e["path"])
        rec = {"path": e["path"], "split": e["split"], "intent": e["intent"], "snr_db": e["snr_db"], "voice": e["voice"]}
        for mode in ("restricted", "unrestricted"):
            r = asr.transcribe(a, sr, mode)
            ed, n = wer(e["transcript"], r.text)
            it = parse(r.text)
            ent_ok = None
            if e["entities"]:
                ent_ok = all(it.entities.get(k) == v for k, v in e["entities"].items())
            rec[mode] = {"hyp": r.text, "errors": ed, "words": n, "rtf": r.rtf, "ms": r.processing_ms,
                         "intent_ok": it.name == e["intent"], "entities_ok": ent_ok}
        ref_it = parse(e["text"])
        rec["text_intent_ok"] = ref_it.name == e["intent"]
        rec["text_entities_ok"] = (all(ref_it.entities.get(k) == v for k, v in e["entities"].items())
                                   if e["entities"] else None)
        rows.append(rec)

    def summ(sel, mode):
        if not sel:
            return {}
        err = sum(r[mode]["errors"] for r in sel); words = sum(r[mode]["words"] for r in sel)
        ents = [r[mode]["entities_ok"] for r in sel if r[mode]["entities_ok"] is not None]
        return {"n_utterances": len(sel), "n_words": words, "WER": err / words,
                "intent_accuracy": float(np.mean([r[mode]["intent_ok"] for r in sel])),
                "entity_accuracy": float(np.mean(ents)) if ents else None, "n_entity_utts": len(ents),
                "rtf_mean": float(np.mean([r[mode]["rtf"] for r in sel])),
                "latency_ms_mean": float(np.mean([r[mode]["ms"] for r in sel]))}

    out = {}
    for mode in ("restricted", "unrestricted"):
        out[mode] = {"all": summ(rows, mode)}
        for split in ("dev", "heldout"):
            out[mode][split] = summ([r for r in rows if r["split"] == split], mode)
        for snr in (None, 20, 10):
            out[mode][f"snr_{snr or 'clean'}"] = summ([r for r in rows if r["snr_db"] == snr], mode)
    ents = [r["text_entities_ok"] for r in rows if r["text_entities_ok"] is not None]
    out["intent_parser_on_reference_text"] = {"n": len(rows), "intent_accuracy": float(np.mean([r["text_intent_ok"] for r in rows])),
                                              "entity_accuracy": float(np.mean(ents)), "n_entity_utts": len(ents)}
    out["_note"] = "Audio is synthetic (Piper lessac voice, 3 speaking rates, optional noise at 20/10 dB SNR). WER on TTS speech is optimistic vs real users."
    save("eval_speech.json", {"summary": out, "rows": rows})
    return out


# ------------------------------------------------------------------ OCR: parking
def _ocr():
    from b_recall.vision.ocr import OcrEngine

    return OcrEngine(S.models_dir / S.get("ocr.det_model"), S.models_dir / S.get("ocr.rec_model"), threads=4,
                     min_conf=S.get("ocr.min_rec_confidence"))


def eval_parking(ocr=None):
    from b_recall.skills import parking_memory as pm
    from b_recall.skills.text_utils import group_rows
    from b_recall.vision.preprocessing import assess_quality

    ocr = ocr or _ocr()
    g = gt()
    rows = []

    def correct(rd, t):
        if t["expect"] == "none":
            return rd.bay is None and rd.zone is None and rd.landmark is None
        return (rd.floor == t["floor"] and rd.zone == t["zone"] and rd.bay == t["bay"]
                and (rd.landmark == t.get("landmark")))

    def code(f, z, b, l):
        return " ".join(x for x in [f or "", z or "", b or l or ""] if x)

    for e in g["parking"]:
        frames = [img(p) for p in e["frames"]]
        readings, quals = [], []
        for im in frames:
            readings.append(pm.extract_frame(group_rows(ocr.run(im))))
            quals.append(assess_quality(im).score)
        multi = pm.consensus(readings, quals)
        single = pm.consensus(readings[:1], quals[:1])
        t = e["truth"]
        tc = code(t["floor"], t["zone"], t["bay_raw"], t.get("landmark"))
        rec = {"id": e["id"], "condition": e["condition"], "expect": t["expect"], "truth_code": tc}
        for nm, rd in (("multi", multi), ("single", single)):
            pc = code(rd.floor, rd.zone, rd.bay_raw, rd.landmark)
            ed, n = cer(tc, pc)
            rec[nm] = {"pred": pc, "correct": correct(rd, t), "ambiguous_flag": rd.ambiguous,
                       "alternatives": rd.alternatives, "cer_err": ed, "cer_len": n}
        # per-frame single-frame accuracy (all 5 frames individually)
        rec["per_frame_correct"] = [correct(pm.consensus([r], [q]), t) for r, q in zip(readings, quals)]
        rows.append(rec)

    def summ(sel, nm):
        return {"n_cases": len(sel), "exact_accuracy": float(np.mean([r[nm]["correct"] for r in sel])) if sel else None,
                "field_CER": (sum(r[nm]["cer_err"] for r in sel) / sum(r[nm]["cer_len"] for r in sel)) if sel else None}

    out = {"multi_frame": summ(rows, "multi"), "single_frame_first": summ(rows, "single")}
    pf = [c for r in rows for c in r["per_frame_correct"]]
    out["single_frame_all_frames"] = {"n_frames": len(pf), "exact_accuracy": float(np.mean(pf))}
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    out["by_condition"] = {c: {"multi": summ(v, "multi"), "single_first": summ(v, "single")} for c, v in by.items()}
    amb = [r for r in rows if r["expect"].startswith("ambiguous")]
    out["multiple_numbers_flagged"] = {"n": len(amb), "flagged": sum(bool(r["multi"]["alternatives"]) for r in amb)}
    out["_note"] = "Synthetic signs. field_CER = character error rate of the extracted 'FLOOR ZONE BAY' string vs truth."
    save("eval_parking.json", {"summary": out, "rows": rows})
    return out


# ------------------------------------------------------------------ OCR: products
def eval_products(ocr=None):
    from b_recall.skills import product_memory as prm
    from b_recall.skills.text_utils import group_rows

    ocr = ocr or _ocr()
    g = gt()
    rows = []
    for e in g["products"]:
        rd = prm.extract_product(group_rows(ocr.run(img(e["frames"][0]))))
        t = e["truth"]
        exp = t.get("expect", "read")
        if exp == "ambiguous":
            price_ok = rd.ambiguous or rd.price is None
        elif exp == "missing_price":
            price_ok = rd.price is None
        else:
            price_ok = rd.price is not None and rd.price == Decimal(t["price"])
        rows.append({"id": e["id"], "hard": e.get("condition") == "hard_blur_dark", "expect": exp,
                     "pred": rd.to_dict(), "price_ok": price_ok,
                     "name_ok": (rd.name or "").lower() == t["name"].lower(),
                     "qty_ok": rd.quantity_value is not None and str(rd.quantity_value) == str(Decimal(t["qty"]).normalize())
                     and rd.quantity_unit == t["unit"],
                     "currency_ok": (rd.currency == t["currency"]) if exp == "read" else None,
                     "mrp_ok": (str(rd.mrp) if rd.mrp is not None else None) == t["mrp"]})

    def summ(sel):
        cur = [r["currency_ok"] for r in sel if r["currency_ok"] is not None]
        return {"n_labels": len(sel), "price_accuracy": float(np.mean([r["price_ok"] for r in sel])),
                "name_accuracy": float(np.mean([r["name_ok"] for r in sel])),
                "quantity_accuracy": float(np.mean([r["qty_ok"] for r in sel])),
                "currency_accuracy": float(np.mean(cur)) if cur else None,
                "mrp_accuracy": float(np.mean([r["mrp_ok"] for r in sel]))}

    out = {"all": summ(rows), "normal": summ([r for r in rows if not r["hard"]]),
           "hard_blur_dark": summ([r for r in rows if r["hard"]]),
           "_note": "Synthetic labels. price_ok for 'multiple prices' requires the ambiguity flag; for 'missing price' requires no price."}
    save("eval_products.json", {"summary": out, "rows": rows})
    return out


# ------------------------------------------------------------------ objects
def _metrics(gallery, qs, thr, margin, n_refs=3):
    tp = fa = fr = wrong = 0
    nk = sum(q["truth"] is not None for q in qs)
    nu = len(qs) - nk
    for q in qs:
        d = decide(owner_scores(gallery, q["vec"], n_refs), thr, margin)
        if q["truth"] is None:
            fa += d.status == "match"
        elif d.status == "match" and d.object_id == q["truth"]:
            tp += 1
        else:
            fr += 1
            wrong += d.status == "match"
    return {"n_queries": len(qs), "known": nk, "unknown": nu, "recognition_accuracy_known": tp / max(nk, 1),
            "FAR": fa / max(nu, 1), "FRR": fr / max(nk, 1), "wrong_identity": wrong,
            "overall_accuracy": (tp + nu - fa) / max(len(qs), 1)}


def eval_objects(threads=4, encoder="mobilenet_v3_small"):
    from b_recall.benchmarks.common import cal_key, suffix

    cal = S.calibration().get(cal_key(encoder), {})
    if not cal:
        raise SystemExit(f"no calibration for encoder {encoder}: run 'python -m b_recall calibrate --encoder {encoder}' first")
    thr, margin = cal["min_similarity"], cal["margin"]
    g = gt()["objects"]
    models = ObjectModels(threads, encoder)
    out = {"encoder": models.emb.encoder_id,
           "thresholds": {"min_similarity": thr, "margin": margin, "source": "calibration.json (calibration split)"}}
    t0 = time.perf_counter()
    gy, qy = build(models, g["test_gallery"], g["test_queries"], "yolo")
    gc, qc = build(models, g["test_gallery"], g["test_queries"], "center")
    out["test_yolo_3refs"] = _metrics(gy, qy, thr, margin, 3)
    out["exp2_center_crop_3refs"] = _metrics(gc, qc, thr, margin, 3)
    out["exp3_yolo_1ref"] = _metrics(gy, qy, thr, margin, 1)
    out["exp3_center_1ref"] = _metrics(gc, qc, thr, margin, 1)
    out["by_condition_yolo_3refs"] = {c: _metrics(gy, [q for q in qy if q["condition"] == c], thr, margin)
                                      for c in sorted({q["condition"] for q in qy})}
    bottles = [q for q in qy if q["truth"] is None and q["category"] == "bottle"]
    out["similar_bottle_distractors"] = _metrics(gy, bottles, thr, margin)
    out["crop_methods_used"] = dict(__import__("collections").Counter(q["how"].split("(")[0] for q in qy))
    out["exp6_threshold_sweep_test"] = sweep(gy, qy, np.round(np.arange(0.40, 0.91, 0.05), 2), [0.0, 0.04, 0.08])
    out["exp6_threshold_sweep_test_1ref"] = sweep(gy, qy, np.round(np.arange(0.40, 0.91, 0.05), 2), [0.0], n_refs=1)
    # real photographs (Wikimedia Commons)
    real = g["real"]
    held_out = {"backpack_C", "handbag_B", "phone_C", "bottle_C", "mug_D"}
    rg = {}
    for it in real:
        if it["kind"] == "real_photo" and it["view"] == "view1" and it["object"] not in held_out:
            rg[it["object"]] = [models.vector(it["path"], "yolo", it["category"])[0]]
    ids = {k: i for i, k in enumerate(sorted(rg))}
    rgi = {ids[k]: v for k, v in rg.items()}
    rq_view = []
    rq_aug = []
    for it in real:
        known = it["object"] not in held_out
        if it["view"] == "view1" and known:
            continue
        v, how = models.vector(it["path"], "yolo", it["category"])
        q = {"vec": v, "truth": ids[it["object"]] if known else None, "how": how}
        (rq_aug if it["kind"].startswith("synthetic") else rq_view).append(q)
    out["real_photos_other_view_or_unknown"] = _metrics(rgi, rq_view, thr, margin, 1)
    out["real_photos_augmented_queries"] = _metrics(rgi, rq_aug, thr, margin, 1)
    out["real_photos_note"] = ("Gallery: 1 reference (view1) per real object; 'other view' = a second real photo of the same "
                               "object (3 objects) plus real photos of 5 held-out objects as unknowns; 'augmented' = synthetic "
                               "crop/lighting/perspective of real photos.")
    # per-query outcomes (used by the visual evaluation)
    out["per_query_yolo_3refs"] = []
    for q in qy:
        sc = owner_scores(gy, q["vec"], 3)
        d = decide(sc, thr, margin)
        ok = (d.status != "match") if q["truth"] is None else (d.status == "match" and d.object_id == q["truth"])
        out["per_query_yolo_3refs"].append({"path": q["path"], "truth": q["truth"], "condition": q["condition"],
                                            "decision": d.status, "matched": d.object_id, "best": round(d.best, 4),
                                            "second": round(d.second, 4), "how": q["how"], "ok": bool(ok)})
    if encoder == "tinyclip":
        out["zero_shot"] = _zero_shot(models, g, gy)
    out["eval_seconds"] = time.perf_counter() - t0
    save(f"eval_objects{suffix(encoder)}.json", out)
    return out


def _zero_shot(models, g, gallery):
    """TinyCLIP text tower: (a) category classification of test query crops, (b) text -> instance retrieval
    over the 10 test gallery objects using their descriptive names, (c) category classification of real photos."""
    from b_recall.vision.embedder import TinyClipTextEncoder

    te = TinyClipTextEncoder(S.models_dir / S.get("tinyclip.text_model"), S.models_dir / S.get("tinyclip.tokenizer"))
    cats = sorted(set(g["category"].values()))
    cv = np.stack([te.embed(f"a photo of a {c}") for c in cats])
    qs = [q for q in g["test_queries"]]
    ok = 0
    for q in qs:
        v, _ = models.vector(q["path"], "yolo")
        ok += cats[int(np.argmax(cv @ v))] == q["category"]
    ids = sorted(gallery)
    ret_ok, rows = 0, []
    for oid in ids:
        name = g["names"][str(oid)]
        t = te.embed(f"my {name}")
        scores = {o: float(np.mean([t @ r for r in gallery[o]])) for o in ids}
        top = max(scores, key=scores.get)
        ret_ok += top == oid
        rows.append({"query": f"my {name}", "truth": oid, "top1": top, "top1_name": g["names"][str(top)], "ok": top == oid})
    rcats = sorted({it["category"] for it in g["real"]})
    rv = np.stack([te.embed(f"a photo of a {c}") for c in rcats])
    rok = 0
    for it in g["real"]:
        v, _ = models.vector(it["path"], "yolo", it["category"])
        rok += rcats[int(np.argmax(rv @ v))] == it["category"]
    return {"category_classification_test_queries": {"n": len(qs), "classes": cats, "accuracy": ok / len(qs)},
            "text_to_instance_retrieval_test_gallery": {"n": len(ids), "chance": 1 / len(ids), "top1_accuracy": ret_ok / len(ids),
                                                        "rows": rows},
            "category_classification_real_photos": {"n": len(g["real"]), "classes": rcats, "accuracy": rok / len(g["real"])},
            "_note": "Prompts: 'a photo of a {category}' and 'my {descriptive name}'. Names are the generator's descriptions."}


def eval_demos():
    res = []
    for p in sorted((REPO_ROOT / "outputs" / "demo").glob("*/result.json")):
        r = json.loads(p.read_text())
        turns = [t for t in r["turns"] if "wav" in t]
        res.append({"scenario": r["scenario"], "turns": len(turns), "passed": sum(t["passed"] for t in turns),
                    "db_checks": sum(t["db_ok"] is not None for t in turns),
                    "incorrect_memory_updates": sum(t["db_ok"] is False for t in turns)})
    out = {"scenarios": res, "task_success_rate": sum(r["passed"] for r in res) / max(1, sum(r["turns"] for r in res)),
           "n_turns": sum(r["turns"] for r in res)}
    save("eval_demos.json", out)
    return out


def _norm_ent(ent: dict) -> dict:
    """Loose entity form: object noun and location noun without preposition / owner words."""
    out = {}
    for k, v in ent.items():
        if k not in ("object", "location") or not v:
            continue
        v = re.sub(r"^(?:on|in|at|near|under|inside|beside|by|behind)\s+", "", v.lower())
        v = re.sub(r"^(?:my|your|the|a|this|that)\s+", "", v)
        out[k] = v.strip()
    return out


def eval_intents(threads=4):
    """Rule-based parser vs FunctionGemma-270M vs hybrid on the same command texts:
    reference phrasings (ground truth text; dev + held-out), restricted-ASR and unrestricted-ASR transcripts."""
    from b_recall.agent.intent_parser import parse as rule_parse
    from b_recall.agent.llm_parser import FunctionGemmaParser, HybridParser

    path = S.models_dir / S.get("agent.functiongemma_model")
    if not path.exists():
        raise SystemExit(f"FunctionGemma weights missing: {path} (python -m b_recall setup --optional)")
    rows = json.loads((RAW / "eval_speech.json").read_text())["rows"]
    gta = {e["path"]: e for e in gt()["audio"]}
    fg = FunctionGemmaParser(path, threads=threads)
    hy = HybridParser(fg)
    cache: dict = {}

    def run(text):
        if text in cache:
            return cache[text]
        r = rule_parse(text)
        f = fg.parse(text); finfo = dict(fg.last)
        calls0 = hy.llm_calls
        h = r if r.name != "unknown" else f
        res = {"rules": (r.name, r.entities), "functiongemma": (f.name, f.entities), "hybrid": (h.name, h.entities),
               "llm_info": finfo, "hybrid_used_llm": r.name == "unknown"}
        cache[text] = res
        return res

    items = []
    for row in rows:
        e = gta[row["path"]]
        for src, text in (("reference_text", e["text"]), ("asr_restricted", row["restricted"]["hyp"]),
                          ("asr_unrestricted", row["unrestricted"]["hyp"])):
            res = run(text)
            it = {"source": src, "split": e["split"], "text": text, "intent": e["intent"], "entities": e["entities"],
                  "hybrid_used_llm": res["hybrid_used_llm"]}
            for k in ("rules", "functiongemma", "hybrid"):
                name, ent = res[k]
                it[k] = {"intent": name, "entities": ent, "intent_ok": name == e["intent"],
                         "entities_ok": (all(ent.get(a) == b for a, b in e["entities"].items()) if e["entities"] else None),
                         "entities_loose_ok": (all(_norm_ent(ent).get(a) == b for a, b in _norm_ent(e["entities"]).items())
                                               if e["entities"] else None)}
            items.append(it)

    def summ(sel):
        o = {"n": len(sel)}
        for k in ("rules", "functiongemma", "hybrid"):
            ents = [x[k]["entities_ok"] for x in sel if x[k]["entities_ok"] is not None]
            entl = [x[k]["entities_loose_ok"] for x in sel if x[k]["entities_loose_ok"] is not None]
            both = [x[k]["intent_ok"] and (x[k]["entities_loose_ok"] in (None, True)) for x in sel]
            o[k] = {"intent_accuracy": float(np.mean([x[k]["intent_ok"] for x in sel])),
                    "entity_accuracy_strict": float(np.mean(ents)) if ents else None,
                    "entity_accuracy_loose": float(np.mean(entl)) if entl else None, "n_entity": len(ents),
                    "intent_and_args_loose": float(np.mean(both))}
        o["hybrid_llm_call_rate"] = float(np.mean([x["hybrid_used_llm"] for x in sel]))
        return o

    out = {"summary": {}}
    for src in ("reference_text", "asr_restricted", "asr_unrestricted"):
        for split in ("all", "dev", "heldout"):
            sel = [x for x in items if x["source"] == src and (split == "all" or x["split"] == split)]
            out["summary"][f"{src}/{split}"] = summ(sel)
    infos = [v["llm_info"] for v in cache.values()]
    out["functiongemma_latency_in_eval"] = {
        "unique_texts": len(cache), "prompt_tokens_mean": float(np.mean([i["prompt_tokens"] for i in infos])),
        "total_ms_mean": float(np.mean([i["total_ms"] for i in infos])), "total_ms_median": float(np.median([i["total_ms"] for i in infos])),
        "note": "llama.cpp reuses the KV cache of the shared tool-declaration prefix between calls; see bench_alt_* for cold/warm timings"}
    out["model"] = fg.model_id
    out["confusions_functiongemma_reference"] = dict(__import__("collections").Counter(
        f"{x['intent']}->{x['functiongemma']['intent']}" for x in items
        if x["source"] == "reference_text" and not x["functiongemma"]["intent_ok"]).most_common(20))
    out["items"] = items
    save("eval_intents.json", out)
    return {k: v for k, v in out.items() if k != "items"}


def evaluate(threads=4, only=None, encoder="mobilenet_v3_small"):
    todo = only or ["speech", "parking", "products", "objects", "demos"]
    res = {}
    ocr = _ocr() if ("parking" in todo or "products" in todo) else None
    for k in todo:
        t0 = time.time()
        res[k] = {"speech": eval_speech, "parking": lambda: eval_parking(ocr), "products": lambda: eval_products(ocr),
                  "objects": lambda: eval_objects(threads, encoder), "demos": eval_demos,
                  "intents": lambda: eval_intents(threads)}[k]()
        print(f"== {k} ({time.time() - t0:.0f}s)")
        print(json.dumps({kk: vv for kk, vv in res[k].items() if not kk.startswith("exp6")}, indent=1, default=str)[:3000])
    return 0
