"""Render reports/tables.md (Tables 1-6 data) directly from reports/raw/*.json so docs never contain hand-typed numbers."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "reports" / "raw"


def load(n):
    return json.loads((RAW / n).read_text())


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def num(x, d=2):
    return "not measurable" if x is None else f"{x:,.{d}f}"


out = []
c = load("complexity.json")
out.append("### Table 1 data — parameters and complexity\n")
out.append("| Model | Architecture | Parameters | MACs per inference | File size (MB) |\n|---|---|---|---|---|")
for n, v in c.items():
    macs = "not measurable" if v.get("macs") is None else f"{v['macs'] / 1e6:,.1f} M ({v['mac_method'].split(' at ')[-1]})"
    if n == "ppocrv5_rec" and v.get("macs"):
        macs += f"; {v['unresolved_nodes']} nodes unresolved"
    params = "not measurable" if v.get("parameters") is None else f"{v['parameters']:,}"
    out.append(f"| {n} | {v['architecture']} | {params} | {macs} | {v['file_mb']} |")

t1 = {m["model"]: m for m in load("bench_models_t1.json")}
t4 = {m["model"]: m for m in load("bench_models_t4.json")}
out.append("\n### Table 2 data — individual model runtime and memory\n")
out.append("| Model | Backend | Precision | Input | Init ms (1t) | 1t mean | 1t median | 1t p95 | 4t mean | 4t median | 4t p95 | RSS +load MB (4t) |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for n in t1:
    a, b = t1[n], t4[n]
    out.append(f"| {n} | {a['backend']} | {a['precision']} | {a['input_shape']} | {a['init_ms']:.0f} | "
               f"{a['mean_ms']:.2f} | {a['median_ms']:.2f} | {a['p95_ms']:.2f} | {b['mean_ms']:.2f} | {b['median_ms']:.2f} | "
               f"{b['p95_ms']:.2f} | {b['incremental_mb']:.1f} |")
for t, src in ((1, "environment_t1.json"), (4, "environment_t4.json")):
    e = load(src)
    out.append(f"\nThreads {t}: load average at start {e.get('load_average_1_5_15')}")

e1, e4 = load("bench_e2e_t1.json"), load("bench_e2e_t4.json")
out.append("\n### Table 3 data — end-to-end latency (ms, end of voice command to first playable audio)\n")
out.append(f"runs: {e1['runs']} per story; measurement: {e1['measurement']}\n")
out.append("| Story | Models invoked | 1t median | 1t mean | 1t p95 | 1t full TTS median | 4t median | 4t mean | 4t p95 | 4t full TTS median |")
out.append("|---|---|---|---|---|---|---|---|---|---|")
for s in e1["stories"]:
    a, b = e1["stories"][s], e4["stories"][s]
    A, B = a["to_first_audio"], b["to_first_audio"]
    out.append(f"| {s} | {', '.join(a['models_invoked']) or 'none (DB only)'} | {A['median_ms']:.0f} | {A['mean_ms']:.0f} | "
               f"{A['p95_ms']:.0f} | {a['incl_full_tts']['median_ms']:.0f} | {B['median_ms']:.0f} | {B['mean_ms']:.0f} | "
               f"{B['p95_ms']:.0f} | {b['incl_full_tts']['median_ms']:.0f} |")
out.append(f"\nPeak RSS of benchmark process: 1 thread {e1['peak_rss_mb_process']:.0f} MB, 4 threads {e4['peak_rss_mb_process']:.0f} MB")
out.append("\n4-thread stage means (ms):\n")
for s, v in e4["stories"].items():
    out.append(f"- {s}: " + ", ".join(f"{k} {x:.0f}" for k, x in list(v["stages_mean_ms"].items())[:6]))

sp = load("eval_speech.json")["summary"]
pk = load("eval_parking.json")["summary"]
pr = load("eval_products.json")["summary"]
ob = load("eval_objects.json")
dm = load("eval_demos.json")
out.append("\n### Table 4 data — accuracy\n")
out.append("| Metric | Mode / split | n | Value |\n|---|---|---|---|")
for mode in ("restricted", "unrestricted"):
    for k in ("all", "dev", "heldout", "snr_clean", "snr_20", "snr_10"):
        v = sp[mode][k]
        out.append(f"| Speech WER / intent acc / entity acc | {mode}, {k} | {v['n_utterances']} utt | "
                   f"{pct(v['WER'])} / {pct(v['intent_accuracy'])} / {pct(v['entity_accuracy'])} (entities n={v['n_entity_utts']}); "
                   f"latency {v['latency_ms_mean']:.0f} ms, RTF {v['rtf_mean']:.3f} |")
for k in ("multi_frame", "single_frame_first"):
    out.append(f"| Parking exact accuracy / field CER | {k} | {pk[k]['n_cases']} cases | {pct(pk[k]['exact_accuracy'])} / {pct(pk[k]['field_CER'])} |")
out.append(f"| Parking exact accuracy | single_frame_all_frames | {pk['single_frame_all_frames']['n_frames']} frames | {pct(pk['single_frame_all_frames']['exact_accuracy'])} |")
out.append(f"| Parking multiple numbers flagged | - | {pk['multiple_numbers_flagged']['n']} | {pk['multiple_numbers_flagged']['flagged']} flagged |")
for cond, v in pk["by_condition"].items():
    out.append(f"| Parking exact accuracy | {cond}: multi / single-first | {v['multi']['n_cases']} | {pct(v['multi']['exact_accuracy'])} / {pct(v['single_first']['exact_accuracy'])} |")
for k, v in pr.items():
    if not isinstance(v, dict): continue
    out.append(f"| Product price / currency / name / quantity / MRP accuracy | {k} | {v['n_labels']} labels | "
               f"{pct(v['price_accuracy'])} / {pct(v['currency_accuracy'])} / {pct(v['name_accuracy'])} / {pct(v['quantity_accuracy'])} / {pct(v['mrp_accuracy'])} |")
for k in ("test_yolo_3refs", "similar_bottle_distractors", "real_photos_other_view_or_unknown", "real_photos_augmented_queries"):
    v = ob[k]
    out.append(f"| Object recognition known / FAR / FRR / overall | {k} | {v['n_queries']} (known {v['known']}, unknown {v['unknown']}) | "
               f"{pct(v['recognition_accuracy_known'])} / {pct(v['FAR'])} / {pct(v['FRR'])} / {pct(v['overall_accuracy'])}; wrong identity {v['wrong_identity']} |")
for k, v in ob["by_condition_yolo_3refs"].items():
    out.append(f"| Object recognition known / FAR / FRR | {k} | {v['n_queries']} | {pct(v['recognition_accuracy_known'])} / {pct(v['FAR'])} / {pct(v['FRR'])} |")
for s in dm["scenarios"]:
    out.append(f"| Demo turns passed / incorrect memory updates | {s['scenario']} | {s['turns']} turns, {s['db_checks']} DB checks | {s['passed']}/{s['turns']} / {s['incorrect_memory_updates']} |")
out.append(f"| End-to-end task success | all demos | {dm['n_turns']} turns | {pct(dm['task_success_rate'])} |")

out.append("\n### Table 5 data — ablations\n")
out.append("Exp1 single vs multi-frame OCR: single-first " + pct(pk["single_frame_first"]["exact_accuracy"]) +
           f" (n={pk['single_frame_first']['n_cases']}), multi-frame " + pct(pk["multi_frame"]["exact_accuracy"]) +
           f" (n={pk['multi_frame']['n_cases']}), single over all frames " + pct(pk["single_frame_all_frames"]["exact_accuracy"]) +
           f" (n={pk['single_frame_all_frames']['n_frames']} frames)")
out.append("\n| Config | n | known recognition | FAR | FRR | wrong identity | overall |\n|---|---|---|---|---|---|---|")
for k in ("test_yolo_3refs", "exp2_center_crop_3refs", "exp3_yolo_1ref", "exp3_center_1ref"):
    v = ob[k]
    out.append(f"| {k} | {v['n_queries']} | {pct(v['recognition_accuracy_known'])} | {pct(v['FAR'])} | {pct(v['FRR'])} | {v['wrong_identity']} | {pct(v['overall_accuracy'])} |")
out.append("\nThreshold sweep (test split, 3 refs): min_sim / margin / FAR / FRR / accuracy")
for r in ob["exp6_threshold_sweep_test"]:
    if r["min_similarity"] in (0.45, 0.5, 0.54, 0.55, 0.6, 0.65):
        out.append(f"- {r['min_similarity']} / {r['margin']} / {pct(r['FAR'])} / {pct(r['FRR'])} / {pct(r['accuracy'])}")
cal = load("calibration_sweep.json")
best = sorted(cal, key=lambda r: r["balanced_error"])[:3]
out.append("\nCalibration split best rows: " + "; ".join(
    f"{r['min_similarity']}/{r['margin']}: FAR {pct(r['FAR'])}, FRR {pct(r['FRR'])}, acc {pct(r['accuracy'])}" for r in best))
out.append("\nExp5 threads (model mean ms 1t -> 4t): " + "; ".join(f"{n} {t1[n]['mean_ms']:.1f} -> {t4[n]['mean_ms']:.1f}" for n in t1))
out.append("\nExp7 DB scale (4 threads run):\n\n| objects | embeddings | search median ms | SQLite load ms | index MB |\n|---|---|---|---|---|")
for r in load("bench_dbscale_t4.json"):
    out.append(f"| {r['objects']} | {r['embeddings']} | {r['search']['median_ms']:.3f} | {r['sqlite_load_ms']:.1f} | {r['index_mb']:.2f} |")
(ROOT / "reports" / "tables.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
