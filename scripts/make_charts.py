"""Generate performance charts from reports/raw/*.json into reports/charts/. All values are measured."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "reports" / "raw"
OUT = ROOT / "reports" / "charts"
OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    return json.loads((RAW / name).read_text())


def grouped(ax, labels, series, ylabel, title, rot=20):
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    for i, (name, vals) in enumerate(series.items()):
        b = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=name)
        ax.bar_label(b, fmt="%.0f" if max(vals) > 20 else "%.2f", fontsize=7)
    ax.set_xticks(x, labels, rotation=rot, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)


def model_latency():
    t1 = {m["model"]: m for m in load("bench_models_t1.json")}
    t4 = {m["model"]: m for m in load("bench_models_t4.json")}
    names = list(t1)
    fig, ax = plt.subplots(figsize=(10, 5))
    grouped(ax, names, {"1 thread mean": [t1[n]["mean_ms"] for n in names],
                        "4 threads mean": [t4[n]["mean_ms"] for n in names],
                        "1 thread p95": [t1[n]["p95_ms"] for n in names],
                        "4 threads p95": [t4[n]["p95_ms"] for n in names]},
            "latency per inference (ms)", "Individual model latency, desktop x86 CPU (shared VM)")
    fig.tight_layout(); fig.savefig(OUT / "model_latency.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    grouped(ax, names, {"RSS increase after load (MB)": [t4[n]["incremental_mb"] for n in names]},
            "MB", "Memory added by loading each model (isolated process, 4 threads)")
    fig.tight_layout(); fig.savefig(OUT / "model_memory.png", dpi=130); plt.close(fig)


def e2e():
    e1 = load("bench_e2e_t1.json")["stories"]
    e4 = load("bench_e2e_t4.json")["stories"]
    names = list(e1)
    fig, ax = plt.subplots(figsize=(10, 5))
    grouped(ax, names, {"1 thread median": [e1[n]["to_first_audio"]["median_ms"] for n in names],
                        "4 threads median": [e4[n]["to_first_audio"]["median_ms"] for n in names],
                        "4 threads p95": [e4[n]["to_first_audio"]["p95_ms"] for n in names]},
            "ms from end of voice command to first playable audio", "End-to-end latency per user story (30 runs)")
    fig.tight_layout(); fig.savefig(OUT / "e2e_latency.png", dpi=130); plt.close(fig)

    # stage breakdown, 4 threads
    stories = names
    stages = {}
    for s in stories:
        for k, v in e4[s]["stages_mean_ms"].items():
            stages.setdefault(k, {})[s] = v
    order = sorted(stages, key=lambda k: -sum(stages[k].values()))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bottom = np.zeros(len(stories))
    for k in order:
        vals = np.array([stages[k].get(s, 0) for s in stories])
        ax.bar(stories, vals, bottom=bottom, label=k)
        bottom += vals
    ax.set_ylabel("mean stage time (ms)")
    ax.set_title("Stage breakdown per story, 4 threads")
    ax.set_xticks(range(len(stories)), stories, rotation=20, ha="right")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "e2e_stage_breakdown.png", dpi=130); plt.close(fig)


def complexity():
    c = load("complexity.json")
    names = list(c)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    grouped(a1, names, {"file size (MB)": [c[n]["file_mb"] for n in names]}, "MB", "Model file size", 25)
    macs = [(n, c[n]["macs"] / 1e6) for n in names if c[n].get("macs")]
    grouped(a2, [m[0] for m in macs], {"MMACs": [m[1] for m in macs]}, "MMACs",
            "Compute per inference (Piper, Vosk: not measurable)", 25)
    fig.tight_layout(); fig.savefig(OUT / "model_complexity.png", dpi=130); plt.close(fig)


def objects():
    o = load("eval_objects.json")
    cfgs = [("test_yolo_3refs", "YOLO crop\n3 refs"), ("exp2_center_crop_3refs", "centre crop\n3 refs"),
            ("exp3_yolo_1ref", "YOLO crop\n1 ref"), ("exp3_center_1ref", "centre crop\n1 ref")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped(ax, [c[1] for c in cfgs], {
        "known-object recognition": [100 * o[c[0]]["recognition_accuracy_known"] for c in cfgs],
        "false acceptance (unknowns)": [100 * o[c[0]]["FAR"] for c in cfgs],
        "false rejection (known)": [100 * o[c[0]]["FRR"] for c in cfgs]},
        "%", "Object matching ablations, test split (132 queries, threshold 0.54)", 0)
    fig.tight_layout(); fig.savefig(OUT / "object_ablation.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mg, style in ((0.0, "-"), (0.04, "--"), (0.08, ":")):
        rows = [r for r in o["exp6_threshold_sweep_test"] if r["margin"] == mg]
        ax.plot([r["min_similarity"] for r in rows], [100 * r["FAR"] for r in rows], style, marker="o",
                label=f"FAR, margin {mg}")
        ax.plot([r["min_similarity"] for r in rows], [100 * r["FRR"] for r in rows], style, marker="s",
                label=f"FRR, margin {mg}")
    ax.axvline(0.54, color="k", lw=1, label="calibrated 0.54")
    ax.set_xlabel("min_similarity"); ax.set_ylabel("%")
    ax.set_title("Threshold sweep on the TEST split (for illustration; selection used calibration split)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "threshold_sweep.png", dpi=130); plt.close(fig)


def speech():
    s = load("eval_speech.json")["summary"]
    splits = ["all", "dev", "heldout", "snr_clean", "snr_20", "snr_10"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    grouped(ax, splits, {"restricted WER %": [100 * s["restricted"][k]["WER"] for k in splits],
                         "unrestricted WER %": [100 * s["unrestricted"][k]["WER"] for k in splits],
                         "restricted intent acc %": [100 * s["restricted"][k]["intent_accuracy"] for k in splits],
                         "unrestricted intent acc %": [100 * s["unrestricted"][k]["intent_accuracy"] for k in splits]},
            "%", "Vosk speech recognition: restricted command grammar vs unrestricted (310 TTS utterances)", 0)
    fig.tight_layout(); fig.savefig(OUT / "speech_modes.png", dpi=130); plt.close(fig)


def dbscale():
    d = load("bench_dbscale_t4.json")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    n = [r["objects"] for r in d]
    ax.plot(n, [r["search"]["median_ms"] for r in d], "o-", label="cosine search median (ms)")
    ax.plot(n, [r["sqlite_load_ms"] for r in d], "s-", label="SQLite index load (ms)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("objects (3 synthetic embeddings each)"); ax.set_ylabel("ms (log)")
    ax.set_title("Memory database scalability (synthetic embeddings)")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(OUT / "db_scale.png", dpi=130); plt.close(fig)


def alt_encoders():
    """MobileNetV3-small vs TinyCLIP: accuracy, latency, memory (all measured)."""
    m, t = load("eval_objects.json"), load("eval_objects_tinyclip.json")
    keys = [("test_yolo_3refs", "YOLO\n3 refs"), ("exp2_center_crop_3refs", "centre\n3 refs"),
            ("exp3_yolo_1ref", "YOLO\n1 ref"), ("exp3_center_1ref", "centre\n1 ref")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, met, title in zip(axs, ("recognition_accuracy_known", "FAR", "FRR"),
                              ("Known-object recognition", "False acceptance (unknowns)", "False rejection (known)")):
        grouped(ax, [k[1] for k in keys], {"MobileNetV3-small": [100 * m[k[0]][met] for k in keys],
                                           "TinyCLIP ViT-8M": [100 * t[k[0]][met] for k in keys]}, "%", title, 0)
    fig.suptitle("Object matching ablations, test split (132 queries), thresholds calibrated per encoder")
    fig.tight_layout(); fig.savefig(OUT / "alt_object_accuracy.png", dpi=130); plt.close(fig)

    conds = list(m["by_condition_yolo_3refs"])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, met, title in zip(axs, ("recognition_accuracy_known", "FAR", "FRR"),
                              ("Known-object recognition", "False acceptance", "False rejection")):
        grouped(ax, [c.replace("_", "\n") for c in conds],
                {"MobileNetV3-small": [100 * m["by_condition_yolo_3refs"][c][met] for c in conds],
                 "TinyCLIP ViT-8M": [100 * t["by_condition_yolo_3refs"][c][met] for c in conds]}, "%", title, 0)
    fig.suptitle("By condition, YOLO crop, 3 refs (far = distance_far)")
    fig.tight_layout(); fig.savefig(OUT / "alt_object_by_condition.png", dpi=130); plt.close(fig)

    b1 = {r["model"]: r for r in load("bench_alt_t1.json")}
    b4 = {r["model"]: r for r in load("bench_alt_t4.json")}
    mods = ["mobilenet_v3_small", "tinyclip_vision"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    grouped(axs[0], mods, {"1 thread": [b1[k]["mean_ms"] for k in mods], "4 threads": [b4[k]["mean_ms"] for k in mods]},
            "mean ms per crop embedding", "Embedder latency (isolated process)", 0)
    grouped(axs[1], mods, {"1 thread": [b1[k]["p95_ms"] for k in mods], "4 threads": [b4[k]["p95_ms"] for k in mods]},
            "p95 ms", "Embedder p95 latency", 0)
    grouped(axs[2], mods + ["tinyclip_text"], {"RSS added by model load (4 threads)":
            [b4[k]["incremental_mb"] for k in mods + ["tinyclip_text"]],
            "peak VmHWM (4 threads)": [b4[k]["peak_rss_mb"] for k in mods + ["tinyclip_text"]]}, "MB", "Memory", 0)
    fig.tight_layout(); fig.savefig(OUT / "alt_encoder_latency_memory.png", dpi=130); plt.close(fig)


def alt_parsers():
    d = load("eval_intents.json")["summary"]
    keys = ["reference_text/all", "asr_restricted/all", "asr_restricted/heldout", "asr_unrestricted/all",
            "asr_unrestricted/heldout"]
    labels = [k.replace("/", "\n").replace("asr_", "") for k in keys]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, met, title in zip(axs, ("intent_accuracy", "entity_accuracy_strict"), ("Intent accuracy", "Argument / entity accuracy")):
        grouped(ax, labels, {n: [100 * d[k][n][met] for k in keys] for n in ("rules", "functiongemma", "hybrid")}, "%", title, 0)
        ax.set_ylim(0, 110)
    fig.suptitle("Command parsing: rules vs FunctionGemma-270M vs hybrid (rules first, LLM when rules return unknown)")
    fig.tight_layout(); fig.savefig(OUT / "alt_parser_accuracy.png", dpi=130); plt.close(fig)

    fg = {}
    for t in (1, 4):
        fg[t] = [r for r in load(f"bench_alt_t{t}.json") if r["model"].startswith("functiongemma")][0]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    grouped(ax, ["1 thread", "4 threads"], {
        "cold: mean": [fg[t]["cold"]["mean_ms"] for t in (1, 4)],
        "cold: prompt eval": [fg[t]["cold"]["prompt_eval_ms_mean"] for t in (1, 4)],
        "warm (prefix cached): mean": [fg[t]["warm"]["mean_ms"] for t in (1, 4)],
        "warm: generation": [fg[t]["warm"]["gen_ms_mean"] for t in (1, 4)]}, "ms",
        "FunctionGemma-270M Q8_0 tool call, ~787-token prompt, ~10 generated tokens", 0)
    fig.tight_layout(); fig.savefig(OUT / "alt_functiongemma_latency.png", dpi=130); plt.close(fig)


DET = ["yolov8n", "yolo11n", "yolo26n", "yolo26s", "dfine-n", "rtdetrv2-s", "rtdetr-l"]


def detectors():
    """Alternative detectors: accuracy (COCO subset, own samples, downstream) and CPU latency / memory (measured)."""
    if not (RAW / "eval_detectors_coco.json").exists():
        return
    c, sm = load("eval_detectors_coco.json"), load("eval_detectors_samples.json")
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    grouped(axs[0], DET, {"mAP50-95": [100 * c[m]["coco"]["mAP50_95"] for m in DET], "mAP50": [100 * c[m]["coco"]["mAP50"] for m in DET]},
            "%", f"COCO val2017 subset ({c['yolov8n']['coco']['images']} images)")
    grouped(axs[1], DET, {"any box IoU>=0.5": [100 * sm[m]["detection_recall_own_samples"]["all"]["recall_iou50"] for m in DET],
                          "selected target IoU>=0.5": [100 * sm[m]["detection_recall_own_samples"]["all"]["target_iou50"] for m in DET]},
            "%", "Recall on own object samples (301 GT boxes)")
    grouped(axs[2], DET, {"YOLOv8n thresholds": [100 * sm[m]["downstream_object_memory"]["fixed_thresholds"]["test_yolo_3refs"]["overall_accuracy"] for m in DET],
                          "recalibrated": [100 * sm[m]["downstream_object_memory"]["recalibrated"]["test_yolo_3refs"]["overall_accuracy"] for m in DET]},
            "%", "Object memory overall accuracy (test split, MobileNet)")
    for ax in axs:
        ax.set_ylim(0, 105)
    fig.tight_layout(); fig.savefig(OUT / "det_accuracy.png", dpi=130); plt.close(fig)

    b1 = {r["model"][4:]: r for r in load("bench_det_t1.json")}
    b4 = {r["model"][4:]: r for r in load("bench_det_t4.json")}
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
    grouped(axs[0], DET, {"1 thread mean": [b1[m]["mean_ms"] for m in DET], "4 threads mean": [b4[m]["mean_ms"] for m in DET]},
            "ms per 640x640 inference", "Detector latency, ONNX Runtime CPU (isolated process)")
    grouped(axs[1], DET, {"RSS added by load": [b4[m]["incremental_mb"] for m in DET], "peak VmHWM": [b4[m]["peak_rss_mb"] for m in DET]},
            "MB", "Detector memory (4 threads)")
    fig.tight_layout(); fig.savefig(OUT / "det_latency_memory.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for m in DET:
        x, y = b4[m]["mean_ms"], 100 * c[m]["coco"]["mAP50_95"]
        ax.scatter(x, y, s=60)
        ax.annotate(m, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("mean latency, 4 threads, ms (log)"); ax.set_ylabel("COCO subset mAP50-95 (%)")
    ax.set_title("Accuracy vs CPU latency"); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(OUT / "det_pareto.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    for f in (model_latency, e2e, complexity, objects, speech, dbscale, alt_encoders, alt_parsers, detectors):
        f()
    print("charts:", sorted(p.name for p in OUT.glob("*.png")))
