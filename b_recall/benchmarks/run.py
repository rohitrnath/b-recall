"""CPU benchmark driver: per-model (isolated subprocesses), complexity, end-to-end user stories."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from b_recall.benchmarks.common import RAW, REPO_ROOT, S, env_info, gt, save
from b_recall.utils.profiler import latency_stats, peak_rss_mb

VISION = ["yolov8n", "mobilenet_v3_small", "ppocrv5_det", "ppocrv5_rec"]
SPEECH = ["vosk_restricted", "vosk_unrestricted", "piper"]


def model_files():
    md = S.models_dir
    return {"yolov8n": md / "yolov8n.onnx", "mobilenet_v3_small": md / "mobilenet_v3_small.tflite",
            "ppocrv5_det": md / "ch_PP-OCRv5_det_mobile.onnx", "ppocrv5_rec": md / "en_PP-OCRv5_rec_mobile.onnx",
            "piper": md / "en_US-lessac-medium.onnx", "vosk": md / "vosk-model-small-en-in-0.4"}


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def complexity_table():
    from b_recall.benchmarks.complexity import onnx_complexity, tflite_complexity

    f = model_files()
    rows = {
        "yolov8n": {"architecture": "YOLOv8n (CSPDarknet-P5 + PAN, anchor-free head)",
                    **onnx_complexity(f["yolov8n"], {"images": [1, 3, 640, 640]})},
        "mobilenet_v3_small": {"architecture": "MobileNetV3-Small feature extractor (MediaPipe)",
                               **tflite_complexity(f["mobilenet_v3_small"])},
        "ppocrv5_det": {"architecture": "PP-OCRv5 mobile DB text detector (PP-LCNetV3 backbone)",
                        **onnx_complexity(f["ppocrv5_det"], {"x": [1, 3, 544, 960]})},
        "ppocrv5_rec": {"architecture": "en_PP-OCRv5 mobile recogniser (PP-LCNetV3 + SVTR neck, CTC)",
                        **onnx_complexity(f["ppocrv5_rec"], {"x": [1, 3, 48, 320]})},
        "piper": {"architecture": "Piper VITS (medium)", **onnx_complexity(f["piper"])},
        "vosk": {"architecture": "Kaldi nnet3 TDNN-F acoustic model + HCLr/Gr graphs", "parameters": None,
                 "param_method": "not measurable through the Vosk API (Kaldi nnet3); am/final.mdl size reported",
                 "macs": None, "mac_method": "not measurable",
                 "final_mdl_bytes": (f["vosk"] / "am" / "final.mdl").stat().st_size},
    }
    for k, r in rows.items():
        r["file_bytes"] = dir_size(f[k])
        r["file_mb"] = round(r["file_bytes"] / 1e6, 2)
    return rows


def complexity_alt():
    from b_recall.benchmarks.complexity import onnx_complexity

    f = S.models_dir
    rows = {"tinyclip_vision": {"architecture": "TinyCLIP ViT-8M/16 image tower + projection (ONNX FP32)",
                                **onnx_complexity(f / S.get("tinyclip.vision_model"), {"pixel_values": [1, 3, 224, 224]})},
            "tinyclip_text": {"architecture": "TinyCLIP text transformer (3M-class) + projection (ONNX FP32)",
                              **onnx_complexity(f / S.get("tinyclip.text_model"), {"input_ids": [1, 77], "attention_mask": [1, 77]})}}
    for k, key in (("tinyclip_vision", "tinyclip.vision_model"), ("tinyclip_text", "tinyclip.text_model")):
        rows[k]["file_bytes"] = (f / S.get(key)).stat().st_size
        rows[k]["file_mb"] = round(rows[k]["file_bytes"] / 1e6, 2)
    try:
        import llama_cpp
        from llama_cpp import Llama

        path = f / S.get("agent.functiongemma_model")
        llm = Llama(model_path=str(path), n_ctx=256, verbose=False)
        rows["functiongemma"] = {"architecture": "Gemma 3 270M decoder, 18 layers, d=640 (GGUF Q8_0)",
                                 "parameters": int(llama_cpp.llama_model_n_params(llm.model)),
                                 "param_method": "llama_model_n_params (GGUF)", "macs": None,
                                 "mac_method": "not computed (autoregressive; ~2 x params FLOPs per token)",
                                 "file_bytes": path.stat().st_size, "file_mb": round(path.stat().st_size / 1e6, 2)}
    except Exception as e:  # pragma: no cover
        rows["functiongemma"] = {"error": repr(e)}
    return rows


def complexity_det():
    from b_recall.benchmarks.complexity import onnx_complexity
    from b_recall.vision.detector import DETECTORS

    rows = {}
    for n, (rel, kind) in DETECTORS.items():
        p = S.models_dir / rel
        if not p.exists():
            rows[n] = {"error": "weights missing"}
            continue
        import onnx

        inp = onnx.load(str(p), load_external_data=False).graph.input[0].name
        c = onnx_complexity(p, {inp: [1, 3, 640, 640]})
        c["gflops"] = round(2 * c["macs"] / 1e9, 2) if c.get("macs") else None
        rows[n] = {"kind": kind, "file_bytes": p.stat().st_size, "file_mb": round(p.stat().st_size / 1e6, 2), **c}
    return rows


def run_model(name, threads, warmup, runs):
    cmd = [sys.executable, "-m", "b_recall.benchmarks.model_bench", "--model", name, "--threads", str(threads),
           "--warmup", str(warmup), "--runs", str(runs)]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    line = next((l for l in p.stdout.splitlines() if l.startswith("@@JSON@@")), None)
    if not line:
        return {"model": name, "error": p.stderr[-800:]}
    return json.loads(line[8:])


STORIES = [
    ("remember_parking", "remember_parking", lambda g: g["parking"][0]["frames"]),
    ("recall_parking", "recall_parking", lambda g: []),
    ("verify_parking", "verify_parking", lambda g: next(e for e in g["parking"] if e["id"] == "p02_b2_c_042/normal")["frames"]),
    ("register_object", "register_bottle", lambda g: g["objects"]["story"]["register"]),
    ("recognize_object", "is_this_bottle", lambda g: [g["objects"]["story"]["is_this"]]),
    ("recall_object", "recall_bottle", lambda g: []),
    ("remember_product_price", "remember_price", lambda g: next(e for e in g["products"] if e["id"] == "pr01_coffee_500_499")["frames"]),
    ("compare_product_price", "compare_price", lambda g: next(e for e in g["products"] if e["id"] == "pr02_coffee_500_449")["frames"]),
]


def run_e2e(threads, runs, warmup=3, overrides=None, only_stories=None):
    from b_recall.agent.orchestrator import Orchestrator
    from b_recall.vision.camera import ReplayCamera

    g = gt()
    st = g["audio_story"]
    cam = ReplayCamera([])
    tmp = Path(tempfile.mkdtemp(prefix="brecall_bench_"))
    from b_recall.config import load_settings

    o = Orchestrator(load_settings(overrides) if overrides else S, tmp / "bench.db", cam, threads=threads, tts=True,
                     out_dir=tmp / "wav")
    P = lambda xs: [REPO_ROOT / x for x in xs]

    def turn(wav, frames):
        cam.set_view(P(frames))
        return o.handle_audio(REPO_ROOT / st[wav]["path"])

    # seed memory with confirmed records (also loads every model once)
    seed = [("remember_parking", STORIES[0][2](g)), ("yes", []), ("register_bottle", STORIES[3][2](g)), ("yes", []),
            ("remember_price", STORIES[6][2](g)), ("yes", [])]
    for w, f in seed:
        turn(w, f)
    out = {}
    for story, wav, frames_fn in STORIES:
        if only_stories and story not in only_stories:
            continue
        fr = frames_fn(g)
        for _ in range(warmup):
            turn(wav, fr)
        lat, tot, stages, resp, models, cams = [], [], {}, None, None, None
        for _ in range(runs):
            tr = turn(wav, fr)
            lat.append(tr.compute_ms); tot.append(tr.total_ms)
            for k, v in tr.stages_ms.items():
                stages.setdefault(k, []).append(v)
            resp, models, cams = tr.response, tr.models_invoked, tr.camera_activated
        o.fsm.pending = None
        out[story] = {"command_wav": st[wav]["path"], "frames": len(fr), "response": resp, "models_invoked": models,
                      "camera_activated": cams, "to_first_audio": latency_stats(lat), "incl_full_tts": latency_stats(tot),
                      "stages_mean_ms": {k: float(np.mean(v)) for k, v in sorted(stages.items(), key=lambda kv: -np.mean(kv[1]))}}
        print(f"  e2e {story:<24s} median {out[story]['to_first_audio']['median_ms']:.0f} ms  models={models}")
    o.close()
    return {"threads": threads, "runs": runs, "warmup": warmup, "peak_rss_mb_process": peak_rss_mb(), "overrides": overrides,
            "measurement": "perf_counter_ns from end of voice command (complete WAV available) to first playable TTS chunk; "
                           "human confirmation time excluded (separate turns).", "stories": out}


def run_benchmarks(device="cpu", threads=1, warmup=10, runs=100, e2e_runs=30, only=None):
    RAW.mkdir(parents=True, exist_ok=True)
    env = env_info(threads)
    save(f"environment_t{threads}.json", env)
    print(f"CPU: {env['cpu_model']}  logical={env['logical_cores']}  threads={threads}")
    todo = only or ["complexity", "models", "speech", "e2e", "dbscale"]
    if "complexity" in todo:
        save("complexity.json", complexity_table())
        print("  complexity table written")
    if "models" in todo or "speech" in todo:
        res = []
        names = (VISION if "models" in todo else []) + (SPEECH if "speech" in todo else [])
        for n in names:
            w, r = (warmup, runs) if n in VISION else (3, 30)
            t0 = time.time()
            r_ = run_model(n, threads, w, r)
            res.append(r_)
            if "error" in r_:
                print(f"  {n}: ERROR {r_['error'][-300:]}")
            else:
                print(f"  {n:<20s} mean {r_['mean_ms']:.2f} ms  p95 {r_['p95_ms']:.2f}  +RSS {r_['incremental_mb']:.0f} MB  ({time.time()-t0:.0f}s)")
        save(f"bench_models_t{threads}.json", res)
        with open(RAW / f"bench_models_t{threads}.csv", "w", newline="") as f:
            keys = ["model", "threads", "backend", "init_ms", "first_inference_ms", "mean_ms", "median_ms", "p90_ms", "p95_ms",
                    "p99_ms", "min_ms", "max_ms", "std_ms", "throughput_per_s", "cpu_percent_of_one_core",
                    "incremental_mb", "peak_rss_mb", "rtf_mean"]
            w_ = csv.DictWriter(f, keys, extrasaction="ignore")
            w_.writeheader()
            for r_ in res:
                w_.writerow({k: r_.get(k) for k in keys})
    if "e2e" in todo:
        e = run_e2e(threads, e2e_runs)
        save(f"bench_e2e_t{threads}.json", e)
        with open(RAW / f"bench_e2e_t{threads}.csv", "w", newline="") as f:
            w_ = csv.writer(f)
            w_.writerow(["story", "threads", "median_ms", "mean_ms", "p95_ms", "min_ms", "max_ms", "n", "models"])
            for k, v in e["stories"].items():
                a = v["to_first_audio"]
                w_.writerow([k, threads, a["median_ms"], a["mean_ms"], a["p95_ms"], a["min_ms"], a["max_ms"], a["n"],
                             "+".join(v["models_invoked"]) or "none"])
    if "dbscale" in todo:
        save(f"bench_dbscale_t{threads}.json", db_scale())
    if "alt" in todo:      # optional alternative models: TinyCLIP, FunctionGemma (isolated subprocess each)
        res = []
        for n, w, r in (("mobilenet_v3_small", warmup, runs), ("tinyclip_vision", warmup, runs), ("tinyclip_text", warmup, runs),
                        ("functiongemma", 3, 30)):
            r_ = run_model(n, threads, w, r)
            res.append(r_)
            print(f"  {n:<20s} " + (f"ERROR {r_['error'][-300:]}" if "error" in r_ else
                  f"mean {r_['mean_ms']:.2f} ms  p95 {r_['p95_ms']:.2f}  +RSS {r_['incremental_mb']:.0f} MB  peak {r_['peak_rss_mb']:.0f} MB"))
        save(f"bench_alt_t{threads}.json", res)
        if threads == 1 or not (RAW / "complexity_alt.json").exists():
            save("complexity_alt.json", complexity_alt())
    if "det" in todo:      # alternative detectors (docs/Detector_Comparison.md), isolated subprocess each
        from b_recall.benchmarks.detectors import ALL
        from b_recall.vision.detector import DETECTORS

        res = []
        for n in ALL:
            if not (S.models_dir / DETECTORS[n][0]).exists():
                res.append({"model": "det:" + n, "error": "weights missing"})
                continue
            r_ = run_model("det:" + n, threads, warmup, runs)
            res.append(r_)
            print(f"  {n:<12s} " + (f"ERROR {r_['error'][-300:]}" if "error" in r_ else
                  f"mean {r_['mean_ms']:.2f} ms  p95 {r_['p95_ms']:.2f}  +RSS {r_['incremental_mb']:.0f} MB  peak {r_['peak_rss_mb']:.0f} MB"), flush=True)
        save(f"bench_det_t{threads}.json", res)
        if threads == 1 or not (RAW / "complexity_det.json").exists():
            save("complexity_det.json", complexity_det())
    if "e2e_det" in todo:
        from b_recall.benchmarks.detectors import ALL

        stories = ["register_object", "recognize_object", "verify_parking"]
        out = {n: run_e2e(threads, e2e_runs, overrides={"detector": {"type": n}}, only_stories=stories) for n in ALL}
        save(f"bench_e2e_det_t{threads}.json", out)
    if "e2e_alt" in todo:
        obj = ["register_object", "recognize_object", "recall_object"]
        out = {"tinyclip": run_e2e(threads, e2e_runs, overrides={"embedder": {"type": "tinyclip"}}, only_stories=obj),
               "mobilenet_same_run": run_e2e(threads, e2e_runs, only_stories=obj),
               "functiongemma_parser": run_e2e(threads, e2e_runs, overrides={"agent": {"intent_parser": "functiongemma"}}),
               "hybrid_parser": run_e2e(threads, e2e_runs, overrides={"agent": {"intent_parser": "hybrid"}},
                                        only_stories=["recall_parking", "register_object", "compare_product_price"])}
        save(f"bench_e2e_alt_t{threads}.json", out)
    return 0


def db_scale(sizes=(10, 100, 1000, 10000), refs=3, queries=200):
    """Experiment 7: SYNTHETIC random unit embeddings (not real images), exact NumPy search + SQLite load."""
    import psutil

    from b_recall.memory.database import Database
    from b_recall.memory.vector_store import VectorStore

    rng = np.random.default_rng(0)
    out = []
    for n in sizes:
        tmp = Path(tempfile.mkdtemp()) / "scale.db"
        db = Database(tmp)
        vecs = rng.normal(size=(n * refs, 1024)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        t0 = time.perf_counter_ns()
        with db.tx() as c:
            for i in range(n):
                oid = c.execute("INSERT INTO objects(name,category,created_at) VALUES(?,?,?)", (f"obj{i}", "x", 0)).lastrowid
                for r in range(refs):
                    db.add_embedding(c, "object", oid, vecs[i * refs + r], "synthetic", "1", 1.0, 0)
        insert_ms = (time.perf_counter_ns() - t0) / 1e6
        rss0 = psutil.Process().memory_info().rss
        t0 = time.perf_counter_ns()
        vs = VectorStore("synthetic", 1024)
        vs.load(db.embeddings_for("object", "synthetic", "1"))
        load_ms = (time.perf_counter_ns() - t0) / 1e6
        q = rng.normal(size=(queries, 1024)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        lat = []
        for i in range(queries):
            t0 = time.perf_counter_ns()
            vs.owner_scores(q[i])
            lat.append((time.perf_counter_ns() - t0) / 1e6)
        out.append({"objects": n, "embeddings": n * refs, "sqlite_insert_ms": insert_ms, "sqlite_load_ms": load_ms,
                    "index_mb": vs.mat.nbytes / 1e6, "db_file_mb": tmp.stat().st_size / 1e6,
                    "rss_delta_mb": (psutil.Process().memory_info().rss - rss0) / 1e6, "search": latency_stats(lat),
                    "data": "synthetic random embeddings"})
        db.close()
        print(f"  db scale {n:>6d} objects: search median {out[-1]['search']['median_ms']:.3f} ms, load {load_ms:.0f} ms")
    return out
