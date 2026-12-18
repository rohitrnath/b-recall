"""B Recall command-line interface.

  python -m b_recall setup | doctor | demo | live | benchmark | ask | calibrate | evaluate
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

from b_recall.config import REPO_ROOT, load_settings


def cmd_setup(a):
    from b_recall.setup_models import run_setup

    backend = getattr(a, "backend", "baseline")
    if backend in ("yolox", "yolov8n", "all"):
        from b_recall.setup_models import MANIFEST, fetch
        manifest = json.loads(MANIFEST.read_text())
        root = load_settings().models_dir
        if backend == "yolox":
            # Include the default checkpoint when installing the entire YOLOX family.
            default = next(m for m in manifest["models"] if m["name"] == "yolox-s")
            entries = [(default, root)] + [(m, root / "detectors") for m in manifest["yolox"]]
        else:
            entries = [(m, root) for m in manifest["yolov8n"]]
        for model, directory in entries:
            result = fetch(model, directory)
            print(f"{result['name']} {result['status']}")
        if backend != "all":
            return 0
    if backend in ("router", "photo-qa"):
        from b_recall.setup_models import MANIFEST, fetch
        manifest = json.loads(MANIFEST.read_text())
        for key in (["qwen35_router", "qwen35_vision"] if backend == "photo-qa" else ["qwen35_router"]):
            result = fetch(manifest[key], load_settings().models_dir / "qwen35")
            print(f"{result['name']} {result['status']}")
        return 0
    if backend in ("baseline", "all"):
        for r in run_setup(with_datasets=not a.models_only):
            print(f"  {r['name']}: {r['status']}")
    if backend in ("qwen", "all"):
        from b_recall.setup_models import run_setup_qwen

        for r in run_setup_qwen():
            print(f"  {r['name']}: {r['status']}")
        if not (REPO_ROOT / "samples" / "qwen_extra_cases.json").exists():
            import subprocess

            subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "make_qwen_extra_cases.py")], check=True)
    if a.optional:
        from b_recall.setup_models import run_setup_optional

        for r in run_setup_optional():
            print(f"  {r['name']}: {r['status']}")
        print("  TinyCLIP ONNX export (optional venv with torch + transformers): venv-export/bin/python scripts/export_tinyclip.py")
    if not a.no_samples:
        import subprocess

        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "generate_samples.py")], check=True)
    print("setup complete")
    return 0


def _block_network():
    """Offline guarantee: every non-loopback connection fails. Loopback stays open for the optional,
    127.0.0.1-bound llama-server (Qwen backend), which has no HTTP client of its own."""
    from b_recall.benchmarks.qwen_compare import block_network_except_loopback

    block_network_except_loopback()


def _doctor_qwen(s) -> bool:
    import subprocess

    from b_recall.setup_models import sha256

    ok = True
    man = json.loads((REPO_ROOT / "b_recall" / "config" / "models.json").read_text())
    for m in man.get("qwen_models", []):
        p = s.models_dir / m["subdir"] / m["file"]
        if not p.exists():
            print(f"  [!!] {m['file']} missing (run: python -m b_recall setup --backend qwen)")
            ok = False
            continue
        good = sha256(p) == m["sha256"]
        ok &= good
        print(f"  [{'ok' if good else '!!'}] {m['file']} sha256 {'verified' if good else 'MISMATCH'} ({m['license']})")
    b = s.models_dir / s.get("qwen.server_binary")
    if not b.exists():
        print(f"  [!!] llama-server missing: {b}")
        return False
    v = subprocess.run([str(b), "--version"], capture_output=True, text=True).stderr
    pin = man["qwen_runtime"]["commit"][:7]
    print(f"  [{'ok' if pin in v else '!!'}] llama.cpp {v.strip().splitlines()[0] if v.strip() else '?'} (pinned {pin})")
    ok &= pin in v
    ldd = subprocess.run(["ldd", str(b)], capture_output=True, text=True).stdout
    net = [l.split()[0] for l in ldd.splitlines() if "curl" in l or "ssl" in l]
    print(f"  [{'ok' if not net else '!!'}] llama-server links no HTTP/TLS client library {net or ''}")
    ok &= not net
    from b_recall.vlm.qwen_perception import QwenPerception

    q = QwenPerception(s, 2, log_dir=REPO_ROOT / "outputs" / "qwen")
    try:
        q.server.start()
        pl = q.server.placement
        print(f"  [{'ok' if pl.get('cpu_only') else '!!'}] llama-server on 127.0.0.1 loaded in {q.server.load_ms:.0f} ms; "
              f"CPU-only placement verified from log: {pl.get('cpu_only')}")
        ok &= bool(pl.get("cpu_only"))
    except Exception as e:
        print(f"  [!!] llama-server failed to start: {e}")
        ok = False
    finally:
        q.close()
    return ok


def cmd_doctor(a):
    import importlib

    s = load_settings()
    ok = True
    if getattr(a, "backend", "baseline") == "qwen":
        ok = _doctor_qwen(s)
        print("doctor:", "OK" if ok else "PROBLEMS FOUND")
        return 0 if ok else 1
    print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}")
    for mod in ["numpy", "cv2", "onnxruntime", "ai_edge_litert", "vosk", "piper", "soundfile", "scipy", "psutil",
                "pyclipper", "yaml"]:
        try:
            m = importlib.import_module(mod)
            print(f"  [ok] {mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            ok = False
            print(f"  [!!] {mod}: {e}")
    man = json.loads((REPO_ROOT / "b_recall" / "config" / "models.json").read_text())
    from b_recall.setup_models import sha256

    for m in man["models"]:
        p = s.models_dir / (m.get("extract_to") or m["file"])
        if not p.exists():
            ok = False
            print(f"  [!!] model missing: {p} (run: python -m b_recall setup)")
        elif p.is_file():
            good = sha256(p) == m["sha256"]
            ok &= good
            print(f"  [{'ok' if good else '!!'}] {m['name']} sha256 {'verified' if good else 'MISMATCH'}")
        else:
            print(f"  [ok] {m['name']} (extracted dir)")
    import onnxruntime as ort

    print(f"  onnxruntime providers: {ort.get_available_providers()}")
    print(f"  samples: {'present' if (REPO_ROOT / 'samples' / 'ground_truth.json').exists() else 'missing'}")
    if getattr(a, "backend", "baseline") == "all":
        print("  -- optional Qwen3-VL backend --")
        ok &= _doctor_qwen(s)
    print("doctor:", "OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


def cmd_demo(a):
    if a.offline:
        _block_network()
    from b_recall.demo import SCENARIOS, run_scenario

    names = list(SCENARIOS) if (a.all or not a.scenario) else [a.scenario]
    allres = []
    for n in names:
        print(f"\n=== scenario: {n} (threads={a.threads}, asr={a.asr_mode}, headless replay) ===")
        r = run_scenario(n, threads=a.threads, tts=not a.no_tts, asr_mode=a.asr_mode, backend=a.backend,
                         orchestrator=a.orchestrator)
        q = f", Qwen server peak RSS {r['qwen_server_peak_rss_mb']} MB" if r.get("qwen_server_peak_rss_mb") else ""
        print(f"=> {n} [{a.backend}]: {r['n_passed']}/{r['n_turns']} turns passed, peak RSS {r['peak_rss_mb']} MB{q}")
        allres.append(r)
    root = REPO_ROOT / "outputs" / "demo"
    if a.orchestrator != "rules":
        root = root / a.orchestrator
    out = root / ("summary.json" if a.backend == "baseline" else f"summary_{a.backend}.json")
    out.write_text(json.dumps([{k: v for k, v in r.items() if k != "turns"} for r in allres], indent=1))
    return 0 if all(r["passed"] for r in allres) else 1


def cmd_ask(a):
    """One headless query against a database (used e.g. to prove persistence across processes)."""
    if a.offline:
        _block_network()
    from b_recall.agent.orchestrator import Orchestrator
    from b_recall.vision.camera import ReplayCamera

    cam = ReplayCamera(a.frames or [])
    settings = load_settings({"perception": {"mode": a.backend}, "agent": {"intent_parser": a.orchestrator}})
    settings.set("photos.use_vlm", a.photo_vlm)
    if a.detector:
        settings.set("detector.type", a.detector)
    if a.detector_conf is not None:
        settings.set("detector.conf_threshold", a.detector_conf)
    o = Orchestrator(settings, a.db, cam, threads=a.threads, tts=not a.no_tts, asr_mode=a.asr_mode,
                     out_dir=Path(a.out) if a.out else None)
    tr = o.handle_audio(a.wav) if a.wav else o.handle_text(a.text, speak=not a.no_tts)
    print(json.dumps({"transcript": tr.transcript, "intent": tr.intent, "response": tr.response,
                      "models_invoked": tr.models_invoked, "camera_activated": tr.camera_activated,
                      "intent_route": tr.extra["intent_route"], "compute_ms": round(tr.compute_ms, 1)}, indent=1))
    o.close()
    return 0


def cmd_live(a):
    from b_recall.live import run_live

    if a.offline:
        _block_network()
    return run_live(camera_index=a.camera, push_to_talk=a.push_to_talk, threads=a.threads, db=a.db,
                    backend=a.backend, orchestrator=a.orchestrator, asr_mode=a.asr_mode,
                    voice=a.voice, wake=a.wake, no_tts=a.no_tts, headless=a.headless,
                    vad_threshold=a.vad_threshold, warmup=a.warmup, photo_vlm=a.photo_vlm,
                    gui=a.gui, preview_file=a.preview_file, pipeline=a.pipeline,
                    detector=a.detector, detector_conf=a.detector_conf)


def cmd_benchmark(a):
    from b_recall.benchmarks.run import run_benchmarks

    return run_benchmarks(device=a.device, threads=a.threads, warmup=a.warmup, runs=a.runs,
                          e2e_runs=a.e2e_runs, only=a.only)


def cmd_calibrate(a):
    from b_recall.benchmarks.calibrate import calibrate

    return calibrate(threads=a.threads, encoder=a.encoder)


def cmd_evaluate(a):
    from b_recall.benchmarks.evaluate import evaluate

    return evaluate(threads=a.threads, only=a.only, encoder=a.encoder)


def cmd_compare(a):
    if a.offline:
        _block_network()
    from b_recall.benchmarks.qwen_compare import run_compare

    return run_compare(a)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="b_recall", description="B Recall offline visual memory agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    def detector_options(p):
        from b_recall.vision.detector import DETECTORS
        p.add_argument("--detector", choices=sorted(DETECTORS), help="override detector.type for object tools")
        p.add_argument("--detector-conf", type=float, help="override the detector score threshold (YOLOX-S 0.35, others 0.25)")

    def routing(p):
        p.add_argument("--orchestrator", default="rules", choices=["rules", "qwen35", "rules-qwen35"],
                       help="local text router, independent of --backend (perception)")
        p.add_argument("--asr-mode", default="restricted", choices=["restricted", "unrestricted"])
        p.add_argument("--backend", default="baseline", choices=["baseline", "qwen", "hybrid", "lfm", "lfm-hybrid", "lfm-router"])
    p = sub.add_parser("setup"); p.add_argument("--models-only", action="store_true"); p.add_argument("--optional", action="store_true", help="also download TinyCLIP source + FunctionGemma GGUF"); p.add_argument("--no-samples", action="store_true")
    p.add_argument("--backend", default="baseline", choices=["baseline", "qwen", "all", "router", "photo-qa", "yolox", "yolov8n"],
                   help="yolox fetches Nano, Tiny and S. router fetches Qwen3.5-0.8B only. qwen/all fetch Qwen3-VL and build llama.cpp b13401")
    p.set_defaults(fn=cmd_setup)
    p = sub.add_parser("doctor"); p.add_argument("--backend", default="baseline", choices=["baseline", "qwen", "all"])
    p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("demo")
    p.add_argument("--all", action="store_true"); p.add_argument("--scenario", choices=["parking", "object_memory", "price_comparison"])
    p.add_argument("--headless", action="store_true", default=True); p.add_argument("--offline", action="store_true")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--no-tts", action="store_true")
    routing(p)
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("ask"); p.add_argument("--text"); p.add_argument("--wav"); p.add_argument("--frames", nargs="*")
    p.add_argument("--db", required=True); p.add_argument("--threads", type=int, default=4); p.add_argument("--no-tts", action="store_true")
    p.add_argument("--offline", action="store_true"); p.add_argument("--out")
    routing(p)
    detector_options(p)
    p.add_argument("--photo-vlm", action="store_true")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("live"); p.add_argument("--camera", type=int, default=0)
    routing(p)
    detector_options(p)
    audio = p.add_mutually_exclusive_group()
    audio.add_argument("--push-to-talk", action="store_true", help="Enter to start and stop recording")
    audio.add_argument("--voice", action="store_true", help="hands-free speech endpointing, requires wake prefix")
    p.add_argument("--wake", default="hey recall", help="spoken prefix for each hands-free turn")
    p.add_argument("--vad-threshold", type=float, default=0.012, help="RMS speech threshold for --voice")
    p.add_argument("--warmup", action="store_true", help="preload selected models before the first turn")
    p.add_argument("--offline", action="store_true")
    view = p.add_mutually_exclusive_group()
    view.add_argument("--headless", action="store_true", help="terminal only, camera on demand")
    view.add_argument("--gui", action="store_true", help="continuous camera preview with live captions and controls")
    p.add_argument("--preview-file", type=Path, help="feed a local still or looping video to --gui instead of a webcam")
    p.add_argument("--pipeline", choices=("generic", "lightweight"),
                   help="Qwen3.5 visual questions or detector first with selective Qwen3.5")
    p.add_argument("--no-tts", action="store_true")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--db", default=None)
    p.add_argument("--photo-vlm", action="store_true")
    p.set_defaults(fn=cmd_live)
    p = sub.add_parser("benchmark"); p.add_argument("--device", default="cpu", choices=["cpu"])
    p.add_argument("--threads", type=int, default=1); p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--runs", type=int, default=100); p.add_argument("--e2e-runs", type=int, default=30)
    p.add_argument("--only", nargs="*", default=None)
    p.set_defaults(fn=cmd_benchmark)
    p = sub.add_parser("calibrate"); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--encoder", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "tinyclip"]); p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("evaluate"); p.add_argument("--threads", type=int, default=4); p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--encoder", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "tinyclip"])
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("compare", help="baseline vs qwen vs hybrid: accuracy, state transitions, timing (resumable)")
    p.add_argument("--backends", default="baseline,qwen,hybrid"); p.add_argument("--device", default="cpu", choices=["cpu"])
    p.add_argument("--threads", default="1,4"); p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--runs", type=int, default=100); p.add_argument("--workflow-runs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--offline", action="store_true")
    p.add_argument("--run-id", default=None, help="reuse to resume / extend an existing run")
    p.add_argument("--report-only", action="store_true", help="rebuild report.md + trials.csv from the JSONL files")
    p.add_argument("--phases", default=None, help="comma list of accuracy,transitions,workflow,standalone")
    p.add_argument("--qwen-runs-t4", type=int, default=None, help="cap timed Qwen calls per prompt at 4 threads (default: --runs)")
    p.add_argument("--qwen-runs-t1", type=int, default=None, help="cap timed Qwen calls per prompt at 1 thread (default: --runs)")
    p.add_argument("--qwen-warmup", type=int, default=None, help="Qwen warmup calls (default: --warmup)")
    p.add_argument("--qwen-workflow-runs", type=int, default=None, help="qwen/hybrid replays per story at max threads")
    p.add_argument("--qwen-workflow-runs-t1", type=int, default=None, help="qwen/hybrid replays per story at 1 thread")
    p.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    if a.cmd in ("live", "ask") and a.detector_conf is not None and not 0 < a.detector_conf <= 1:
        ap.error("--detector-conf must be greater than 0 and no more than 1")
    if a.cmd == "live":
        if a.preview_file and not a.gui:
            ap.error("--preview-file requires --gui")
        if a.pipeline and a.backend != "baseline":
            ap.error("--pipeline uses the baseline tools and Qwen3.5. Omit the legacy --backend selection.")
        try:
            return int(a.fn(a) or 0)
        except (RuntimeError, OSError, ValueError) as exc:
            ap.exit(1, f"Live session failed. {exc}\n")
    return int(a.fn(a) or 0)
