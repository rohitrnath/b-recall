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

    for r in run_setup(with_datasets=not a.models_only):
        print(f"  {r['name']}: {r['status']}")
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
    """Make any socket connection attempt fail (offline guarantee for inference)."""
    def guard(*args, **kw):
        raise OSError("network disabled by --offline")

    socket.socket.connect = guard          # type: ignore[assignment]
    socket.create_connection = guard       # type: ignore[assignment]


def cmd_doctor(a):
    import importlib

    s = load_settings()
    ok = True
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
        r = run_scenario(n, threads=a.threads, tts=not a.no_tts, asr_mode=a.asr_mode)
        print(f"=> {n}: {r['n_passed']}/{r['n_turns']} turns passed, peak RSS {r['peak_rss_mb']} MB")
        allres.append(r)
    out = REPO_ROOT / "outputs" / "demo" / "summary.json"
    out.write_text(json.dumps([{k: v for k, v in r.items() if k != "turns"} for r in allres], indent=1))
    return 0 if all(r["passed"] for r in allres) else 1


def cmd_ask(a):
    """One headless query against a database (used e.g. to prove persistence across processes)."""
    if a.offline:
        _block_network()
    from b_recall.agent.orchestrator import Orchestrator
    from b_recall.vision.camera import ReplayCamera

    cam = ReplayCamera(a.frames or [])
    o = Orchestrator(load_settings(), a.db, cam, threads=a.threads, tts=not a.no_tts,
                     out_dir=Path(a.out) if a.out else None)
    tr = o.handle_audio(a.wav) if a.wav else o.handle_text(a.text, speak=not a.no_tts)
    print(json.dumps({"transcript": tr.transcript, "intent": tr.intent, "response": tr.response,
                      "models_invoked": tr.models_invoked, "camera_activated": tr.camera_activated,
                      "compute_ms": round(tr.compute_ms, 1)}, indent=1))
    o.close()
    return 0


def cmd_live(a):
    from b_recall.live import run_live

    return run_live(camera_index=a.camera, push_to_talk=a.push_to_talk, threads=a.threads, db=a.db)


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="b_recall", description="B Recall offline visual memory agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("setup"); p.add_argument("--models-only", action="store_true"); p.add_argument("--optional", action="store_true", help="also download TinyCLIP source + FunctionGemma GGUF"); p.add_argument("--no-samples", action="store_true")
    p.set_defaults(fn=cmd_setup)
    p = sub.add_parser("doctor"); p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("demo")
    p.add_argument("--all", action="store_true"); p.add_argument("--scenario", choices=["parking", "object_memory", "price_comparison"])
    p.add_argument("--headless", action="store_true", default=True); p.add_argument("--offline", action="store_true")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--no-tts", action="store_true")
    p.add_argument("--asr-mode", default="restricted", choices=["restricted", "unrestricted"])
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("ask"); p.add_argument("--text"); p.add_argument("--wav"); p.add_argument("--frames", nargs="*")
    p.add_argument("--db", required=True); p.add_argument("--threads", type=int, default=4); p.add_argument("--no-tts", action="store_true")
    p.add_argument("--offline", action="store_true"); p.add_argument("--out")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("live"); p.add_argument("--camera", type=int, default=0); p.add_argument("--push-to-talk", action="store_true")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--db", default=None)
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
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)
