"""Desktop CLI for B Recall."""
import argparse
import importlib
import json
import os
from contextlib import closing
from pathlib import Path

from b_recall.config.settings import load_settings, pipeline_settings
from b_recall.runtime.offline import block_network_except_loopback


def doctor(check_server):
    from b_recall.setup_models import required_models, sha256

    settings = load_settings()
    root = settings.models_dir
    problems = []

    def check(name, valid):
        print(f"[{'ok' if valid else '!!'}] {name}")
        if not valid:
            problems.append(name)

    for mod in ("cv2", "onnxruntime", "ai_edge_litert", "vosk", "piper", "sounddevice",
                "soundfile", "scipy", "psutil", "pyclipper", "PIL", "tkinter"):
        try:
            importlib.import_module(mod)
        except (ImportError, OSError) as exc:
            check(f"{mod} ({exc})", False)
        else:
            check(mod, True)
    for entry in required_models():
        path = root / entry["file"]
        check(entry["name"], path.is_file() and sha256(path) == entry["sha256"])
        if entry.get("extract_to"):
            check("Vosk acoustic model", (root / entry["extract_to"] / "am/final.mdl").is_file())
    server = Path(os.environ.get("LLAMA_SERVER", root / "qwen35/bin/llama-server"))
    check(str(server), server.is_file() and os.access(server, os.X_OK))
    if check_server:
        from b_recall.vlm.photo_qa import vision_ready
        check("Local Qwen3.5 vision endpoint", vision_ready(settings.get("router.port")))
    return int(bool(problems))


def ask(args):
    from b_recall.agent.orchestrator import Orchestrator
    from b_recall.vision.camera import ReplayCamera

    settings = pipeline_settings(args.pipeline, args.orchestrator, args.detector_conf)
    camera = ReplayCamera(args.frames)
    with closing(Orchestrator(settings, args.db, camera, threads=args.threads, tts=bool(args.out),
                              asr_mode=args.asr_mode, out_dir=args.out)) as agent:
        turn = agent.handle_audio(args.wav) if args.wav else agent.handle_text(args.text, speak=bool(args.out))
        print(json.dumps({"pipeline": args.pipeline, "transcript": turn.transcript, "intent": turn.intent,
                          "response": turn.response, "models_invoked": turn.models_invoked,
                          "camera_activated": turn.camera_activated, "intent_route": turn.extra["intent_route"],
                          "compute_ms": round(turn.compute_ms, 1)}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="b_recall", description="B Recall offline visual memory")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help="download and verify all nine runtime files")
    check = sub.add_parser("doctor", help="check desktop dependencies and model checksums")
    check.add_argument("--server", action="store_true", help="also check the running vision endpoint")
    single = sub.add_parser("ask", help="one query using text or a WAV file")
    source = single.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--wav", type=Path)
    single.add_argument("--frames", type=Path, nargs="+")
    single.add_argument("--out", type=Path, help="also synthesize a WAV in this directory")
    live = sub.add_parser("live", help="interactive questions and memory actions")
    for command in (single, live):
        command.add_argument("--pipeline", choices=("lightweight", "generic"), default="lightweight")
        command.add_argument("--orchestrator", choices=("rules", "rules-qwen35", "qwen35"), default="rules")
        command.add_argument("--asr-mode", choices=("restricted", "unrestricted"), default="restricted")
        command.add_argument("--detector-conf", type=float, help="YOLOX-S confidence threshold (default 0.35)")
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--db", type=Path, help="SQLite memory file (default data/user.db)")
        command.add_argument("--offline", action="store_true", help="loopback only (already enabled)")
    live.add_argument("--camera", type=int, default=0)
    audio = live.add_mutually_exclusive_group()
    audio.add_argument("--push-to-talk", action="store_true")
    audio.add_argument("--voice", action="store_true", help="hands-free input with a wake prefix")
    live.add_argument("--wake", default="hey recall")
    live.add_argument("--vad-threshold", type=float, default=.012)
    live.add_argument("--warmup", action="store_true")
    live.add_argument("--no-tts", action="store_true")
    view = live.add_mutually_exclusive_group()
    view.add_argument("--headless", action="store_true")
    view.add_argument("--gui", action="store_true")
    live.add_argument("--preview-file", type=Path, help="use a local still or looping video with --gui")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "setup":
            from b_recall.setup_models import run_setup
            run_setup()
            return 0
        block_network_except_loopback()
        if args.cmd == "doctor":
            return doctor(args.server)
        if args.detector_conf is not None and not 0 < args.detector_conf <= 1:
            parser.error("--detector-conf must be in (0, 1]")
        if args.threads < 1:
            parser.error("--threads must be positive")
        if args.cmd == "ask":
            ask(args)
            return 0
        if args.preview_file and not args.gui:
            parser.error("--preview-file requires --gui")
        from b_recall.live import run_live
        return run_live(camera_index=args.camera, push_to_talk=args.push_to_talk, threads=args.threads,
                        db=args.db, orchestrator=args.orchestrator, asr_mode=args.asr_mode, voice=args.voice,
                        wake=args.wake, no_tts=args.no_tts, headless=args.headless, vad_threshold=args.vad_threshold,
                        warmup=args.warmup, gui=args.gui, preview_file=args.preview_file, pipeline=args.pipeline,
                        detector_conf=args.detector_conf)
    except (RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, f"{args.cmd} failed. {exc}\n")
