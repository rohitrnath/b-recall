"""Offline desktop agent. One worker owns SQLite and the models. The display runs on the main thread."""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
from contextlib import closing

import cv2
import numpy as np
import psutil

from b_recall.agent.orchestrator import Orchestrator
from b_recall.audio.audio_capture import microphone_blocks, utterance
from b_recall.audio.speech_synthesis import speak_live
from b_recall.config import load_settings
from b_recall.ui.overlay import annotate, hud
from b_recall.vision.camera import OpenCVCamera


class Terminal:
    """Single reader across all turns. No outstanding input() after a recording times out."""
    def __init__(self, stopped):
        self.lines = queue.Queue(maxsize=8)
        self.stopped = stopped
        threading.Thread(target=self.read, daemon=True, name="terminal").start()

    def read(self):
        while not self.stopped.is_set():
            try:
                line = input()
            except (EOFError, OSError):
                self.lines.put(None)
                return
            self.lines.put(line.strip())

    def next(self, block=True):
        while not self.stopped.is_set():
            try:
                line = self.lines.get(timeout=0.1 if block else 0)
            except queue.Empty:
                if block:
                    continue
                return None
            if line is None or line.lower() in ("quit", "exit", "q"):
                raise EOFError
            return line
        raise EOFError


def _display_available():
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
            or os.name == "nt" or sys.platform == "darwin"):
        return False
    try:
        cv2.namedWindow("B Recall", cv2.WINDOW_NORMAL)
        return True
    except cv2.error:
        return False


def _visual(vis, target_height=720):
    if not vis.get("frames"):
        return np.zeros((720, 900, 3), np.uint8)
    frame = vis["frames"][0]
    if vis["kind"] == "ocr":
        image = annotate(frame[0], ocr_lines=frame[1])
    else:
        image = annotate(frame[0], detections=frame[1], target_box=frame[2], matches=vis.get("results"))
    height, width = image.shape[:2]
    return cv2.resize(image, (max(1, round(width * target_height / height)), target_height))


def strip_wake(text, wake):
    """A wake prefix is required even for confirmation. No ambient 'yes' can stand alone."""
    words, prefix = text.lower().split(), wake.lower().split()
    if not prefix or words[:len(prefix)] != prefix:
        return ""
    return " ".join(words[len(prefix):])


def _listen(o, terminal, stopped, voice, wake, threshold, partial, window=None):
    asr = o.asr  # load the speech model before inviting the user to speak
    if window:
        if not voice:
            window.post(state="Listening", recording=True)
    elif not voice:
        print("[mic] Enter to start, Enter again to finish, q to exit", flush=True)
        terminal.next()
    else:
        print(f"[mic] Say '{wake}' before each command, including yes or no", flush=True)

    def stop():
        if window:
            return stopped.is_set() or (not voice and window.end_recording.is_set())
        return stopped.is_set() or (not voice and terminal.next(False) is not None)

    if asr.mode == "restricted":
        names = [r["name"] for r in o.repo.list_objects()]
        from b_recall.agent.intent_parser import grammar_phrases
        phrases = grammar_phrases() + names + [wake]
        if window or o.s.get("photos.pipeline"):
            from b_recall.agent.photo_intent import VIEW_SPOKEN
            phrases.extend(VIEW_SPOKEN)
        asr.vocabulary = sorted(set(phrases))

    def on_partial(text):
        partial(strip_wake(text, wake) if voice else text)

    with closing(microphone_blocks(stop)) as blocks:
        result, last_voice = asr.stream(
            utterance(blocks, hands_free=voice, threshold=threshold),
            partial=on_partial if window or not voice else None,
        )
    if not result or stopped.is_set():
        return None
    text = strip_wake(result.text, wake) if voice else result.text
    if not text:
        return None
    return text, last_voice, result.__dict__


def _warmup(o):
    if "qwen35" in o.s.get("agent.intent_parser"):
        import http.client
        from b_recall.agent.qwen_router import QwenRouter
        try:
            QwenRouter(port=o.parser.port, timeout_s=30).classify("warm up")
        except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException):
            print("[router] Qwen unavailable. Using rules on failed requests.")
    if not o.tools.objects_qwen:
        for model in ("detector", "embedder"):
            o.hub.get(model)
    if not o.tools.parking_qwen:
        o.hub.get("ocr")
    o.prof.reset()


def run_live(camera_index=0, push_to_talk=False, threads=4, db=None, *, backend="baseline",
             orchestrator="rules", asr_mode="restricted", voice=False, wake="hey recall",
             no_tts=False, headless=False, vad_threshold=0.012, warmup=False, photo_vlm=False,
             gui=False, preview_file=None, pipeline=None, detector=None, detector_conf=None):
    if (headless and gui) or (preview_file and not gui):
        raise ValueError("Use --gui for file preview and omit --headless")
    if pipeline and (pipeline not in {"generic", "lightweight"} or backend != "baseline"):
        raise ValueError("Use generic or lightweight with the baseline backend")
    if not 0 < vad_threshold < 1 or (voice and not wake.strip()):
        raise ValueError("Set a non-empty wake prefix and a VAD threshold between 0 and 1")
    s = load_settings({"agent": {"live": True, "intent_parser": orchestrator}, "perception": {"mode": backend}})
    s.set("photos.use_vlm", bool(pipeline) or photo_vlm)
    s.set("photos.pipeline", pipeline)
    if detector:
        s.set("detector.type", detector)
    if detector_conf is not None:
        s.set("detector.conf_threshold", detector_conf)
    s.set("agent.confirmation_timeout_s", s.get("agent.live_confirmation_timeout_s"))
    show = not gui and not headless and _display_available()
    stopped, frames, errors = threading.Event(), queue.Queue(maxsize=1), []
    window = preview = None
    if gui:
        from b_recall.ui.live_window import LiveWindow
        from b_recall.vision.preview import PreviewCamera
        preview = PreviewCamera(camera_index, preview_file)
        window = LiveWindow(preview, stopped, pipeline or backend, voice, wake, no_tts)
        preview.start()
    proc = psutil.Process()
    proc.cpu_percent()

    def display(**info):
        if window:
            window.post(**info)
        elif show:
            vis = info.pop("vis", {})
            img = hud(_visual(vis), dict(info, title="B Recall   /   Live", backend=f"{pipeline or backend} + {orchestrator}",
                                         cpu=proc.cpu_percent(), rss=proc.memory_info().rss / 2**20))
            try:
                frames.get_nowait()
            except queue.Empty:
                pass
            frames.put_nowait(img)

    def present(turn, visual, speaker, tts, start):
        """Show the reply before synthesis. Only the legacy HUD needs the full visual twice."""
        detail = ""
        if window:
            models = ", ".join(s.get("detector.type") if m == "detector" else m
                               for m in turn.models_invoked) or "Local tools"
            detail = f"{turn.intent}    /    {models}    /    Answer {turn.total_ms:.0f} ms"
            source = (f"Saved photo #{turn.extra['photo_id']}" if turn.extra.get("source") == "saved_photo"
                      else "Analyzed frame")
            display(transcript=turn.transcript, response=turn.response,
                    state="Preparing audio" if speaker else "Answered",
                    snapshot=_visual(visual, 256) if visual.get("frames") else None, source=source, detail=detail)
        elif show:
            info = dict(transcript=turn.transcript, state=turn.state["state"], models=turn.models_invoked,
                        intent=turn.intent, stages=turn.stages_ms, similarity=turn.extra.get("score", "-"),
                        response=turn.response, memory=turn.state["pending"] or "-", vis=visual,
                        latency_label="To response", e2e=turn.total_ms)
            display(**info)
        if not speaker or stopped.is_set():
            return speaker

        def speaking(first):
            if window:
                display(state="Speaking", detail=detail + f"    /    Audio {(first - start) / 1e6:.0f} ms")

        try:
            first = speak_live(tts, turn.response, on_first=speaking)
            if first is not None:
                delay = (first - start) / 1e6
                print(f"  first speaker write {delay:.0f} ms", flush=True)
                if show:
                    display(**dict(info, latency_label="To speaker write", e2e=delay))
            return True
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"[speaker] {exc}. Text output enabled.")
            if window:
                display(audio_failed=True)
            return False

    def session():
        cam = preview or OpenCVCamera(camera_index)
        with closing(Orchestrator(s, db, cam, threads=threads, tts=not no_tts, asr_mode=asr_mode)) as o:
            mic = push_to_talk or voice
            speaker = not no_tts and o.tts.available
            if not no_tts and not speaker:
                print("[speaker] Piper unavailable. Text output enabled.")
                if window:
                    display(audio_failed=True)
            if warmup:
                display(state="Warming up")
                _warmup(o)
            terminal = None if voice or window else Terminal(stopped)
            source = f"Continuous preview • {cam.source}" if window else "Camera opens on demand"
            print(f"[live] {source}. Only confirmed photos are stored. No audio or transcript logs.", flush=True)
            hint = f'Say "{wake}" before each command' if voice else "Type a command or use the microphone"
            display(state="Ready", ready=True, detail=hint)

            partial_seen = False

            def partial(text):
                nonlocal partial_seen
                if text:
                    partial_seen = True
                    display(transcript=text, response="", state="Listening", snapshot=None, ready=False)

            while not stopped.is_set():
                record = mic
                if window and not (voice and mic):
                    try:
                        text = window.commands.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    record = text is None
                    if record:
                        display(state="Starting mic", ready=False, detail="Press F4 again to finish",
                                transcript="", response="", snapshot=None)
                if record:
                    partial_seen = False
                    try:
                        turn = _listen(o, terminal, stopped, voice, wake, vad_threshold, partial, window)
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        if window and str(exc).startswith(("Recording limit", "Microphone overflow")):
                            display(state="Try again", recording=False, ready=True, detail=str(exc),
                                    transcript="", response="")
                            continue
                        print(f"[mic] {exc}. Switching to typed input.", flush=True)
                        mic = False
                        if window:
                            display(state="Type to ask", recording=False, ready=True, mic_failed=True,
                                    detail=str(exc), transcript="", response="")
                        else:
                            terminal = terminal or Terminal(stopped)
                        continue
                    if turn is None:
                        if window and (not voice or partial_seen):
                            display(state="Try again", recording=False, ready=True, transcript="", response="",
                                    detail=hint if voice else "No speech recognized. Try again or type a command.")
                        continue
                    text, start, asr = turn
                else:
                    if not window:
                        print("you> ", end="", flush=True)
                        text = terminal.next()
                        if not text:
                            continue
                    start, asr = time.perf_counter_ns(), None
                display(transcript=text, state="Processing", ready=False, recording=False, response="",
                        snapshot=None, detail="Running locally…")
                tr = o.handle_text(text, t_start_ns=start, asr_info=asr, speak=False)
                print(f"B Recall> {tr.response}\n  {tr.intent} [{tr.extra['intent_route']}] "
                      f"response {tr.total_ms:.0f} ms", flush=True)
                speaker = present(tr, o.tools.last_visual, speaker, o.tts if speaker else None, start)
                o.fsm.prompt_finished()
                if window:
                    display(state="Awaiting confirmation" if tr.state["pending"] else "Ready", ready=True,
                            confirm_s=s.get("agent.confirmation_timeout_s") if tr.state["pending"] else 0)
                o.tools.last_visual = {}
                cam.last_frame = None

    def worker():
        try:
            session()
        except (EOFError, KeyboardInterrupt):
            pass
        except Exception as exc:
            errors.append(exc)
        finally:
            stopped.set()

    thread = threading.Thread(target=worker, name="live-agent")
    thread.start()
    try:
        if window:
            window.run()
        while not stopped.wait(0.03):
            if show:
                try:
                    cv2.imshow("B Recall", frames.get_nowait())
                except queue.Empty:
                    pass
                if cv2.waitKey(1) & 0xff in (27, ord("q")) or cv2.getWindowProperty("B Recall", cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        stopped.set()
        if preview:
            preview.close()
        thread.join()
        if show:
            cv2.destroyAllWindows()
    if errors:
        raise errors[0]
    return 0
