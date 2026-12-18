"""Offline desktop agent. One worker owns SQLite and the models. HighGUI runs on the main thread."""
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


def _visual(vis):
    if not vis.get("frames"):
        return np.zeros((720, 900, 3), np.uint8)
    frame = vis["frames"][0]
    if vis["kind"] == "ocr":
        image = annotate(frame[0], ocr_lines=frame[1])
    else:
        image = annotate(frame[0], detections=frame[1], target_box=frame[2], matches=vis.get("results"))
    height, width = image.shape[:2]
    return cv2.resize(image, (max(1, round(width * 720 / height)), 720))


def strip_wake(text, wake):
    """A wake prefix is required even for confirmation. No ambient 'yes' can stand alone."""
    words, prefix = text.lower().split(), wake.lower().split()
    if not prefix or words[:len(prefix)] != prefix:
        return ""
    return " ".join(words[len(prefix):])


def _listen(o, terminal, stopped, voice, wake, threshold, partial):
    asr = o.asr  # load the speech model before inviting the user to speak
    if not voice:
        print("[mic] Enter to start, Enter again to finish, q to exit", flush=True)
        terminal.next()
    else:
        print(f"[mic] Say '{wake}' before each command, including yes or no", flush=True)

    def stop():
        return stopped.is_set() or (not voice and terminal.next(False) is not None)

    if asr.mode == "restricted":
        names = [r["name"] for r in o.repo.list_objects()]
        from b_recall.agent.intent_parser import grammar_phrases
        asr.vocabulary = sorted(set(grammar_phrases() + names + [wake]))
    with closing(microphone_blocks(stop)) as blocks:
        result, last_voice = asr.stream(utterance(blocks, hands_free=voice, threshold=threshold),
                                          partial=None if voice else partial)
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
             no_tts=False, headless=False, vad_threshold=0.012, warmup=False, photo_vlm=False):
    if not 0 < vad_threshold < 1 or (voice and not wake.strip()):
        raise ValueError("Set a non-empty wake prefix and a VAD threshold between 0 and 1")
    s = load_settings({"agent": {"live": True, "intent_parser": orchestrator}, "perception": {"mode": backend}})
    s.set("photos.use_vlm", photo_vlm)
    s.set("agent.confirmation_timeout_s", s.get("agent.live_confirmation_timeout_s"))
    show = not headless and _display_available()
    stopped, frames, errors = threading.Event(), queue.Queue(maxsize=1), []
    proc = psutil.Process()
    proc.cpu_percent()

    def display(**info):
        if show:
            vis = info.pop("vis", {})
            img = hud(_visual(vis), dict(info, title="B Recall   /   Live", backend=f"{backend} + {orchestrator}",
                                         cpu=proc.cpu_percent(), rss=proc.memory_info().rss / 2**20))
            try:
                frames.get_nowait()
            except queue.Empty:
                pass
            frames.put_nowait(img)

    def session():
        cam = OpenCVCamera(camera_index)
        with closing(Orchestrator(s, db, cam, threads=threads, tts=not no_tts, asr_mode=asr_mode)) as o:
            mic = push_to_talk or voice
            speaker = not no_tts and o.tts.available
            if not no_tts and not speaker:
                print("[speaker] Piper unavailable. Text output enabled.")
            if warmup:
                _warmup(o)
            terminal = None if voice else Terminal(stopped)
            print("[live] Camera opens on demand. Ctrl+C to exit. Only confirmed photos are stored. No audio or transcript logs.", flush=True)
            display(state="Ready")
            while not stopped.is_set():
                if mic:
                    try:
                        turn = _listen(o, terminal, stopped, voice, wake, vad_threshold,
                                       lambda t: display(transcript=t, state="Listening"))
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        print(f"[mic] {exc}. Switching to typed input.", flush=True)
                        mic = False
                        terminal = terminal or Terminal(stopped)
                        continue
                    if turn is None:
                        continue
                    text, start, asr = turn
                else:
                    print("you> ", end="", flush=True)
                    text = terminal.next()
                    if not text:
                        continue
                    start, asr = time.perf_counter_ns(), None
                display(transcript=text, state="Processing")
                tr = o.handle_text(text, t_start_ns=start, asr_info=asr, speak=False)
                print(f"B Recall> {tr.response}\n  {tr.intent} [{tr.extra['intent_route']}] "
                      f"response {tr.total_ms:.0f} ms", flush=True)
                info = dict(transcript=text, state=tr.state["state"], models=tr.models_invoked, intent=tr.intent,
                            stages=tr.stages_ms, similarity=tr.extra.get("score", "-"), response=tr.response,
                            memory=tr.state["pending"] or "-", vis=o.tools.last_visual,
                            latency_label="To response", e2e=tr.total_ms)
                display(**info)
                if speaker:
                    try:
                        first = speak_live(o.tts, tr.response)
                        if first is not None:
                            delay = (first - start) / 1e6
                            print(f"  first speaker write {delay:.0f} ms", flush=True)
                            display(**dict(info, latency_label="To speaker write", e2e=delay))
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        print(f"[speaker] {exc}. Text output enabled.")
                        speaker = False
                o.fsm.prompt_finished()
                o.tools.last_visual = {}
                cam.last_frame = None
                del info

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
        thread.join()
        if show:
            cv2.destroyAllWindows()
    if errors:
        raise errors[0]
    return 0
