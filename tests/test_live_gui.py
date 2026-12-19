"""Desktop preview, voice controls and perception routing with no physical devices."""
import os
import threading
import time
from types import SimpleNamespace

import cv2
import pytest

from b_recall.agent.intent_parser import parse
from b_recall.main import main
from b_recall.vision.preview import PreviewCamera
from conftest import Agent, FIELD, needs_field

BOTTLE = FIELD / "aria-40.png"


@pytest.mark.parametrize("args", [
    ["--gui", "--headless"], ["--preview-file", "example.jpg"],
    ["--pipeline", "unknown"],
])
def test_invalid_preview_flags(args):
    with pytest.raises(SystemExit) as exc:
        main(["live", *args])
    assert exc.value.code == 2


@pytest.mark.parametrize("text, name, kind", [
    ("What do you see?", "ask_view", "objects"),
    ("What you see?", "ask_view", "objects"),
    ("What can you see?", "ask_view", "objects"),
    ("You see", "unknown", None),
    ("Can you describe this scene?", "ask_view", "visual"),
    ("Look now, what is the number plate?", "ask_view", "plate"),
    ("Read this text", "ask_view", "text"),
    ("What colour is this bottle?", "ask_view", "visual"),
    ("What objects are in my last photo?", "ask_photo", "objects"),
    ("What is the vehicle number in that picture?", "ask_photo", "plate"),
    ("Don't look now", "cancel", None),
])
def test_view_intents(text, name, kind):
    intent = parse(text)
    assert (intent.name, intent.entities.get("kind")) == (name, kind)


@pytest.mark.parametrize("pipeline,detected,expected", [
    ("generic", True, ["vision"]), ("lightweight", True, ["detector"]),
    ("lightweight", False, ["detector", "vision"]),
])
@needs_field
def test_selective_perception(tmp_path, monkeypatch, pipeline, detected, expected):
    a = Agent(tmp_path / "test.db", {"agent": {"live": True},
                                     "photos": {"pipeline": pipeline, "use_vlm": True}})
    calls = []

    def detect(image):
        calls.append("detector")
        return [SimpleNamespace(label="bottle")] if detected else []

    def answer(*args):
        calls.append("vision")
        return "green"

    monkeypatch.setattr(a.o.hub, "get", lambda name: SimpleNamespace(detect=detect))
    monkeypatch.setattr("b_recall.vlm.photo_qa.answer_photo", answer)
    try:
        t = a.say("What do you see?", [BOTTLE])
        assert calls == expected and t.camera_activated and t.extra["source"] == "view"
        assert not a.o.db.q("SELECT * FROM photos")
        calls.clear()
        assert "green" in a.say("What color is this bottle?", [BOTTLE]).response
        assert calls == ["vision"]
        assert a.say("Capture an image", [BOTTLE]).state["pending"]
        assert a.say("Yes").extra["outcome"] == "confirmed"
        calls.clear()
        t = a.say("What objects are in the last photo?")
        assert calls == expected and not t.camera_activated and t.extra["photo_id"] == 1
        assert t.extra["source"] == "saved_photo"
        monkeypatch.setattr("b_recall.vlm.photo_qa.answer_photo", lambda *args: None)
        assert a.say("Describe this scene", [BOTTLE]).extra["clarification"]
        calls.clear()
        assert not a.say("Where did I park?").camera_activated
        assert not calls
    finally:
        a.close()


@needs_field
def test_still_preview_is_one_observation():
    cam = PreviewCamera(file=BOTTLE)
    cam.start()
    try:
        assert len(cam.capture(3)) == 1
        seq, frame = cam.latest()
        assert frame is not None and seq >= 1 and cam.activations == 1
    finally:
        cam.close()
    assert cam.latest()[1] is None and not cam.capture()


@needs_field
def test_camera_reconnect_and_shutdown(monkeypatch):
    opens, releases = [], []
    image = cv2.imread(str(BOTTLE))

    class Device:
        def __init__(self, index):
            opens.append(index)

        def isOpened(self):
            return len(opens) > 1

        def set(self, *args):
            pass

        def read(self):
            time.sleep(.01)
            return True, image

        def release(self):
            releases.append(True)

    monkeypatch.setattr(cv2, "VideoCapture", Device)
    cam = PreviewCamera(index=3)
    cam.start()
    try:
        frames = cam.capture(3)
        assert len(frames) == 3 and len({f.captured_at for f in frames}) == 3
        assert opens == [3, 3] and cam.activations == 1
    finally:
        cam.close()
    assert len(releases) == 2 and not cam._thread.is_alive()


def test_camera_shutdown_unblocks_pending_snapshot():
    cam = PreviewCamera(timeout=10)
    t = threading.Thread(target=cam.capture)
    t.start()
    cam.close()
    t.join(.5)
    assert not t.is_alive()


@pytest.mark.skipif(os.getenv("B_RECALL_GUI_TEST") != "1", reason="requires a Tk display or xvfb-run")
@pytest.mark.parametrize("pipeline", ["generic", "lightweight"])
@needs_field
def test_window_during_speech(tmp_path, monkeypatch, pipeline):
    """Exercise real Tk widgets, camera buffering and turn ordering with simulated speech I/O."""
    from b_recall import live
    from b_recall.ui.live_window import LiveWindow

    # Deliberately use a short clip so the test also exercises seeking back to frame zero.
    clip = tmp_path / "demo.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 640))
    assert writer.isOpened()
    image = cv2.resize(cv2.imread(str(BOTTLE)), (320, 640))
    try:
        for frame in (image, cv2.flip(image, 1)):
            writer.write(frame)
    finally:
        writer.release()
    original = LiveWindow.run
    played, frames, seen, errors = [], set(), [], []
    monkeypatch.setattr("b_recall.vlm.photo_qa.answer_photo", lambda *args: "green")
    monkeypatch.setattr(live.Orchestrator, "tts", SimpleNamespace(available=True))

    def speak(tts, text, on_first):
        played.append(text)
        first = time.perf_counter_ns()
        on_first(first)
        time.sleep(.55)
        return first

    def listen(o, terminal, stopped, voice, wake, threshold, partial, window):
        window.post(state="Listening", recording=True)
        partial("what color")
        if not window.end_recording.wait(3):
            raise RuntimeError("Stop button didn't fire")
        return "what color is this bottle", time.perf_counter_ns(), {}

    def run(self):
        def poll():
            try:
                if self.recording and self.data["transcript"] == "what color":
                    seen.append("partial")
                    self.record.invoke()
                if self.data["state"] == "Speaking":
                    assert "green" in self.caption.get("1.0", "end") or len(played) > 1
                    assert self.ask["state"] == "disabled"
                    if len(played) == 1 and self.preview is not None:
                        frames.add(self.last_frame[0])
                if self.ready:
                    if not played:
                        self.record.invoke()
                    elif len(played) == 1:
                        assert self.inset and self.data["response"] == played[0]
                        seen.append("answer")
                        self.entry.insert(0, "Where did I park?")
                        self.submit()
                    else:
                        assert self.inset is None and "parking" in self.data["response"]
                        seen.append("typed")
                        self.close()
                        return
                self.root.after(25, poll)
            except Exception as exc:
                errors.append(exc)
                self.close()

        self.root.after(50, poll)
        self.root.after(8000, self.close)
        original(self)

    monkeypatch.setattr(live, "speak_live", speak)
    monkeypatch.setattr(live, "_listen", listen)
    monkeypatch.setattr(LiveWindow, "run", run)
    live.run_live(gui=True, preview_file=clip, pipeline=pipeline, db=tmp_path / "demo.db")
    assert not errors, errors
    assert seen == ["partial", "answer", "typed"] and len(frames) >= 4
