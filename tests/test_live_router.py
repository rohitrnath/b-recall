import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from b_recall.agent.intent_parser import parse
from b_recall.agent.qwen_router import QwenRouter
from b_recall.audio.audio_capture import MicGate, utterance
from b_recall.audio.speech_recognition import VoskASR
from b_recall.audio.speech_synthesis import speak_live
from b_recall.live import strip_wake
from b_recall.vision.camera import Frame, OpenCVCamera
from conftest import Agent, REPO, needs_models


def test_command_slots():
    assert parse("Remember this as my work bottle on my desk.").entities == {
        "object": "work bottle", "location": "on your desk"}
    assert parse("Compare this price").name == "compare_product_price"
    assert parse("Have you seen this before?").entities == {}
    assert parse("What did I ask you to remember?").name == "list_memories"


@pytest.mark.parametrize("text", ["yes no", "okay but stop", "YES, cancel", "yes [unk]", "ok maybe", "yes don't"])
def test_no_accidental_confirmation(agent, text):
    calls = []
    agent.o.fsm.set_pending("test", {}, lambda: calls.append(True))
    agent.say(text)
    agent.say("yes")
    assert calls == []


def test_new_prompt_budget(agent):
    calls = []
    agent.o.fsm.set_pending("test", {}, lambda: calls.append(True))
    agent.clock.advance(20)
    agent.o.fsm.prompt_finished()
    assert agent.say("yes").extra["outcome"] == "confirmed"
    assert calls == [True]


@pytest.mark.parametrize("text", ["yes", "no", "stop", "forget my mug", "clear my parking", "yes [unk]"])
def test_router_authority(text, monkeypatch):
    q = QwenRouter(False)
    monkeypatch.setattr(q, "classify", lambda _: pytest.fail("router must not handle authorization"))
    assert q.parse(text).name == parse(text).name


def test_router_fallback(monkeypatch):
    q = QwenRouter()
    calls = []
    monkeypatch.setattr(q, "classify", lambda text: calls.append(text) or "recall_object")
    assert q.parse("where did I park").name == "recall_parking"
    assert not calls
    assert q.parse("please track down my phone").entities == {"object": "phone"}
    assert q.parse("sing me a song").name == "unknown"
    monkeypatch.setattr(q, "classify", lambda _: "register_object")
    assert q.parse("call my mother").name == "unknown"
    monkeypatch.setattr(q, "classify", lambda _: (_ for _ in ()).throw(TimeoutError()))
    assert q.parse("what's outside").rule.endswith("unavailable")


@pytest.mark.parametrize("answer", ["confirm", "clear_parking", "D yes", None, [], ""])
def test_untrusted_outputs(monkeypatch, answer):
    class Conn:
        def __init__(self, address, port, **kw):
            assert address == "127.0.0.1"
        def request(self, *args, **kw):
            pass
        def getresponse(self):
            body = {"model": "qwen35-router", "choices": [{"message": {"content": answer}}]}
            return SimpleNamespace(status=200, read=lambda limit: json.dumps(body).encode())
        def close(self):
            pass
    monkeypatch.setattr("http.client.HTTPConnection", Conn)
    it = QwenRouter(False).parse("where is my mug")
    assert it.name == "recall_object" and it.rule.endswith("unavailable")


@pytest.mark.parametrize("backend", ["baseline", "qwen", "hybrid", "lfm", "lfm-router"])
def test_no_camera(tmp_path, backend):
    a = Agent(tmp_path / "t.db", {"perception": {"mode": backend}})
    try:
        for text in ("remember my wallet", "remember this price", "remember where I parked"):
            assert a.say(text).extra["clarification_reason"] == "no_frames"
            assert a.o.fsm.pending is None
        assert a.say("remember my wallet", [tmp_path / "missing.jpg"]).extra["clarification"]
    finally:
        a.close()


def test_live_rejects_unusable(tmp_path, monkeypatch):
    a = Agent(tmp_path / "t.db", {"agent": {"live": True}})
    try:
        for age, why in [(4, "stale_frames"), (0, "poor_quality")]:
            frame = Frame(np.zeros((64, 64, 3), np.uint8), a.clock() - age, "fake")
            monkeypatch.setattr(a.cam, "capture", lambda n: [frame])
            r = a.say("remember my wallet", advance=0)
            assert r.extra["clarification_reason"] == why and not r.models_invoked
            assert a.o.fsm.pending is None
    finally:
        a.close()


def test_multiple_aliases(agent):
    for name in ("office mug", "coffee mug"):
        agent.repo.register_object(name, "mug", [], [], None, 1, 2, 1.0)
    assert agent.say("forget my mug").extra["clarification_reason"] == "ambiguous_name"
    assert agent.o.fsm.pending is None
    assert agent.say("forget my office mug").state["pending"] == "forget_memory"


def test_wake_and_endpoint():
    assert strip_wake("yes", "hey recall") == ""
    assert strip_wake("hey recall yes", "hey recall") == "yes"
    assert strip_wake("hey recalling yes", "hey recall") == ""
    data = np.zeros(640, np.float32)
    blocks = [(data + v, i) for i, v in enumerate([0]*15 + [0.1]*6 + [0]*20)]
    out = list(utterance(blocks, hands_free=True))
    assert out[0][1] == 11 and out[-1][1] == 34
    assert not list(utterance(blocks[:15], hands_free=True))
    with pytest.raises(RuntimeError, match="limit"):
        list(utterance(blocks, max_s=0.1))


def test_stream_preserves_endpoints_and_unknown(monkeypatch):
    asr = VoskASR.__new__(VoskASR)
    asr.sr, asr.mode = 16000, "restricted"
    rec = SimpleNamespace(AcceptWaveform=lambda b: True, Result=lambda: '{"text":"yes"}',
                          FinalResult=lambda: '{"text":"[unk] cancel"}')
    monkeypatch.setattr(asr, "_recognizer", lambda mode: rec)
    result, _ = asr.stream([(np.zeros(640), time.perf_counter_ns(), True)])
    assert result.text == "yes [unk] cancel" and parse(result.text).name == "cancel"


def test_camera_timeout_and_recovery(monkeypatch):
    import threading
    slow = threading.Event()
    released = threading.Event()
    class Camera:
        def __init__(self, index):
            pass
        def isOpened(self):
            return True
        def set(self, *a):
            pass
        def read(self):
            slow.wait(2)
            return True, np.ones((32, 32, 3), np.uint8)
        def release(self):
            released.set()
    monkeypatch.setattr("cv2.VideoCapture", Camera)
    cam = OpenCVCamera(timeout_s=0.03)
    assert cam.capture() == [] and cam.capture() == []
    slow.set()
    assert released.wait(2)
    assert cam._busy.acquire(timeout=1)
    cam._busy.release()
    cam.timeout_s = 1
    assert len(cam.capture()) == 1
    cam.close()
    assert cam.last_frame is None


def test_speaker_gate_and_cleanup(monkeypatch):
    class AudioError(Exception):
        pass
    events = []
    class Output:
        def __init__(self, **kw):
            pass
        def start(self):
            events.append("start")
        def write(self, data):
            assert MicGate.muted.is_set()
            events.append("pcm")
            raise AudioError("disconnected")
        def stop(self):
            events.append("stop")
        def close(self):
            events.append("close")
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawOutputStream=Output, PortAudioError=AudioError))
    tts = SimpleNamespace(synthesize=lambda text, out, on_pcm: on_pcm(b"00", 22050))
    with pytest.raises(RuntimeError, match="disconnected"):
        speak_live(tts, "sample")
    assert events == ["start", "pcm", "stop", "close"] and not MicGate.muted.is_set()


@needs_models
def test_real_mug_no_unconfirmed_live_history(tmp_path):
    a = Agent(tmp_path / "t.db", {"agent": {"live": True}})
    root = REPO / "samples/objects/real"
    try:
        a.say("remember my mug on the desk", [root / "mug_A_view1.jpg"])
        a.say("yes")
        oid = a.repo.find_object("mug")["id"]
        assert a.say("is this my mug", [root / "mug_A_view2.jpg"]).extra["decision"] == "match"
        a.say("scan the shelf", [root / "mug_A_view1.jpg"])
        a.say("no")
        assert len(a.repo.observation_history(oid)) == 1
        assert "desk" in a.say("where is my mug").response
        assert not a.o.tools.last_visual
    finally:
        a.close()
