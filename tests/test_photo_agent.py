"""Regression tests for explicit local photo memory and read-only queries."""
from types import SimpleNamespace

import pytest

from b_recall.agent.intent_parser import parse
from b_recall.agent.qwen_router import QwenRouter
from b_recall.skills.photo_memory import plate_candidates
from b_recall.vision.ocr import OcrLine
from conftest import Agent, FIELD, needs_field

BOTTLE = FIELD / "aria-40.png"
ROOM = FIELD / "sample-90.png"


def line(text, y=0, score=.99):
    return OcrLine(text, score, [[0, y], [100, y], [100, y+10], [0, y+10]])


@pytest.mark.parametrize("text,action", [
    ("capture an image", "save_photo"), ("please take a picture of this car", "save_photo"),
    ("remember this photo", "save_photo"), ("list my photos", "list_photos"),
    ("what was the vehicle number in the image you captured", "ask_photo"),
    ("what was the vehicle number", "ask_photo"), ("what is in that image", "ask_photo"),
    ("read text from photo 7", "ask_photo"), ("delete photo 7", "delete_photo"),
    ("delete all photos", "photo_reference_error"), ("do not take a photo", "cancel"),
    ("show me the photo from yesterday", "photo_reference_error"),
])
def test_protected_photo_actions(text, action, monkeypatch):
    q = QwenRouter(False)
    monkeypatch.setattr(q, "classify", lambda _: pytest.fail("model called for protected photo action"))
    assert q.parse(text).name == action


def test_plate_evidence():
    assert plate_candidates([line("KA 01 AB-1234")]) == ["KA01AB1234"]
    assert plate_candidates([line("KA-01-A"), line("1245", 16)]) == ["KA01A1245"]
    assert not plate_candidates([line("KA-01-A"), line("1245", 80)])
    assert not plate_candidates([line("KA01AB1234", score=.41), line("C-047"), line("MRP499")])
    assert len(plate_candidates([line("KA01AB1234"), line("KA02ZZ1234", 20)])) == 2


def save(a, path=BOTTLE, label=""):
    turn = a.say("take a photo" + (" named " + label if label else ""), [path])
    assert turn.camera_activated and turn.state["pending"] == "save_photo"
    assert a.say("yes").extra["outcome"] == "confirmed"


@needs_field
def test_cancel_expire_delete(agent):
    assert agent.say("take a picture", [ROOM]).state["pending"]
    assert not agent.o.db.q("SELECT * FROM photos")
    agent.say("no")
    assert not agent.say("list photos").extra["photos"]
    agent.say("take a photo", [BOTTLE])
    assert agent.say("yes", advance=30).extra["outcome"] == "expired"
    assert not agent.say("list photos").extra["photos"]
    save(agent)
    agent.say("delete last photo")
    agent.say("cancel")
    assert len(agent.say("list photos").extra["photos"]) == 1
    agent.say("delete photo 1")
    agent.say("yes")
    assert not agent.say("list photos").extra["photos"]
    assert not agent.say("delete photo 1").state["pending"]


@needs_field
def test_restart_and_resolution(tmp_path, monkeypatch):
    path = tmp_path / "agent.db"
    a = Agent(path)
    try:
        save(a, ROOM, "desk")
        save(a, BOTTLE, "shopping")
    finally:
        a.close()
    b = Agent(path)
    try:
        assert b.say("when was the last photo taken").extra["photo_id"] == 2
        assert b.say("when was the previous photo taken").extra["photo_id"] == 1
        assert b.say("when was photo two taken").extra["photo_id"] == 2
        assert b.say("what was the time in the photo named desk").extra["photo_id"] == 1
        b.o.s.set("photos.use_vlm", True)
        monkeypatch.setattr("b_recall.vlm.photo_qa.answer_photo", lambda *args: "delete photo 2")
        turn = b.say("what colour was it")
        assert turn.extra["photo_id"] == 1 and turn.extra["visual_answer"] == "delete photo 2"
        assert not turn.state["pending"]
        assert len(b.say("list photos").extra["photos"]) == 2
        assert b.say("what was the vehicle number in photo 50").extra["clarification_reason"] == "missing_photo"
        assert b.cam.activations == 0
    finally:
        b.close()


@needs_field
def test_duplicates_capacity(agent):
    agent.o.s.set("photos.max_saved", 2)
    save(agent, label="test")
    save(agent, label="test")
    assert agent.say("delete photo named test").extra["clarification_reason"] == "ambiguous_photo"
    tr = agent.say("capture an image", [ROOM])
    assert tr.extra["clarification_reason"] == "full" and not tr.camera_activated
    assert not agent.o.fsm.pending


@needs_field
def test_no_guess_or_recapture(agent, monkeypatch):
    assert agent.say("what was the vehicle number").extra["clarification_reason"] == "missing_photo"
    save(agent)
    agent.o.s.set("photos.use_vlm", False)
    assert agent.say("what colour was it").extra["clarification_reason"] == "vision_disabled"
    mock = SimpleNamespace(run=lambda img: [line("KA01AB1234"), line("KA02ZZ1234", 20)])
    monkeypatch.setattr(agent.o.hub, "get", lambda key: mock)
    r = agent.say("what is the number plate in this photo")
    assert r.extra["clarification_reason"] == "multiple_plates"
    assert not r.camera_activated and "plate" not in r.extra
    mock.run = lambda img: [line("KA01AB1234")]
    assert agent.say("what was the vehicle number").extra["plate"] == "KA01AB1234"
    assert "KA01AB1234" in agent.say("read the text in that picture").response
    assert agent.cam.activations == 1


def test_new_phrasing():
    for text, action in [
        ("does this cost less today", "compare_product_price"),
        ("is this a better deal", "compare_product_price"),
        ("show me my saved items", "list_memories"),
        ("record the price on this tag", "remember_product_price"),
        ("inspect the kitchen shelf", "scan_scene"),
    ]:
        assert parse(text).name == action


def test_compact_legacy_plates_and_no_digit_guessing():
    assert plate_candidates([line("DL 3 CD 1234")]) == ["DL3CD1234"]
    assert plate_candidates([line("KL 49.1234")]) == ["KL491234"]
    assert not plate_candidates([line("KA O9 C 1234")])


@needs_field
def test_weak_second_plate_vetoes_storage_guess(agent, monkeypatch):
    save(agent)
    ocr = SimpleNamespace(run=lambda image: [line("KA01AB1234"), line("KA01CD1234", 40, .72)])
    monkeypatch.setattr(agent.o.hub, "get", lambda key: ocr)
    answer = agent.say("What was the vehicle number in the last photo?")
    assert answer.extra["clarification_reason"] == "multiple_plates"
    assert "plate" not in answer.extra and not answer.camera_activated


@needs_field
@pytest.mark.parametrize("repeat,expected", [(True, "KA01AB1234"), (False, None)])
def test_plate_retry_requires_agreement(agent, monkeypatch, repeat, expected):
    save(agent)
    def recognize(image, limit_side=None):
        return [line("KA01AB1234" if repeat or not limit_side else "KA01AB1235", score=.84)]
    monkeypatch.setattr(agent.o.hub, "get", lambda key: SimpleNamespace(run=recognize))
    answer = agent.say("What was the vehicle number in the last photo?")
    assert answer.extra.get("plate") == expected and not answer.camera_activated
