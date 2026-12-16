import cv2
import numpy as np
import pytest

from b_recall.agent.tools import ModelHub
from b_recall.audio.audio_capture import load_wav
from b_recall.config import load_settings
from b_recall.utils.profiler import Profiler
from conftest import GT, REPO, needs_models, parking_frames, story_paths

pytestmark = [pytest.mark.real_model, needs_models]


@pytest.fixture(scope="module")
def hub():
    return ModelHub(load_settings(), 4, Profiler())


def test_detector_finds_objects(hub):
    img = cv2.imread(str(story_paths("scan_shelf")[0]))
    dets = hub.get("detector").detect(img)
    assert len(dets) >= 1


def test_embedder_unit_norm(hub):
    img = cv2.imread(str(story_paths("register")[0]))
    v = hub.get("embedder").embed(img)
    assert v.shape == (1024,) and abs(float(np.linalg.norm(v)) - 1.0) < 1e-3


def test_ocr_reads_parking_sign(hub):
    img = cv2.imread(str(parking_frames("p01_b2_c_047/normal")[0]))
    text = " ".join(l.text for l in hub.get("ocr").run(img)).upper()
    assert "047" in text or "47" in text


def test_asr_restricted_story():
    from b_recall.agent.orchestrator import Orchestrator
    o = Orchestrator(load_settings(), ":memory:", None, tts=False)
    a, sr = load_wav(REPO / GT["audio_story"]["recall_parking"]["path"])
    r = o.asr.transcribe(a, sr, "restricted")
    assert "park" in r.text
    o.close()


def test_tts_produces_audio(tmp_path):
    from b_recall.agent.orchestrator import Orchestrator
    o = Orchestrator(load_settings(), tmp_path / "t.db", None, tts=True)
    x, sr = o.tts.audio_array("You parked on level two.")
    assert sr > 0 and len(x) > sr * 0.5 and float(np.abs(x).max()) > 0.01
    o.close()
