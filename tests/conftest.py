import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from b_recall.agent.orchestrator import Orchestrator  # noqa: E402
from b_recall.agent.state_machine import SimClock  # noqa: E402
from b_recall.config import load_settings  # noqa: E402
from b_recall.vision.camera import ReplayCamera  # noqa: E402

GT = json.loads((REPO / "samples" / "ground_truth.json").read_text())
MODELS_PRESENT = (REPO / "models").exists() and any((REPO / "models").rglob("*.onnx"))
needs_models = pytest.mark.skipif(not MODELS_PRESENT, reason="model weights missing: run python -m b_recall setup")


def parking_frames(pid):
    e = {x["id"]: x for x in GT["parking"]}[pid]
    return [REPO / p for p in e["frames"]]


def product_frames(pid):
    e = {x["id"]: x for x in GT["products"]}[pid]
    return [REPO / p for p in e["frames"]]


def story_paths(key):
    v = GT["objects"]["story"][key]
    return [REPO / v] if isinstance(v, str) else [REPO / x for x in v]


class Agent:
    """Orchestrator + replay camera + simulated clock (no TTS, to keep tests fast)."""

    def __init__(self, db, overrides=None):
        self.clock = SimClock(1_800_000_000.0)
        self.cam = ReplayCamera([], clock=self.clock)
        self.o = Orchestrator(load_settings(overrides), db, self.cam, self.clock, threads=4, tts=False)

    def say(self, text, frames=None, advance=1.0):
        self.clock.advance(advance)
        self.cam.set_view(frames or [])
        return self.o.handle_text(text, speak=False)

    @property
    def repo(self):
        return self.o.repo

    def close(self):
        self.o.close()


@pytest.fixture
def agent(tmp_path):
    a = Agent(tmp_path / "test.db")
    yield a
    a.close()
