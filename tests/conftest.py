import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from b_recall.agent.orchestrator import Orchestrator  # noqa: E402
from b_recall.agent.state_machine import SimClock  # noqa: E402
from b_recall.config import load_settings  # noqa: E402
from b_recall.vision.camera import ReplayCamera  # noqa: E402

FIELD = REPO / "outputs/field"
needs_field = pytest.mark.skipif(not (FIELD / "aria-40.png").is_file(),
                                 reason="optional real frames missing, see docs/Validation.md")
needs_models = pytest.mark.skipif(not (REPO / "models/detectors/yolox_s.onnx").is_file(),
                                  reason="run python -m b_recall setup")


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
