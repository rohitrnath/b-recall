import json
import socket
import subprocess
import sys

import pytest

from conftest import REPO, Agent, needs_models, parking_frames


@pytest.mark.e2e
@needs_models
@pytest.mark.parametrize("scenario", ["parking", "object_memory", "price_comparison"])
def test_user_story_from_audio(scenario, tmp_path):
    from b_recall.demo import run_scenario
    r = run_scenario(scenario, threads=4, out_root=tmp_path, tts=False, verbose=False)
    assert r["passed"] is True and r["n_passed"] == r["n_turns"] >= 7, [t.get("response") for t in r["turns"]]


@pytest.mark.e2e
@pytest.mark.offline
@needs_models
def test_memory_survives_separate_process(tmp_path):
    db = tmp_path / "persist.db"
    a = Agent(db)
    a.say("remember where i parked", parking_frames("p01_b2_c_047/normal"))
    a.say("yes")
    a.close()
    out = subprocess.run([sys.executable, "-m", "b_recall", "ask", "--db", str(db), "--text", "Where did I park my car?",
                          "--no-tts", "--offline"], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    js = json.loads(out.stdout[out.stdout.index("{"):])
    assert "zone C" in js["response"] and "047" in js["response"]
    assert js["models_invoked"] == [] and js["camera_activated"] is False


@pytest.mark.offline
def test_offline_guard_blocks_sockets(monkeypatch):
    from b_recall import main
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    monkeypatch.setattr(socket, "create_connection", socket.create_connection)
    main._block_network()
    with pytest.raises(OSError):
        socket.create_connection(("example.com", 80), timeout=1)
