import pytest

from conftest import needs_models, parking_frames, product_frames, story_paths

pytestmark = [pytest.mark.integration, needs_models]


def test_parking_save_replace_and_clear(agent):
    r = agent.say("remember where i parked", parking_frames("p01_b2_c_047/normal"))
    assert "zone C" in r.response and "047" in r.response and agent.repo.active_parking() is None
    agent.say("yes")
    assert agent.repo.active_parking()["bay"] == 47
    r = agent.say("remember where i parked", parking_frames("p03_b1_a_012/normal"))
    assert "replace" in r.response
    agent.say("yes")
    assert agent.repo.active_parking()["bay"] == 12
    r = agent.say("clear my parking")
    agent.say("yes")
    assert agent.repo.active_parking() is None


def test_rejection_and_timeout_do_not_change_memory(agent):
    agent.say("remember where i parked", parking_frames("p01_b2_c_047/normal"))
    agent.say("no")
    assert agent.repo.active_parking() is None
    agent.say("remember where i parked", parking_frames("p01_b2_c_047/normal"))
    r = agent.say("yes", advance=12)
    assert "timed out" in r.response and agent.repo.active_parking() is None


def test_new_command_cancels_pending(agent):
    agent.say("remember where i parked", parking_frames("p01_b2_c_047/normal"))
    agent.say("where is my work bottle")
    agent.say("yes")
    assert agent.repo.active_parking() is None


def test_recall_uses_no_camera_or_model(agent):
    agent.say("remember where i parked", parking_frames("p01_b2_c_047/normal"))
    agent.say("yes")
    r = agent.say("where did i park my car")
    assert r.models_invoked == [] and not r.camera_activated and "047" in r.response


def test_object_register_duplicate_and_forget(agent):
    agent.say("remember this as my work bottle", story_paths("register"))
    agent.say("yes")
    assert len(agent.repo.list_objects()) == 1
    r = agent.say("remember this as my work bottle", story_paths("register"))
    assert len(agent.repo.list_objects()) == 1     # never a silent duplicate
    agent.say("no")
    assert len(agent.repo.list_objects()) == 1
    r = agent.say("forget my work bottle")
    assert "forget" in r.response.lower()
    agent.say("yes")
    assert agent.repo.list_objects() == []


def test_price_save_and_compare(agent):
    agent.say("remember this price", product_frames("pr01_coffee_500_499"))
    agent.say("yes")
    r = agent.say("is this cheaper than last time", product_frames("pr02_coffee_500_449"))
    assert "save 50 rupees" in r.response and "10.02" in r.response
