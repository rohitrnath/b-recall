import cv2
import numpy as np
import pytest

from conftest import needs_models, product_frames

pytestmark = [pytest.mark.negative, needs_models]


def test_no_frame_parking(agent):
    r = agent.say("remember where i parked", [])
    assert agent.o.fsm.pending is None and r.response
    agent.say("yes")
    assert agent.repo.active_parking() is None


def test_blank_image_no_parking(agent, tmp_path):
    p = tmp_path / "blank.jpg"
    cv2.imwrite(str(p), np.zeros((720, 1280, 3), np.uint8))
    agent.say("remember where i parked", [p] * 3)
    agent.say("yes")
    assert agent.repo.active_parking() is None


def test_recall_with_empty_memory(agent):
    assert "don't have" in agent.say("where did i park my car").response
    assert "work bottle" in agent.say("where is my work bottle").response


def test_compare_without_saved_price(agent):
    r = agent.say("is this cheaper than last time", product_frames("pr02_coffee_500_449"))
    assert "don't have a previous price" in r.response


def test_missing_price_label_not_saved(agent):
    agent.say("remember this price", product_frames("pr07_coffee_missing_price"))
    agent.say("yes")
    assert agent.repo.list_products() == []


def test_multiple_prices_asks_or_refuses(agent):
    r = agent.say("remember this price", product_frames("pr06_coffee_multi_price"))
    agent.say("yes")
    # must not silently store one of two prices without flagging the ambiguity
    # the second price must be disclosed before the user confirms
    assert "also see 449" in r.response and "multiple_prices" in str(r.extra)


def test_unknown_command(agent):
    r = agent.say("what is the capital of france")
    assert r.models_invoked == [] and agent.o.fsm.pending is None
