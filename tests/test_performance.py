"""Regression guards. Thresholds are ~3-5x the measured medians because the benchmark box is a shared VM."""
import time

import cv2
import numpy as np
import pytest

from conftest import needs_models, parking_frames, story_paths

pytestmark = [pytest.mark.performance, needs_models]


def median_ms(fn, n=10):
    fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter_ns(); fn(); ts.append((time.perf_counter_ns() - t) / 1e6)
    return float(np.median(ts))


def test_embedder_latency(agent):
    img = cv2.imread(str(story_paths("register")[0]))
    emb = agent.o.hub.get("embedder")
    assert median_ms(lambda: emb.embed(img)) < 25


def test_detector_latency(agent):
    img = cv2.imread(str(story_paths("scan_shelf")[0]))
    det = agent.o.hub.get("detector")
    assert median_ms(lambda: det.detect(img)) < 300


def test_recall_turn_latency(agent):
    agent.say("remember where i parked", parking_frames("p01_b2_c_047/normal"))
    agent.say("yes")
    assert median_ms(lambda: agent.say("where did i park my car", advance=0)) < 50
