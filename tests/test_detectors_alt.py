"""Alternative detector backends (docs/Detector_Comparison.md). Skips cleanly when weights are missing."""
import cv2
import pytest

from b_recall.config import REPO_ROOT, load_settings
from b_recall.vision.detector import DETECTORS, iou, make_detector

S = load_settings()
SHELF = REPO_ROOT / "samples/objects/story/scan_kitchen_shelf.jpg"
# exact ground-truth boxes of the three objects in the shelf scene (deterministic sample generator)
GT = [[203, 261, 360, 561], [595, 241, 735, 561], [921, 341, 1127, 561]]


def test_default_detector_is_yolov8n():
    assert (S.get("detector.type") or "yolov8n") == "yolov8n"


@pytest.mark.real_model
@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_detector_finds_shelf_objects(name):
    if not (S.models_dir / DETECTORS[name][0]).exists():
        pytest.skip(f"{name} weights missing (scripts/export_detectors.py)")
    d = make_detector(S, threads=2, name=name)
    img = cv2.imread(str(SHELF))
    dets = d.detect(img)
    assert dets, name
    for x in dets:
        assert 0 <= x.box[0] < x.box[2] <= img.shape[1] and 0 <= x.box[1] < x.box[3] <= img.shape[0]
        assert x.score >= S.get("detector.conf_threshold")
    for b in GT:
        overlap = max(iou(x.box, b) for x in dets)
        if name in {"yolox-nano", "yolox-tiny"} and b == GT[2] and overlap < 0.5:
            pytest.xfail(f"{name} misses the synthetic right-hand cup at the live score threshold of 0.25")
        assert overlap >= 0.5, (name, b)


@pytest.mark.real_model
def test_agent_uses_configured_detector(tmp_path):
    if not (S.models_dir / DETECTORS["yolo26n"][0]).exists():
        pytest.skip("yolo26n weights missing")
    from b_recall.agent.tools import ModelHub
    from b_recall.utils.profiler import Profiler

    hub = ModelHub(load_settings({"detector": {"type": "yolo26n"}}), 1, Profiler())
    assert hub.get("detector").name == "yolo26n"
