"""YOLOX decoding, real-image smoke checks and the paired benchmark's scoring contract."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from b_recall.benchmarks.real_detectors import match, measure
from b_recall.config import REPO_ROOT, load_settings
from b_recall.main import main
from b_recall.vision import detector
from b_recall.vision.detector import Detection, make_detector


@pytest.fixture
def model(monkeypatch):
    stub = SimpleNamespace(inputs=lambda: [SimpleNamespace(name="images", shape=[1, 3, 416, 416])],
                           outputs=lambda: [SimpleNamespace(shape=[1, 3549, 85])])
    monkeypatch.setattr(detector, "create_backend", lambda *args, **kwargs: stub)
    return detector.YoloXDetector("unused")


def test_bgr_unnormalized_top_left_padding(model):
    img = np.full((52, 104, 3), (42, 57, 203), np.uint8)
    x, ratio, pad = model.preprocess(img)
    assert x.shape == (1, 3, 416, 416) and x.dtype == np.float32 and x.flags.c_contiguous
    assert ratio == 4 and pad == (0, 0)
    np.testing.assert_array_equal(x[0, :, 0, 0], [42, 57, 203])
    assert np.all(x[0, :, 208:, :] == 114)


def test_yolox_decode_strides_and_confidence(model):
    out = np.zeros((1, 3549, 85), np.float32)
    assert not model.postprocess(out, 1., (0, 0), (416, 416))
    # Three heads predict the same 32x32 object around (64, 64). Remove only same-class duplicates.
    for start, side, size, prob, label in [(0, 52, 4, .95, 39), (52**2, 26, 2, .8, 39),
                                           (52**2 + 26**2, 13, 1, .7, 41)]:
        index = start + (side + 1) * (64 // (416 // side))
        out[0, index, 2:5] = (np.log(size), np.log(size), .5)
        out[0, index, 5 + label] = prob
    out[0, 100, 4:6] = [.4, .6]  # product below threshold
    boxes = model.postprocess(out, 2., (0, 0), (104, 208))
    assert [d.label for d in boxes] == ["bottle", "cup"]
    assert [d.score for d in boxes] == pytest.approx([.475, .35])
    assert boxes[0].box == pytest.approx([24, 24, 40, 40])


def test_one_to_one_matching_and_wrong_target():
    gt = [(39, [20, 20, 70, 70], 2500)]
    cup = Detection((20, 20, 70, 70), .99, 41, "cup")
    bottle = Detection((20, 20, 70, 70), .75, 39, "bottle")
    case = dict(image_id=1, group="bottle", height=100, width=100, gt=gt)
    assert not match(gt, [cup])
    assert measure(case, [cup], set())["selected"] == 0
    row = measure(case, [bottle, bottle, cup], set())
    assert (row["tp"], row["fp"], row["selected"]) == (1, 2, 1)


@pytest.mark.parametrize("score", ["0", "1.2", "nan"])
def test_reject_bad_threshold(score):
    with pytest.raises(SystemExit) as exc:
        main(["live", "--detector", "yolox-s", "--detector-conf", score])
    assert exc.value.code == 2


@pytest.mark.real_model
@pytest.mark.parametrize("name", ["yolox-nano", "yolox-tiny", "yolox-s"])
def test_real_mug(name):
    cfg = load_settings({"detector": {"type": name}})
    if not (cfg.models_dir / detector.DETECTORS[name][0]).exists():
        pytest.skip("run python -m b_recall setup --backend yolox")
    d = make_detector(cfg)
    img = cv2.imread(str(REPO_ROOT / "samples/objects/real/mug_B_view1.jpg"))
    assert any(obj.label == "cup" and obj.score >= .25 for obj in d.detect(img))


@pytest.mark.parametrize("pipeline", ["lightweight", "generic"])
def test_object_tools_use_default_yolox_s(pipeline, tmp_path, monkeypatch):
    from b_recall.agent.tools import ModelHub
    from b_recall.utils.profiler import Profiler

    cfg = load_settings({"photos": {"pipeline": pipeline}, "paths": {"models_dir": str(tmp_path)}})
    monkeypatch.setattr(detector, "YoloXDetector", lambda path, **kwargs: SimpleNamespace(path=path, **kwargs))
    (tmp_path / "detectors").mkdir()
    (tmp_path / "detectors/yolox_s.onnx").touch()
    model = ModelHub(cfg, 1, Profiler()).get("detector")
    assert model.name == "yolox-s"
    assert model.path == cfg.models_dir / "detectors/yolox_s.onnx"
    assert model.conf == .35


def test_yolov8_override_preserves_original_threshold(tmp_path, monkeypatch):
    cfg = load_settings({"paths": {"models_dir": str(tmp_path)}})
    (tmp_path / "yolov8n.onnx").touch()
    monkeypatch.setattr(detector, "YoloV8Detector", lambda path, **kwargs: SimpleNamespace(path=path, **kwargs))
    old = make_detector(cfg, name="yolov8n")
    assert old.path == tmp_path / "yolov8n.onnx" and old.conf == .25
    cfg.set("detector.conf_threshold", .4)
    assert make_detector(cfg, name="yolov8n").conf == .4
    assert make_detector(cfg, name="yolov8n", conf=.1).conf == .1
