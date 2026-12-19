"""YOLOX-S decoding and pipeline configuration."""
from types import SimpleNamespace

import numpy as np
import pytest

from b_recall.config import load_settings
from b_recall.main import main
from b_recall.vision import detector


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


@pytest.mark.parametrize("score", ["0", "1.2", "nan"])
def test_reject_bad_threshold(score):
    with pytest.raises(SystemExit) as exc:
        main(["live", "--detector-conf", score])
    assert exc.value.code == 2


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
