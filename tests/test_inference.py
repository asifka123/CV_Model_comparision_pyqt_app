import numpy as np
import pytest

from core.inference_engine import InferenceEngine
from core.performance_analyzer import analyze_outputs
from core.onnx_adapter import OnnxAdapter, letterbox
from models.model_info import InferenceConfig
from conftest import FakeAdapter, P


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
def test_both_models_get_same_frame_object(mode):
    a, b = FakeAdapter([P(0, "packet", .9, (0, 0, 5, 5))]), FakeAdapter([])
    eng = InferenceEngine(a, b, mode)
    img = np.zeros((20, 30, 3), np.uint8)
    oa, ob = eng.run_pair(img, frame_id=7, timestamp=123.0)
    eng.close()
    assert a.seen[0] is img and b.seen[0] is img
    assert oa.frame_id == ob.frame_id == 7 and oa.timestamp == ob.timestamp == 123.0


def test_batch_run():
    a, b = FakeAdapter([]), FakeAdapter([])
    res = InferenceEngine(a, b).run_batch([np.zeros((8, 8, 3), np.uint8)] * 3, first_id=10)
    assert [r[0].frame_id for r in res] == [10, 11, 12]


def test_timing_analysis():
    a = FakeAdapter([])
    outs = [a.predict(np.zeros((8, 8, 3), np.uint8)) for _ in range(5)]
    s = analyze_outputs(outs)
    assert s["inference"]["mean"] == 1.0 and s["total"]["count"] == 5


def test_letterbox_geometry():
    img = np.zeros((100, 200, 3), np.uint8)
    out, r, px, py = letterbox(img, (640, 640))
    assert out.shape[:2] == (640, 640) and r == pytest.approx(3.2) and px == 0 and py == 160


def _onnx_with_outputs(outputs, task="detect", nc=2):
    ad = OnnxAdapter("x.onnx", InferenceConfig(conf=0.25, iou=0.5, imgsz=640))
    ad.info.task = "detection" if task == "detect" else "segmentation"
    ad.info.class_names = {0: "packet", 1: "scissor"}
    ad._nc = nc
    return ad


def test_onnx_decode_detection_synthetic_output():
    ad = _onnx_with_outputs(None)
    out = np.zeros((1, 6, 3), np.float32)  # (1, 4+nc, N)
    out[0, :, 0] = [320, 320, 100, 100, 0.9, 0.1]   # packet
    out[0, :, 1] = [322, 322, 100, 100, 0.8, 0.1]   # duplicate -> removed by NMS
    out[0, :, 2] = [100, 100, 50, 50, 0.05, 0.6]    # scissor
    preds = ad._decode([out], (640, 640), 1.0, 0, 0)
    assert sorted(p.class_name for p in preds) == ["packet", "scissor"]
    pk = [p for p in preds if p.class_name == "packet"][0]
    assert pk.box == pytest.approx((270, 270, 370, 370))


def test_onnx_decode_segmentation_mask():
    ad = _onnx_with_outputs(None, "segment")
    out = np.zeros((1, 4 + 2 + 32, 1), np.float32)
    out[0, :6, 0] = [320, 320, 100, 100, 0.9, 0.1]
    out[0, 6, 0] = 10.0                      # coefficient on proto channel 0
    proto = np.zeros((1, 32, 160, 160), np.float32)
    proto[0, 0] = 1.0                        # sigmoid(10) ~ 1 everywhere
    preds = ad._decode([out, proto], (640, 640), 1.0, 0, 0)
    assert preds[0].mask is not None and preds[0].mask.shape == (640, 640)
    assert preds[0].mask[320, 320] and not preds[0].mask[10, 10]  # cropped to the box


def test_onnx_rejects_unexpected_channels():
    ad = _onnx_with_outputs(None)
    from core.model_adapter import InferenceError
    with pytest.raises(InferenceError):
        ad._decode([np.zeros((1, 300, 7), np.float32)], (640, 640), 1.0, 0, 0)
