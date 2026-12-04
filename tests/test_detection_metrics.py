import pytest

from core.detection_evaluator import evaluate_dataset
from core.dataset_loader import load_yolo_labels
from utils.metrics import fps_from_timestamps, summarize_times
from conftest import P


def gt(name, box):
    return P(0, name, 1.0, box)


def test_perfect_predictions():
    items = [([P(0, "a", .9, (0, 0, 10, 10))], [gt("a", (0, 0, 10, 10))]),
             ([P(0, "a", .8, (5, 5, 20, 20))], [gt("a", (5, 5, 20, 20))])]
    r = evaluate_dataset(items)
    assert (r.tp, r.fp, r.fn) == (2, 0, 0)
    assert r.precision == r.recall == r.f1 == 1.0
    assert r.map50 == pytest.approx(1.0) and r.map50_95 == pytest.approx(1.0)


def test_fp_fn_precision_recall():
    items = [([P(0, "a", .9, (0, 0, 10, 10)), P(0, "a", .8, (50, 50, 60, 60))], [gt("a", (0, 0, 10, 10))]),
             ([], [gt("a", (0, 0, 10, 10))])]
    r = evaluate_dataset(items)
    assert (r.tp, r.fp, r.fn) == (1, 1, 1)
    assert r.precision == 0.5 and r.recall == 0.5
    assert r.per_image_fp == [1, 0] and r.per_image_fn == [0, 1]


def test_duplicate_prediction_is_false_positive():
    items = [([P(0, "a", .9, (0, 0, 10, 10)), P(0, "a", .8, (0, 0, 10, 10))], [gt("a", (0, 0, 10, 10))])]
    r = evaluate_dataset(items)
    assert (r.tp, r.fp) == (1, 1)


def test_ap_is_confidence_ranked():
    # the high-confidence prediction is wrong, the low-confidence one right -> AP50 = 0.5
    items = [([P(0, "a", .9, (50, 50, 60, 60)), P(0, "a", .2, (0, 0, 10, 10))], [gt("a", (0, 0, 10, 10))])]
    r = evaluate_dataset(items)
    assert r.map50 == pytest.approx(0.5, abs=0.02)


def test_iou_threshold_effect():
    items = [([P(0, "a", .9, (0, 0, 10, 10))], [gt("a", (3, 0, 13, 10))])]  # IoU = 7/13 = .54
    assert evaluate_dataset(items, iou_thr=0.5).tp == 1
    assert evaluate_dataset(items, iou_thr=0.75).tp == 0


def test_confusion_matrix_and_class_map():
    items = [([P(0, "pkt", .9, (0, 0, 10, 10))], [gt("packet", (0, 0, 10, 10))])]
    r = evaluate_dataset(items, class_map={"pkt": "packet"})
    assert r.tp == 1
    i = r.confusion_labels.index("packet")
    assert r.confusion[i, i] == 1
    r2 = evaluate_dataset(items)  # without mapping the class names differ
    assert r2.tp == 0 and r2.fn == 1 and r2.fp == 1


def test_label_loading(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n")
    out = load_yolo_labels(f, 100, 100, {0: "packet", 1: "scissor"})
    assert out[0].class_name == "packet" and out[0].box == pytest.approx((40, 40, 60, 60))
    assert out[1].mask is not None and out[1].mask.sum() > 0


def test_fps_and_timing_stats():
    s = summarize_times([10, 20, 30, 40])
    assert s["mean"] == 25 and s["min"] == 10 and s["max"] == 40 and s["median"] == 25
    assert s["fps"] == pytest.approx(40.0)
    assert summarize_times([])["fps"] == 0.0
    assert fps_from_timestamps([0.0, 0.5, 1.0]) == pytest.approx(2.0)
