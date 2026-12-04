import numpy as np
import pytest

from core.segmentation_evaluator import evaluate_segmentation
from utils.metrics import mask_iou
from utils.visualization import mask_difference_overlay
from conftest import P


def m(r0, r1, c0, c1, shape=(40, 40)):
    x = np.zeros(shape, bool)
    x[r0:r1, c0:c1] = True
    return x


def test_mask_iou():
    a, b = m(0, 10, 0, 10), m(0, 10, 5, 15)
    assert mask_iou(a, b) == pytest.approx(50 / 150)
    assert mask_iou(a, a) == 1.0
    assert mask_iou(np.zeros((5, 5), bool), np.zeros((5, 5), bool)) == 0.0


def test_mask_iou_different_resolution():
    a = m(0, 20, 0, 20, (40, 40))
    b = m(0, 10, 0, 10, (20, 20))  # same region at half resolution
    assert mask_iou(a, b) == pytest.approx(1.0)


def test_difference_overlay_colors():
    img = np.zeros((40, 40, 3), np.uint8)
    out = mask_difference_overlay(img, m(0, 10, 0, 10), m(0, 10, 5, 15), alpha=1.0)
    assert tuple(out[5, 2]) == (0, 0, 230)    # A only = red
    assert tuple(out[5, 7]) == (0, 200, 0)    # overlap = green
    assert tuple(out[5, 12]) == (230, 80, 0)  # B only = blue


def test_segmentation_evaluation():
    g = P(0, "a", 1.0, (0, 0, 10, 10), m(0, 10, 0, 10))
    pr = P(0, "a", .9, (0, 0, 10, 10), m(0, 10, 0, 8))
    r = evaluate_segmentation([([pr], [g])], iou_thr=0.5)
    assert r.tp == 1 and r.iou_type == "mask"
    assert r.mask_precision == pytest.approx(1.0) and r.mask_recall == pytest.approx(0.8)
    assert r.mean_mask_iou == pytest.approx(0.8)
