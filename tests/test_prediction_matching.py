import numpy as np

from core.comparison_engine import ComparisonConfig, ComparisonEngine
from core.prediction_matcher import MatchConfig, match_predictions
from models.comparison_result import Category
from models.prediction import ModelOutput
from utils.metrics import box_iou, box_iou_matrix
from conftest import P


def test_box_iou_values():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(box_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9
    m = box_iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [5, 0, 15, 10]]))
    assert m.shape == (1, 2) and abs(m[0, 1] - 1 / 3) < 1e-9


def cats(pairs):
    return sorted(p.category.value for p in pairs)


def test_spec_example_matched_a_only_b_only():
    a = [P(0, "packet", .91, (0, 0, 100, 100)), P(1, "scissor", .83, (200, 200, 300, 300))]
    b = [P(0, "packet", .95, (2, 2, 102, 102)), P(2, "foreign object", .77, (400, 400, 500, 500))]
    pairs = match_predictions(a, b, MatchConfig())
    assert cats(pairs) == ["MATCHED", "MODEL_A_ONLY", "MODEL_B_ONLY"]
    m = [p for p in pairs if p.category == Category.MATCHED][0]
    assert abs(m.conf_diff - 0.04) < 1e-9


def test_class_mismatch_and_low_overlap():
    a = [P(0, "packet", .9, (0, 0, 100, 100)), P(0, "packet", .9, (300, 300, 400, 400))]
    b = [P(1, "scissor", .9, (0, 0, 100, 100)), P(0, "packet", .9, (350, 300, 450, 400))]
    assert cats(match_predictions(a, b, MatchConfig())) == ["CLASS_MISMATCH", "LOW_OVERLAP"]


def test_one_to_one_matching():
    a = [P(0, "packet", .9, (0, 0, 100, 100))]
    b = [P(0, "packet", .9, (0, 0, 100, 100)), P(0, "packet", .8, (0, 0, 98, 98))]
    pairs = match_predictions(a, b, MatchConfig())
    assert cats(pairs) == ["MATCHED", "MODEL_B_ONLY"]
    assert sum(p.a is not None for p in pairs) == 1


def test_class_names_not_ids_compared():
    a = [P(0, "packet", .9, (0, 0, 100, 100))]
    b = [P(1, "packet", .9, (0, 0, 100, 100))]  # different id, same name
    assert cats(match_predictions(a, b, MatchConfig())) == ["MATCHED"]


def test_class_map_applied():
    a = [P(0, "packet", .9, (0, 0, 100, 100))]
    b = [P(0, "pkt", .9, (0, 0, 100, 100))]
    assert cats(match_predictions(a, b, MatchConfig(class_map_b={"pkt": "packet"}))) == ["MATCHED"]


def test_both_empty_is_full_agreement():
    eng = ComparisonEngine()
    o = ModelOutput([], (10, 10), 1.0)
    r = eng.compare(o, o)
    assert r.agreement == 100.0 and not r.has_disagreement


def test_disagreement_types_and_mask_difference():
    ma = np.zeros((50, 50), bool); ma[10:30, 10:30] = True
    mb = np.zeros((50, 50), bool); mb[10:30, 25:45] = True
    a = [P(0, "packet", .9, (10, 10, 30, 30), ma)]
    b = [P(0, "packet", .9, (10, 10, 30, 30), mb)]
    eng = ComparisonEngine(ComparisonConfig(mask_diff_iou=0.8))
    r = eng.compare(ModelOutput(a, (50, 50), 1), ModelOutput(b, (50, 50), 1))
    assert r.pairs[0].category == Category.MATCHED
    assert "mask_difference" in r.disagreement_types
