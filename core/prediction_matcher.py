"""Matches Model A predictions with Model B predictions (one-to-one, Hungarian)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from models.comparison_result import Category, MatchedPair
from models.prediction import Prediction
from utils.metrics import box_iou_matrix, mask_iou_matrix


def canon(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())


@dataclass
class MatchConfig:
    match_iou: float = 0.5          # same class + IoU >= this -> MATCHED
    low_overlap_iou: float = 0.1    # same class + IoU in [low, match) -> LOW_OVERLAP
    use_mask_iou: bool = False      # use mask IoU instead of box IoU when both have masks
    class_map_b: Dict[str, str] = field(default_factory=dict)  # B class name -> A class name


def match_predictions(a: List[Prediction], b: List[Prediction], cfg: MatchConfig) -> List[MatchedPair]:
    """Class names (not IDs) are compared. Each prediction appears in at most one pair."""
    if not a and not b:
        return []
    key_a = [canon(p.class_name) for p in a]
    key_b = [canon(cfg.class_map_b.get(p.class_name, p.class_name)) for p in b]
    iou = box_iou_matrix(np.array([p.box for p in a]), np.array([p.box for p in b]))
    if cfg.use_mask_iou and a and b and all(p.mask is not None for p in a + b):
        iou = mask_iou_matrix([p.mask for p in a], [p.mask for p in b])
    pairs: List[MatchedPair] = []
    used_a, used_b = set(), set()
    if a and b:
        same = np.array([[ka == kb for kb in key_b] for ka in key_a], dtype=bool)
        # candidates: same class with some overlap, or different class with a real overlap
        valid = (same & (iou >= cfg.low_overlap_iou)) | (~same & (iou >= cfg.match_iou))
        score = np.where(valid, iou + 2.0 * same, -1.0)  # prefer same-class pairs
        rows, cols = linear_sum_assignment(-score)
        for i, j in zip(rows, cols):
            if not valid[i, j]:
                continue
            used_a.add(i)
            used_b.add(j)
            if not same[i, j]:
                cat = Category.CLASS_MISMATCH
            elif iou[i, j] >= cfg.match_iou:
                cat = Category.MATCHED
            else:
                cat = Category.LOW_OVERLAP
            mi = None
            if a[i].mask is not None and b[j].mask is not None:
                from utils.metrics import mask_iou
                mi = mask_iou(a[i].mask, b[j].mask)
            pairs.append(MatchedPair(cat, a[i], b[j], float(iou[i, j]), mi))
    for i, p in enumerate(a):
        if i not in used_a:
            pairs.append(MatchedPair(Category.MODEL_A_ONLY, a=p))
    for j, p in enumerate(b):
        if j not in used_b:
            pairs.append(MatchedPair(Category.MODEL_B_ONLY, b=p))
    return pairs
