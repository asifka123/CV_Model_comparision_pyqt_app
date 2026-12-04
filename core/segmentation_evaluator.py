"""Mask-based evaluation: mask AP/F1 via the shared evaluator plus pixel precision/recall."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from models.evaluation_result import EvaluationResult
from models.prediction import Prediction
from utils.metrics import align_mask, mask_iou_matrix
from .detection_evaluator import evaluate_dataset
from .prediction_matcher import canon


def evaluate_segmentation(items: Sequence[Tuple[List[Prediction], List[Prediction]]],
                          iou_thr: float = 0.5, class_map: Optional[Dict[str, str]] = None,
                          conf_threshold: float = 0.0) -> EvaluationResult:
    usable = [(p, g) for p, g in items if all(x.mask is not None for x in g)]
    res = evaluate_dataset(items, "mask", iou_thr, class_map, conf_threshold)
    if len(usable) < len(items):
        res.note = (res.note + " " if res.note else "") + \
            f"{len(items) - len(usable)} image(s) had box-only ground truth; those use box IoU."
    cm = class_map or {}
    precs, recs, ious = [], [], []
    for preds, gts in usable:
        pm = [p for p in preds if p.mask is not None]
        if not pm or not gts:
            continue
        iou = mask_iou_matrix([p.mask for p in pm], [g.mask for g in gts])
        same = np.array([[canon(cm.get(p.class_name, p.class_name)) == canon(g.class_name) for g in gts] for p in pm])
        score = np.where(same & (iou >= iou_thr), iou, -1.0)
        for i, j in zip(*linear_sum_assignment(-score)):
            if score[i, j] < 0:
                continue
            a, g = pm[i].mask, align_mask(gts[j].mask, pm[i].mask.shape)
            inter = np.logical_and(a, g).sum()
            precs.append(inter / max(a.sum(), 1))
            recs.append(inter / max(g.sum(), 1))
            ious.append(iou[i, j])
    if ious:
        res.mask_precision, res.mask_recall, res.mean_mask_iou = float(np.mean(precs)), float(np.mean(recs)), float(np.mean(ious))
    return res
