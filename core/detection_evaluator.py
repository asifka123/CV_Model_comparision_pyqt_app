"""Ground-truth evaluation: TP/FP/FN, precision, recall, F1, AP50/AP75, mAP50-95, confusion matrix.

Rules (identical for both models): one-to-one greedy matching per class by descending
confidence (COCO style); AP uses 101-point interpolation; classes are compared by name.
NOTE: precision/recall/F1 depend on the confidence threshold used for inference, and so does
mAP (predictions below the threshold never reach the evaluator). Use a low threshold
(e.g. 0.001) for standard mAP numbers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from models.evaluation_result import ClassMetrics, EvaluationResult
from models.prediction import Prediction
from utils.metrics import box_iou_matrix, mask_iou_matrix
from .prediction_matcher import canon

IOU_RANGE = np.round(np.arange(0.5, 0.96, 0.05), 2)


@dataclass
class _Img:
    pk: List[str]
    gk: List[str]
    conf: np.ndarray
    iou: np.ndarray


def _prepare(items: Sequence[Tuple[List[Prediction], List[Prediction]]], iou_type: str,
             class_map: Optional[Dict[str, str]]) -> List[_Img]:
    cm = class_map or {}
    out = []
    for preds, gts in items:
        pk = [canon(cm.get(p.class_name, p.class_name)) for p in preds]
        gk = [canon(g.class_name) for g in gts]
        if iou_type == "mask" and preds and gts and all(p.mask is not None for p in preds) \
                and all(g.mask is not None for g in gts):
            iou = mask_iou_matrix([p.mask for p in preds], [g.mask for g in gts])
        else:
            iou = box_iou_matrix(np.array([p.box for p in preds]), np.array([g.box for g in gts]))
        out.append(_Img(pk, gk, np.array([p.confidence for p in preds]), iou))
    return out


def _records(imgs: List[_Img], cls: str, thr: float):
    recs: List[Tuple[float, int]] = []
    n_gt = 0
    for im in imgs:
        pi = [i for i, k in enumerate(im.pk) if k == cls]
        gi = [j for j, k in enumerate(im.gk) if k == cls]
        n_gt += len(gi)
        used = set()
        for i in sorted(pi, key=lambda i: -im.conf[i]):
            best, best_iou = -1, thr
            for j in gi:
                if j in used:
                    continue
                v = im.iou[i, j]
                if v >= best_iou:
                    best, best_iou = j, v
            if best >= 0:
                used.add(best)
                recs.append((float(im.conf[i]), 1))
            else:
                recs.append((float(im.conf[i]), 0))
    return recs, n_gt


def _ap(recs, n_gt: int) -> float:
    if n_gt == 0:
        return 0.0
    if not recs:
        return 0.0
    recs = sorted(recs, key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs])
    fp = np.cumsum([1 - r[1] for r in recs])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    precision = np.concatenate([precision, [0.0]])
    for i in range(len(precision) - 2, -1, -1):  # monotone envelope
        precision[i] = max(precision[i], precision[i + 1])
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    return float(np.mean([precision[i] if i < len(recall) else 0.0 for i in idx]))


def _per_image_errors(imgs: List[_Img], thr: float) -> Tuple[List[int], List[int]]:
    fps, fns = [], []
    for im in imgs:
        tp = 0
        for cls in set(im.pk) | set(im.gk):
            pi = [i for i, k in enumerate(im.pk) if k == cls]
            gi = [j for j, k in enumerate(im.gk) if k == cls]
            used = set()
            for i in sorted(pi, key=lambda i: -im.conf[i]):
                best, bi = -1, thr
                for j in gi:
                    if j not in used and im.iou[i, j] >= bi:
                        best, bi = j, im.iou[i, j]
                if best >= 0:
                    used.add(best)
                    tp += 1
        fps.append(len(im.pk) - tp)
        fns.append(len(im.gk) - tp)
    return fps, fns


def evaluate_dataset(items: Sequence[Tuple[List[Prediction], List[Prediction]]],
                     iou_type: str = "box", iou_thr: float = 0.5,
                     class_map: Optional[Dict[str, str]] = None,
                     conf_threshold: float = 0.0) -> EvaluationResult:
    """items: one (predictions, ground_truth) tuple per image."""
    imgs = _prepare(items, iou_type, class_map)
    classes = sorted({k for im in imgs for k in im.gk})
    res = EvaluationResult(iou_type=iou_type, iou_threshold=iou_thr, conf_threshold=conf_threshold)
    ap_all: Dict[str, List[float]] = {}
    for c in classes:
        recs, n_gt = _records(imgs, c, iou_thr)
        tp = sum(r[1] for r in recs)
        fp = len(recs) - tp
        fn = n_gt - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / n_gt if n_gt else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        aps = [_ap(*_records(imgs, c, t)) for t in IOU_RANGE]
        ap_all[c] = aps
        res.per_class[c] = ClassMetrics(c, n_gt, tp, fp, fn, p, r, f1, aps[0], aps[5], float(np.mean(aps)))
    # predictions of classes that have no ground truth at all are pure false positives
    extra_fp = sum(1 for im in imgs for k in im.pk if k not in classes)
    res.tp = sum(m.tp for m in res.per_class.values())
    res.fp = sum(m.fp for m in res.per_class.values()) + extra_fp
    res.fn = sum(m.fn for m in res.per_class.values())
    res.precision = res.tp / (res.tp + res.fp) if res.tp + res.fp else 0.0
    res.recall = res.tp / (res.tp + res.fn) if res.tp + res.fn else 0.0
    res.f1 = 2 * res.precision * res.recall / (res.precision + res.recall) if res.precision + res.recall else 0.0
    if classes:
        res.ap50 = res.map50 = float(np.mean([a[0] for a in ap_all.values()]))
        res.ap75 = float(np.mean([a[5] for a in ap_all.values()]))
        res.map50_95 = float(np.mean([np.mean(a) for a in ap_all.values()]))
    res.per_image_fp, res.per_image_fn = _per_image_errors(imgs, iou_thr)
    # confusion matrix: class-agnostic one-to-one matching by IoU
    labels = sorted(set(classes) | {k for im in imgs for k in im.pk})
    idx = {k: i for i, k in enumerate(labels)}
    n = len(labels)
    cm = np.zeros((n + 1, n + 1), dtype=int)  # rows GT, cols prediction, last = background
    for im in imgs:
        mp, mg = set(), set()
        if len(im.pk) and len(im.gk):
            rows, cols = linear_sum_assignment(-im.iou)
            for i, j in zip(rows, cols):
                if im.iou[i, j] >= iou_thr:
                    cm[idx[im.gk[j]], idx[im.pk[i]]] += 1
                    mp.add(i)
                    mg.add(j)
        for j, k in enumerate(im.gk):
            if j not in mg:
                cm[idx[k], n] += 1
        for i, k in enumerate(im.pk):
            if i not in mp:
                cm[n, idx[k]] += 1
    res.confusion_labels = labels + ["background"]
    res.confusion = cm
    if not classes:
        res.note = "No ground-truth objects found in the dataset."
    return res
