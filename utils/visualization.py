"""Drawing helpers. All functions return a new image; the source frame is never modified
(the same frame object is shared by both models)."""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from models.comparison_result import Category, ComparisonResult
from models.prediction import Prediction
from utils.metrics import align_mask

CAT_COLORS = {  # BGR
    Category.MATCHED: (0, 200, 0), Category.MODEL_A_ONLY: (0, 0, 230),
    Category.MODEL_B_ONLY: (230, 120, 0), Category.CLASS_MISMATCH: (0, 140, 255),
    Category.LOW_OVERLAP: (0, 220, 220)}


def class_color(i: int):
    rng = np.random.RandomState(i * 7 + 3)
    return tuple(int(x) for x in rng.randint(60, 255, 3))


def _label(img, text, x, y, color, scale=0.5):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + bl - 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_predictions(image: np.ndarray, preds: Sequence[Prediction], boxes=True, labels=True,
                     confidence=True, masks=True, alpha=0.4, title: str = "") -> np.ndarray:
    out = image.copy()
    if masks:
        layer = out.copy()
        for p in preds:
            if p.mask is not None:
                layer[align_mask(p.mask, out.shape[:2])] = class_color(p.class_id)
        out = cv2.addWeighted(layer, alpha, out, 1 - alpha, 0)
    for p in preds:
        c = class_color(p.class_id)
        x1, y1, x2, y2 = map(int, p.box)
        if boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        if labels or confidence:
            txt = (p.class_name if labels else "") + (f" {p.confidence:.2f}" if confidence else "")
            _label(out, txt.strip(), x1, y1, c)
    if title:
        _label(out, title, 4, 22, (40, 40, 40), 0.6)
    return out


def mask_difference_overlay(image: np.ndarray, mask_a: Optional[np.ndarray], mask_b: Optional[np.ndarray],
                            alpha=0.5) -> np.ndarray:
    """Green = overlap, red = Model A only, blue = Model B only."""
    h, w = image.shape[:2]
    a = align_mask(mask_a, (h, w)) if mask_a is not None else np.zeros((h, w), bool)
    b = align_mask(mask_b, (h, w)) if mask_b is not None else np.zeros((h, w), bool)
    layer = image.copy()
    layer[np.logical_and(a, b)] = (0, 200, 0)
    layer[np.logical_and(a, ~b)] = (0, 0, 230)
    layer[np.logical_and(b, ~a)] = (230, 80, 0)
    return cv2.addWeighted(layer, alpha, image, 1 - alpha, 0)


def union_mask(preds: Sequence[Prediction], shape) -> Optional[np.ndarray]:
    ms = [align_mask(p.mask, shape) for p in preds if p.mask is not None]
    if not ms:
        return None
    return np.any(np.stack(ms), axis=0)


def draw_comparison(image: np.ndarray, result: ComparisonResult, difference=True, labels=True,
                    title: str = "Comparison") -> np.ndarray:
    """Matched/disagreeing predictions coloured by category. Mask difference overlay
    (green/red/blue) is used when both models produced masks."""
    out = image.copy()
    if difference:
        pa = [p.a for p in result.pairs if p.a is not None]
        pb = [p.b for p in result.pairs if p.b is not None]
        ma, mb = union_mask(pa, image.shape[:2]), union_mask(pb, image.shape[:2])
        if ma is not None or mb is not None:
            out = mask_difference_overlay(out, ma, mb)
    for p in result.pairs:
        c = CAT_COLORS[p.category]
        ref = p.a or p.b
        x1, y1, x2, y2 = map(int, ref.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        if p.a is not None and p.b is not None:
            bx1, by1, bx2, by2 = map(int, p.b.box)
            cv2.rectangle(out, (bx1, by1), (bx2, by2), c, 1, cv2.LINE_4)
        if labels:
            if p.category == Category.MODEL_A_ONLY:
                t = f"A only: {p.a.class_name} {p.a.confidence:.2f}"
            elif p.category == Category.MODEL_B_ONLY:
                t = f"B only: {p.b.class_name} {p.b.confidence:.2f}"
            elif p.category == Category.CLASS_MISMATCH:
                t = f"{p.a.class_name}(A) vs {p.b.class_name}(B)"
            else:
                t = f"{p.category.value.title()}: {p.a.class_name} {p.a.confidence:.2f}/{p.b.confidence:.2f}"
            _label(out, t, x1, y1, c, 0.45)
    if title:
        _label(out, title, 4, 22, (40, 40, 40), 0.6)
    return out
