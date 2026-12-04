"""Finds images where Model B (the candidate/newer model) looks worse than Model A.

Without ground truth these are only *disagreements* (potential regressions), never
confirmed. With ground truth, FP/FN counts per image decide.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from models.comparison_result import Category, ImageResult
from models.evaluation_result import EvaluationResult


@dataclass
class RegressionItem:
    index: int
    path: str
    kind: str                 # e.g. "Potential regression (disagreement)" / "Confirmed regression"
    detail: str
    classes: List[str] = field(default_factory=list)
    confirmed: bool = False


def detect_regressions(results: Sequence[ImageResult], eval_a: Optional[EvaluationResult] = None,
                       eval_b: Optional[EvaluationResult] = None) -> List[RegressionItem]:
    items: List[RegressionItem] = []
    have_gt = eval_a is not None and eval_b is not None and \
        len(eval_a.per_image_fn) == len(results) == len(eval_b.per_image_fn)
    for k, r in enumerate(results):
        if have_gt:
            d_fn = eval_b.per_image_fn[k] - eval_a.per_image_fn[k]
            d_fp = eval_b.per_image_fp[k] - eval_a.per_image_fp[k]
            if d_fn > 0 or d_fp > 0:
                bits = []
                if d_fn > 0:
                    bits.append(f"+{d_fn} missed object(s) in B")
                if d_fp > 0:
                    bits.append(f"+{d_fp} false detection(s) in B")
                cls = sorted({(p.a or p.b).class_name for p in r.comparison.pairs
                              if p.category != Category.MATCHED})
                items.append(RegressionItem(r.index, r.path, "Confirmed regression (ground truth)",
                                            "; ".join(bits), cls, True))
        else:
            a_only = [p for p in r.comparison.pairs if p.category == Category.MODEL_A_ONLY]
            if a_only:
                cls = sorted({p.a.class_name for p in a_only})
                items.append(RegressionItem(
                    r.index, r.path, "Potential regression (disagreement only)",
                    f"A detects {len(a_only)} object(s) that B does not: {', '.join(cls)}", cls, False))
    return items
