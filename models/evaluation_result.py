from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ClassMetrics:
    name: str
    n_gt: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    ap50: float = 0.0
    ap75: float = 0.0
    ap50_95: float = 0.0


@dataclass
class EvaluationResult:
    iou_type: str = "box"             # "box" | "mask"
    iou_threshold: float = 0.5
    conf_threshold: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    ap50: float = 0.0                 # mean over classes that have ground truth
    ap75: float = 0.0
    map50: float = 0.0
    map50_95: float = 0.0
    per_class: Dict[str, ClassMetrics] = field(default_factory=dict)
    confusion_labels: List[str] = field(default_factory=list)  # last = "background"
    confusion: Optional[np.ndarray] = None  # rows = ground truth, cols = prediction
    mask_precision: Optional[float] = None
    mask_recall: Optional[float] = None
    mean_mask_iou: Optional[float] = None
    # per-image error counts, used by regression detection
    per_image_fp: List[int] = field(default_factory=list)
    per_image_fn: List[int] = field(default_factory=list)
    note: str = ""
