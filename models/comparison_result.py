from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set

from .prediction import ModelOutput, Prediction


class Category(str, Enum):
    MATCHED = "MATCHED"
    MODEL_A_ONLY = "MODEL_A_ONLY"
    MODEL_B_ONLY = "MODEL_B_ONLY"
    CLASS_MISMATCH = "CLASS_MISMATCH"
    LOW_OVERLAP = "LOW_OVERLAP"


# disagreement type names (also used as folder names for saved events)
D_CLASS = "class_mismatch"
D_A_ONLY = "model_a_only"
D_B_ONLY = "model_b_only"
D_LOW = "low_overlap"
D_MASK = "mask_difference"
ALL_DISAGREEMENTS = [D_CLASS, D_A_ONLY, D_B_ONLY, D_LOW, D_MASK]


@dataclass
class MatchedPair:
    category: Category
    a: Optional[Prediction] = None
    b: Optional[Prediction] = None
    iou: float = 0.0
    mask_iou: Optional[float] = None

    @property
    def conf_diff(self) -> Optional[float]:
        """Model B confidence minus Model A confidence (only when both exist)."""
        if self.a is None or self.b is None:
            return None
        return self.b.confidence - self.a.confidence


@dataclass
class ComparisonResult:
    pairs: List[MatchedPair] = field(default_factory=list)
    frame_id: int = -1

    def count(self, cat: Category) -> int:
        return sum(1 for p in self.pairs if p.category == cat)

    @property
    def counts(self) -> Dict[str, int]:
        return {c.value: self.count(c) for c in Category}

    @property
    def agreement(self) -> float:
        """Percent of pairs in agreement (MATCHED / all pairs). 100 when both empty."""
        if not self.pairs:
            return 100.0
        return 100.0 * self.count(Category.MATCHED) / len(self.pairs)

    mask_diff_threshold: float = 0.8

    @property
    def disagreement_types(self) -> Set[str]:
        s: Set[str] = set()
        for p in self.pairs:
            if p.category == Category.CLASS_MISMATCH:
                s.add(D_CLASS)
            elif p.category == Category.MODEL_A_ONLY:
                s.add(D_A_ONLY)
            elif p.category == Category.MODEL_B_ONLY:
                s.add(D_B_ONLY)
            elif p.category == Category.LOW_OVERLAP:
                s.add(D_LOW)
            elif p.category == Category.MATCHED and p.mask_iou is not None \
                    and p.mask_iou < self.mask_diff_threshold:
                s.add(D_MASK)
        return s

    @property
    def has_disagreement(self) -> bool:
        return bool(self.disagreement_types)


@dataclass
class ImageResult:
    index: int
    path: str
    out_a: ModelOutput
    out_b: ModelOutput
    comparison: ComparisonResult
