from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from models.comparison_result import ComparisonResult
from models.prediction import ModelOutput
from .prediction_matcher import MatchConfig, match_predictions


@dataclass
class ComparisonConfig:
    match_iou: float = 0.5
    low_overlap_iou: float = 0.1
    mask_diff_iou: float = 0.8
    use_mask_iou: bool = False


class ComparisonEngine:
    def __init__(self, cfg: Optional[ComparisonConfig] = None, class_map_b: Optional[Dict[str, str]] = None):
        self.cfg = cfg or ComparisonConfig()
        self.class_map_b = class_map_b or {}

    def compare(self, out_a: ModelOutput, out_b: ModelOutput, frame_id: int = -1) -> ComparisonResult:
        mc = MatchConfig(self.cfg.match_iou, self.cfg.low_overlap_iou, self.cfg.use_mask_iou, self.class_map_b)
        pairs = match_predictions(out_a.predictions, out_b.predictions, mc)
        return ComparisonResult(pairs, frame_id, mask_diff_threshold=self.cfg.mask_diff_iou)
