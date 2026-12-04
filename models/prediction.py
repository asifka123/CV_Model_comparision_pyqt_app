"""Standardised prediction containers shared by every model adapter."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2 in absolute pixels


@dataclass
class Prediction:
    class_id: int
    class_name: str
    confidence: float
    box: Box
    mask: Optional[np.ndarray] = None  # bool array (H, W) at original image size

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def mask_area(self) -> int:
        return int(self.mask.sum()) if self.mask is not None else 0


@dataclass
class ModelOutput:
    predictions: List[Prediction]
    image_shape: Tuple[int, int]  # (height, width)
    inference_ms: float           # pure model forward time
    preprocess_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float = 0.0         # wall time of the whole predict() call
    model_name: str = ""
    frame_id: int = -1
    timestamp: float = 0.0

    @property
    def has_masks(self) -> bool:
        return any(p.mask is not None for p in self.predictions)
