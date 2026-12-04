from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict


@dataclass
class InferenceConfig:
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    max_det: int = 300
    device: str = "cpu"      # "cpu" or "cuda:0" ...
    batch_size: int = 4      # offline (folder) testing only

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ModelInfo:
    name: str = ""
    path: str = ""
    format: str = ""
    task: str = "unknown"     # "detection" | "segmentation"
    class_names: Dict[int, str] = field(default_factory=dict)
    imgsz: int = 640
    device: str = "cpu"
    status: str = "not loaded"
    load_time_s: float = 0.0
    warmup_time_s: float = 0.0

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["num_classes"] = self.num_classes
        return d
