"""Persistent application settings (JSON file in the user's home directory)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict

SETTINGS_DIR = Path.home() / ".cv_model_comparator"
SETTINGS_FILE = SETTINGS_DIR / "settings.json"
DB_FILE = SETTINGS_DIR / "history.sqlite"


@dataclass
class AppSettings:
    model_dir: str = ""
    dataset_dir: str = ""
    output_dir: str = str(Path.cwd() / "comparison_results")
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    max_det: int = 300
    device: str = "cpu"
    batch_size: int = 4
    execution_mode: str = "sequential"      # "sequential" | "concurrent"
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    frame_interval_ms: int = 0              # minimum time between processed frames
    match_iou: float = 0.5                  # prediction matching IoU threshold
    low_overlap_iou: float = 0.1
    mask_diff_iou: float = 0.8              # matched masks below this = mask difference
    gt_iou: float = 0.5
    # disagreement collection
    save_disagreements: bool = True
    disagreement_types: list = field(default_factory=lambda: [
        "class_mismatch", "model_a_only", "model_b_only", "low_overlap", "mask_difference"])
    min_disagreement_frames: int = 2
    event_cooldown_s: float = 5.0
    max_storage_mb: int = 1024
    theme: str = "dark"

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "AppSettings":
        s = cls()
        try:
            data: Dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
            names = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k in names:
                    setattr(s, k, v)
        except (OSError, ValueError):
            pass
        return s

    def save(self, path: Path = SETTINGS_FILE) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
