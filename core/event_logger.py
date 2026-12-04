"""Saves frames where the two models disagree, with cooldown, duration and storage limits."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2
import numpy as np

from models.comparison_result import ALL_DISAGREEMENTS, ComparisonResult
from models.prediction import ModelOutput


def next_session_dir(output_dir: str, prefix: str = "live_session") -> Path:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while (root / f"{prefix}_{n:03d}").exists():
        n += 1
    d = root / f"{prefix}_{n:03d}"
    for sub in ["model_a", "model_b", "original_frames", "recordings", "logs",
                *[f"disagreements/{t}" for t in ALL_DISAGREEMENTS]]:
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def _out_dict(o: ModelOutput) -> dict:
    return {"inference_ms": o.inference_ms, "total_ms": o.total_ms, "predictions": [
        {"class": p.class_name, "conf": round(p.confidence, 4), "box": [round(v, 1) for v in p.box],
         "mask_area": p.mask_area} for p in o.predictions]}


@dataclass
class EventSettings:
    enabled: bool = True
    types: Set[str] = field(default_factory=lambda: set(ALL_DISAGREEMENTS))
    min_frames: int = 2            # disagreement must persist this many consecutive frames
    cooldown_s: float = 5.0        # minimum time between saved events of the same type
    max_storage_mb: int = 1024


class DisagreementLogger:
    def __init__(self, session_dir: Path, settings: EventSettings):
        self.dir = Path(session_dir)
        self.s = settings
        self._streak: Dict[str, int] = {}
        self._last_saved: Dict[str, float] = {}
        self.saved: Dict[str, int] = {t: 0 for t in ALL_DISAGREEMENTS}
        self.storage_full = False
        self._bytes = dir_size_bytes(self.dir)
        self._log = open(self.dir / "logs" / "events.jsonl", "a", encoding="utf-8")

    def process(self, frame: np.ndarray, frame_id: int, timestamp: float, out_a: ModelOutput,
                out_b: ModelOutput, comparison: ComparisonResult,
                ann_a: Optional[np.ndarray] = None, ann_b: Optional[np.ndarray] = None) -> List[str]:
        """Returns the list of disagreement types saved for this frame."""
        current = comparison.disagreement_types
        for t in ALL_DISAGREEMENTS:
            self._streak[t] = self._streak.get(t, 0) + 1 if t in current else 0
        if not self.s.enabled or self.storage_full:
            return []
        now = time.time()
        to_save = [t for t in current if t in self.s.types
                   and self._streak[t] >= self.s.min_frames
                   and now - self._last_saved.get(t, 0.0) >= self.s.cooldown_s]
        if not to_save:
            return []
        if self._bytes > self.s.max_storage_mb * 1024 * 1024:
            self.storage_full = True
            return []
        stem = f"frame_{frame_id:07d}_{int(timestamp * 1000)}"
        self._write(self.dir / "original_frames" / f"{stem}.jpg", frame)
        if ann_a is not None:
            self._write(self.dir / "model_a" / f"{stem}.jpg", ann_a)
        if ann_b is not None:
            self._write(self.dir / "model_b" / f"{stem}.jpg", ann_b)
        meta = {"frame_id": frame_id, "timestamp": timestamp, "types": to_save,
                "counts": comparison.counts, "model_a": _out_dict(out_a), "model_b": _out_dict(out_b)}
        for t in to_save:
            self._write(self.dir / "disagreements" / t / f"{stem}.jpg", frame)
            (self.dir / "disagreements" / t / f"{stem}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            self._last_saved[t] = now
            self.saved[t] += 1
        self._log.write(json.dumps(meta) + "\n")
        self._log.flush()
        return to_save

    def _write(self, path: Path, img: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            buf.tofile(str(path))
            self._bytes += buf.nbytes

    def close(self) -> None:
        try:
            self._log.close()
        except Exception:
            pass
