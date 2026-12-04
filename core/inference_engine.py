"""Runs both models on exactly the same image / camera frame."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple

import numpy as np

from models.prediction import ModelOutput
from .model_adapter import ModelAdapter


class InferenceEngine:
    """mode='sequential': A then B on the same frame (lowest GPU memory pressure).
    mode='concurrent': A and B in parallel threads. Both modes pass the *same* array
    object to both models and tag both outputs with the same frame id/timestamp."""

    def __init__(self, a: ModelAdapter, b: ModelAdapter, mode: str = "sequential"):
        self.a, self.b, self.mode = a, b, mode
        self._pool = ThreadPoolExecutor(max_workers=2) if mode == "concurrent" else None

    def run_pair(self, image: np.ndarray, frame_id: int = 0, timestamp: float = None) -> Tuple[ModelOutput, ModelOutput]:
        ts = time.time() if timestamp is None else timestamp
        if self._pool is not None:
            fa = self._pool.submit(self.a.predict, image)
            fb = self._pool.submit(self.b.predict, image)
            oa, ob = fa.result(), fb.result()
        else:
            oa = self.a.predict(image)
            ob = self.b.predict(image)
        for o in (oa, ob):
            o.frame_id, o.timestamp = frame_id, ts
        return oa, ob

    def run_batch(self, images: List[np.ndarray], first_id: int = 0) -> List[Tuple[ModelOutput, ModelOutput]]:
        if self._pool is not None:
            fa = self._pool.submit(self.a.predict_batch, images)
            fb = self._pool.submit(self.b.predict_batch, images)
            ra, rb = fa.result(), fb.result()
        else:
            ra, rb = self.a.predict_batch(images), self.b.predict_batch(images)
        out = []
        for k, (oa, ob) in enumerate(zip(ra, rb)):
            oa.frame_id = ob.frame_id = first_id + k
            out.append((oa, ob))
        return out

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
