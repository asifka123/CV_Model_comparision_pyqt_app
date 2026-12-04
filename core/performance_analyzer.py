from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, List, Sequence

from models.prediction import ModelOutput
from utils.metrics import fps_from_timestamps, summarize_times


def analyze_outputs(outputs: Sequence[ModelOutput]) -> Dict[str, Dict[str, float]]:
    """Per-stage timing statistics (ms) for a list of outputs from one model."""
    return {
        "preprocess": summarize_times([o.preprocess_ms for o in outputs]),
        "inference": summarize_times([o.inference_ms for o in outputs]),
        "postprocess": summarize_times([o.postprocess_ms for o in outputs]),
        "total": summarize_times([o.total_ms for o in outputs]),
    }


class RollingRate:
    """Measured events/second over a sliding time window (never a made-up number)."""

    def __init__(self, window_s: float = 3.0):
        self.window_s = window_s
        self._t: Deque[float] = deque()

    def tick(self, t: float = None) -> None:
        t = time.perf_counter() if t is None else t
        self._t.append(t)
        while self._t and t - self._t[0] > self.window_s:
            self._t.popleft()

    @property
    def rate(self) -> float:
        return fps_from_timestamps(list(self._t))


class LiveStats:
    """Accumulates live-session statistics. Capture FPS, compared-frame FPS and model
    inference FPS are tracked separately; display FPS is measured by the GUI."""

    def __init__(self):
        self.frames = 0
        self.matched = self.a_only = self.b_only = self.class_mismatch = self.low_overlap = 0
        self.agree_sum = 0.0
        self.times_a: List[float] = []
        self.times_b: List[float] = []
        self.pipeline_rate = RollingRate()

    def update(self, out_a: ModelOutput, out_b: ModelOutput, comparison) -> None:
        self.frames += 1
        c = comparison.counts
        self.matched += c["MATCHED"]
        self.a_only += c["MODEL_A_ONLY"]
        self.b_only += c["MODEL_B_ONLY"]
        self.class_mismatch += c["CLASS_MISMATCH"]
        self.low_overlap += c["LOW_OVERLAP"]
        self.agree_sum += comparison.agreement
        self.times_a.append(out_a.total_ms)
        self.times_b.append(out_b.total_ms)
        self.pipeline_rate.tick()

    @property
    def agreement(self) -> float:
        return self.agree_sum / self.frames if self.frames else 0.0

    def snapshot(self) -> Dict[str, float]:
        sa, sb = summarize_times(self.times_a[-200:]), summarize_times(self.times_b[-200:])
        return dict(frames=self.frames, matched=self.matched, a_only=self.a_only, b_only=self.b_only,
                    class_mismatch=self.class_mismatch, low_overlap=self.low_overlap,
                    agreement=self.agreement, a_ms=sa["mean"], b_ms=sb["mean"],
                    a_fps=sa["fps"], b_fps=sb["fps"], pipeline_fps=self.pipeline_rate.rate)
