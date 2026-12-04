"""Live comparison worker: latest-frame processing of two models on the SAME camera frame."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from core.camera_manager import LatestFrameBuffer
from core.comparison_engine import ComparisonEngine
from core.event_logger import DisagreementLogger
from core.inference_engine import InferenceEngine
from core.model_adapter import InferenceError
from core.performance_analyzer import LiveStats
from utils.visualization import draw_comparison, draw_predictions


@dataclass
class LiveResult:
    frame_id: int
    timestamp: float
    frame: np.ndarray
    img_a: np.ndarray
    img_b: np.ndarray
    img_cmp: np.ndarray
    stats: dict
    saved_events: list
    out_a: object
    out_b: object
    comparison: object


class LiveComparisonWorker(QThread):
    result = pyqtSignal(object)   # LiveResult
    error = pyqtSignal(str)
    finished_session = pyqtSignal(dict)

    def __init__(self, buffer: LatestFrameBuffer, manager, comparison: ComparisonEngine, mode: str,
                 interval_ms: int = 0, logger: Optional[DisagreementLogger] = None, parent=None):
        super().__init__(parent)
        self.buffer, self.manager, self.comparison, self.mode = buffer, manager, comparison, mode
        self.interval = interval_ms / 1000.0
        self.logger = logger
        self._stop = False
        self._paused = False
        self.stats = LiveStats()

    def stop(self) -> None:
        self._stop = True

    def set_paused(self, p: bool) -> None:
        self._paused = p

    def run(self) -> None:
        a, b = self.manager.adapters["A"], self.manager.adapters["B"]
        if a is None or b is None:
            self.error.emit("Load both models first.")
            return
        engine = InferenceEngine(a, b, self.mode)
        last_id, last_t = -1, 0.0
        try:
            while not self._stop:
                if self._paused:
                    time.sleep(0.05)
                    continue
                pkt = self.buffer.get_newer(last_id, timeout=0.2)   # always the newest frame
                if pkt is None:
                    continue
                last_id = pkt.frame_id
                wait = self.interval - (time.perf_counter() - last_t)
                if wait > 0:
                    time.sleep(wait)
                    pkt = self.buffer.latest() or pkt
                    last_id = pkt.frame_id
                last_t = time.perf_counter()
                # both models get the very same frame object
                oa, ob = engine.run_pair(pkt.frame, pkt.frame_id, pkt.timestamp)
                cmp = self.comparison.compare(oa, ob, pkt.frame_id)
                self.stats.update(oa, ob, cmp)
                img_a = draw_predictions(pkt.frame, oa.predictions, title=f"A  {oa.total_ms:.0f} ms")
                img_b = draw_predictions(pkt.frame, ob.predictions, title=f"B  {ob.total_ms:.0f} ms")
                img_c = draw_comparison(pkt.frame, cmp, title=f"Agreement {cmp.agreement:.0f}%")
                saved = []
                if self.logger is not None:
                    saved = self.logger.process(pkt.frame, pkt.frame_id, pkt.timestamp, oa, ob, cmp, img_a, img_b)
                snap = self.stats.snapshot()
                snap["dropped_frames"] = self.buffer.dropped
                snap["saved_events"] = dict(self.logger.saved) if self.logger else {}
                self.result.emit(LiveResult(pkt.frame_id, pkt.timestamp, pkt.frame, img_a, img_b, img_c,
                                            snap, saved, oa, ob, cmp))
        except InferenceError as e:
            self.error.emit(str(e))
        except Exception as e:
            self.error.emit(f"Live comparison failed: {e}")
        finally:
            engine.close()
            summary = self.stats.snapshot()
            summary["dropped_frames"] = self.buffer.dropped
            if self.logger:
                summary["saved_events"] = dict(self.logger.saved)
                self.logger.close()
            self.finished_session.emit(summary)
