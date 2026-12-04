"""Runs the real Qt live worker against fake models and a synthetic frame source (no camera)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PyQt6")


def test_live_worker_processes_latest_frames_and_shuts_down(tmp_path):
    from PyQt6.QtCore import QCoreApplication
    from core.camera_manager import LatestFrameBuffer
    from core.comparison_engine import ComparisonEngine
    from core.event_logger import DisagreementLogger, EventSettings, next_session_dir
    from core.model_manager import ModelManager
    from workers.comparison_worker import LiveComparisonWorker
    from conftest import FakeAdapter, P

    app = QCoreApplication.instance() or QCoreApplication([])
    mgr = ModelManager()
    mgr.adapters["A"] = FakeAdapter([P(0, "packet", .9, (0, 0, 10, 10))], delay=0.005)
    mgr.adapters["B"] = FakeAdapter([], delay=0.02)
    buf = LatestFrameBuffer()
    d = next_session_dir(str(tmp_path))
    log = DisagreementLogger(d, EventSettings(min_frames=1, cooldown_s=0))
    w = LiveComparisonWorker(buf, mgr, ComparisonEngine(), "concurrent", 0, log)
    got, summary = [], []
    w.result.connect(got.append)
    w.finished_session.connect(summary.append)
    stop = threading.Event()

    def cam():
        while not stop.is_set():
            buf.put(np.zeros((32, 32, 3), np.uint8))
            time.sleep(0.003)

    t = threading.Thread(target=cam); t.start()
    w.start()
    end = time.time() + 1.5
    while time.time() < end:
        app.processEvents(); time.sleep(0.01)
    stop.set(); t.join()
    w.stop(); assert w.wait(5000)
    app.processEvents()
    assert got and summary
    ids = [r.frame_id for r in got]
    assert ids == sorted(set(ids))                          # in order, never repeated
    assert ids[-1] - ids[0] > len(ids)                      # stale frames were skipped
    assert all(r.out_a.frame_id == r.out_b.frame_id == r.frame_id for r in got)  # same frame for both
    assert summary[0]["frames"] == len(got) and summary[0]["agreement"] == 0.0
    assert len(list((d / "disagreements" / "model_a_only").glob("*.jpg"))) >= 1
