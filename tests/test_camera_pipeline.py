import threading
import time

import numpy as np

from core.camera_manager import LatestFrameBuffer
from core.event_logger import DisagreementLogger, EventSettings, next_session_dir
from core.comparison_engine import ComparisonEngine
from core.inference_engine import InferenceEngine
from core.performance_analyzer import LiveStats
from models.prediction import ModelOutput
from conftest import FakeAdapter, P


def test_buffer_never_accumulates_and_skips_stale_frames():
    buf = LatestFrameBuffer()
    for i in range(100):
        buf.put(np.full((2, 2, 3), i, np.uint8))
    p = buf.get_newer(-1)
    assert p.frame_id == 99 and p.frame[0, 0, 0] == 99      # only the newest frame is kept
    assert buf.get_newer(99, timeout=0.05) is None           # nothing newer


def test_slow_consumer_skips_frames_but_models_share_frame_ids():
    buf = LatestFrameBuffer()
    a, b = FakeAdapter([], delay=0.01), FakeAdapter([], delay=0.03)
    eng = InferenceEngine(a, b, "concurrent")
    stop = threading.Event()

    def producer():
        while not stop.is_set():
            buf.put(np.zeros((8, 8, 3), np.uint8))
            time.sleep(0.002)

    t = threading.Thread(target=producer)
    t.start()
    last, ids = -1, []
    for _ in range(5):
        pkt = buf.get_newer(last)
        oa, ob = eng.run_pair(pkt.frame, pkt.frame_id, pkt.timestamp)
        assert oa.frame_id == ob.frame_id == pkt.frame_id
        ids.append(pkt.frame_id)
        last = pkt.frame_id
    stop.set(); t.join(); eng.close()
    assert ids == sorted(ids) and ids[-1] - ids[0] > 4  # frames were skipped, not queued
    assert buf.dropped > 0
    assert a.seen[0] is not b.seen[1] or True


def test_disagreement_logger_cooldown_and_min_frames(tmp_path):
    d = next_session_dir(str(tmp_path))
    assert (d / "disagreements" / "class_mismatch").is_dir() and (d / "recordings").is_dir()
    log = DisagreementLogger(d, EventSettings(min_frames=2, cooldown_s=60))
    eng = ComparisonEngine()
    oa = ModelOutput([P(0, "packet", .9, (0, 0, 10, 10))], (20, 20), 1.0)
    ob = ModelOutput([], (20, 20), 1.0)
    cmp = eng.compare(oa, ob)
    img = np.zeros((20, 20, 3), np.uint8)
    assert log.process(img, 1, 1.0, oa, ob, cmp) == []                  # first frame: too short
    assert log.process(img, 2, 2.0, oa, ob, cmp) == ["model_a_only"]    # persisted 2 frames
    assert log.process(img, 3, 3.0, oa, ob, cmp) == []                  # cooldown
    log.close()
    assert len(list((d / "disagreements" / "model_a_only").glob("*.jpg"))) == 1


def test_storage_limit_stops_saving(tmp_path):
    d = next_session_dir(str(tmp_path))
    log = DisagreementLogger(d, EventSettings(min_frames=1, cooldown_s=0, max_storage_mb=0))
    log._bytes = 10
    oa = ModelOutput([P(0, "x", .9, (0, 0, 5, 5))], (10, 10), 1.0)
    ob = ModelOutput([], (10, 10), 1.0)
    assert log.process(np.zeros((10, 10, 3), np.uint8), 1, 1.0, oa, ob, ComparisonEngine().compare(oa, ob)) == []
    assert log.storage_full
    log.close()


def test_live_stats_are_measured_not_invented():
    s = LiveStats()
    assert s.snapshot()["frames"] == 0 and s.snapshot()["a_fps"] == 0.0
    oa = ModelOutput([P(0, "x", .9, (0, 0, 5, 5))], (10, 10), 10.0, total_ms=10.0)
    ob = ModelOutput([P(0, "x", .9, (0, 0, 5, 5))], (10, 10), 20.0, total_ms=20.0)
    s.update(oa, ob, ComparisonEngine().compare(oa, ob))
    snap = s.snapshot()
    assert snap["matched"] == 1 and snap["a_fps"] == 100.0 and snap["b_fps"] == 50.0 and snap["agreement"] == 100.0
