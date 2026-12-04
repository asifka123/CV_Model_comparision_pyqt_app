"""Camera discovery and a latest-frame buffer (bounded by design: holds ONE frame)."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class FramePacket:
    frame_id: int
    timestamp: float
    frame: np.ndarray  # treated as read-only by every consumer


class LatestFrameBuffer:
    """Single-slot buffer: a new frame replaces the previous one, so a slow consumer
    skips stale frames instead of building an unbounded backlog."""

    def __init__(self):
        self._cv = threading.Condition()
        self._packet: Optional[FramePacket] = None
        self._next_id = 0
        self.dropped = 0

    def put(self, frame: np.ndarray, timestamp: Optional[float] = None) -> int:
        with self._cv:
            fid = self._next_id
            self._next_id += 1
            self._packet = FramePacket(fid, time.time() if timestamp is None else timestamp, frame)
            self._cv.notify_all()
            return fid

    def get_newer(self, last_id: int, timeout: float = 0.5) -> Optional[FramePacket]:
        """Block until a frame with id > last_id exists (or timeout)."""
        with self._cv:
            end = time.monotonic() + timeout
            while self._packet is None or self._packet.frame_id <= last_id:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(left)
            p = self._packet
            if last_id >= 0 and p.frame_id > last_id + 1:
                self.dropped += p.frame_id - last_id - 1  # frames skipped as stale
            return p

    def latest(self) -> Optional[FramePacket]:
        with self._cv:
            return self._packet

    def clear(self) -> None:
        with self._cv:
            self._packet = None


def open_capture(index: int, width: int = 0, height: int = 0, fps: int = 0) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if cap.isOpened():
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def detect_cameras(max_index: int = 6) -> List[Tuple[int, str]]:
    """Probe camera indices. Returns [(index, description)]. Index 0 is NOT assumed correct."""
    found = []
    for i in range(max_index):
        cap = open_capture(i)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    found.append((i, f"Camera {i} ({w}x{h})"))
        finally:
            cap.release()
    return found
