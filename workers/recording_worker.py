from __future__ import annotations

import queue

import cv2
from PyQt6.QtCore import QThread, pyqtSignal


class RecordingWorker(QThread):
    """Writes frames to a video file from a bounded queue (frames are dropped if the disk is slow)."""
    error = pyqtSignal(str)

    def __init__(self, path: str, fps: float, size, parent=None):
        super().__init__(parent)
        self.path, self.fps, self.size = path, max(1.0, fps), size  # size = (w, h)
        self.q: "queue.Queue" = queue.Queue(maxsize=30)
        self._stop = False
        self.written = 0
        self.dropped = 0

    def push(self, frame) -> None:
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if not w.isOpened():
            self.error.emit("Could not open the video file for writing.")
            return
        try:
            while not (self._stop and self.q.empty()):
                try:
                    f = self.q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if (f.shape[1], f.shape[0]) != tuple(self.size):
                    f = cv2.resize(f, self.size)
                w.write(f)
                self.written += 1
        finally:
            w.release()
