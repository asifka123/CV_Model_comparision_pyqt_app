from __future__ import annotations

import time

from PyQt6.QtCore import QThread, pyqtSignal

from core.camera_manager import LatestFrameBuffer, open_capture
from core.performance_analyzer import RollingRate


class CameraCaptureWorker(QThread):
    """Captures frames into a single-slot buffer, independent of the GUI and of inference."""
    status = pyqtSignal(str)
    error = pyqtSignal(str)
    preview = pyqtSignal(object)      # latest frame (numpy, read-only by convention), throttled ~25 Hz
    fps_updated = pyqtSignal(float)   # measured capture FPS
    opened = pyqtSignal(int, int, float)  # actual width, height, driver-reported fps

    def __init__(self, buffer: LatestFrameBuffer, index: int, width: int, height: int, fps: int, parent=None):
        super().__init__(parent)
        self.buffer, self.index, self.width, self.height, self.fps = buffer, index, width, height, fps
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        cap = open_capture(self.index, self.width, self.height, self.fps)
        try:
            if not cap.isOpened():
                self.error.emit(f"Could not open camera {self.index}. Try 'Refresh' and another index.")
                return
            import cv2
            self.opened.emit(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                             float(cap.get(cv2.CAP_PROP_FPS)))
            self.status.emit(f"Camera {self.index} connected")
            rate, last_prev, last_fps, fails = RollingRate(), 0.0, 0.0, 0
            while not self._stop:
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails > 30:
                        self.error.emit("Camera stopped delivering frames.")
                        break
                    time.sleep(0.02)
                    continue
                fails = 0
                self.buffer.put(frame)
                rate.tick()
                now = time.perf_counter()
                if now - last_prev > 0.04:
                    last_prev = now
                    self.preview.emit(frame)
                if now - last_fps > 0.5:
                    last_fps = now
                    self.fps_updated.emit(rate.rate)
        except Exception as e:  # pragma: no cover - hardware dependent
            self.error.emit(f"Camera error: {e}")
        finally:
            cap.release()  # always release the device
            self.buffer.clear()
            self.status.emit("Camera disconnected")
