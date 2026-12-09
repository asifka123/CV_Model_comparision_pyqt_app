from __future__ import annotations

import time
from pathlib import Path

import cv2
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                             QMessageBox, QPushButton, QSpinBox, QVBoxLayout)

from core.camera_manager import LatestFrameBuffer, detect_cameras
from core.comparison_engine import ComparisonConfig, ComparisonEngine
from core.event_logger import DisagreementLogger, EventSettings, next_session_dir
from core.performance_analyzer import RollingRate
from gui.comparison_viewer import ImageView, link_views
from gui.common import View, muted, set_status, title
from utils.file_utils import timestamp_str
from utils.image_utils import imwrite
from workers.camera_worker import CameraCaptureWorker
from workers.comparison_worker import LiveComparisonWorker
from workers.recording_worker import RecordingWorker

RESOLUTIONS = ["640x480", "1280x720", "1920x1080"]


class LiveCameraView(View):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.buffer = LatestFrameBuffer()
        self.cam = self.cmp = self.rec = None
        self.session_dir = None
        self.last = None
        self.cap_fps = 0.0
        self.display_rate = RollingRate()
        self.paused = False
        lay = QVBoxLayout(self)
        lay.addWidget(title("Live Camera Comparison"))
        s = ctx.settings
        row = QHBoxLayout()
        self.cam_box = QComboBox()
        self.b_refresh = QPushButton("Refresh cameras")
        self.res = QComboBox(); self.res.addItems(RESOLUTIONS)
        cur = f"{s.camera_width}x{s.camera_height}"
        if cur not in RESOLUTIONS:
            self.res.addItem(cur)
        self.res.setCurrentText(cur)
        self.fps = QSpinBox(); self.fps.setRange(1, 240); self.fps.setValue(s.camera_fps)
        self.interval = QSpinBox(); self.interval.setRange(0, 5000); self.interval.setSuffix(" ms"); self.interval.setValue(s.frame_interval_ms)
        self.mode = QComboBox(); self.mode.addItems(["sequential", "concurrent"]); self.mode.setCurrentText(s.execution_mode)
        for lbl, w in (("Camera", self.cam_box), (None, self.b_refresh), ("Resolution", self.res), ("FPS", self.fps),
                       ("Min. frame interval", self.interval), ("Execution", self.mode)):
            if lbl:
                row.addWidget(QLabel(lbl))
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)
        row2 = QHBoxLayout()
        self.b_start, self.b_stop = QPushButton("Start camera"), QPushButton("Stop camera")
        self.b_pause, self.b_shot, self.b_rec = QPushButton("Pause processing"), QPushButton("Screenshot"), QPushButton("Record video")
        self.b_roi, self.b_clear_roi = QPushButton("Draw ROI"), QPushButton("Clear ROI")
        self.b_roi.setCheckable(True)
        self.b_clear_roi.setEnabled(False)
        self.b_start.setObjectName("primary")
        self.cb_save = QCheckBox("Save disagreements")
        self.cb_save.setChecked(s.save_disagreements)
        for b in (self.b_start, self.b_stop, self.b_pause, self.b_shot, self.b_rec, self.b_roi, self.b_clear_roi, self.cb_save):
            row2.addWidget(b)
        self.status = QLabel("Camera stopped")
        row2.addWidget(self.status, 1)
        lay.addLayout(row2)
        views = QHBoxLayout()
        self.v_a, self.v_b, self.v_c = ImageView(), ImageView(), ImageView()
        for t, v in (("Model A", self.v_a), ("Model B", self.v_b), ("Comparison", self.v_c)):
            col = QVBoxLayout(); col.addWidget(QLabel(t)); col.addWidget(v, 1); views.addLayout(col, 1)
        link_views([self.v_a, self.v_b, self.v_c])
        lay.addLayout(views, 4)
        box = QGroupBox("Live statistics (all measured)")
        g = QGridLayout(box)
        self.st = {}
        names = ["Camera capture FPS", "Compared-frame FPS", "Display FPS", "Model A inference ms", "Model B inference ms",
                 "Model A inference FPS", "Model B inference FPS", "Frames processed", "Frames skipped (stale)",
                 "Matched", "Model A only", "Model B only", "Class mismatches", "Low overlap", "Agreement %", "Events saved"]
        for i, n in enumerate(names):
            g.addWidget(QLabel(n + ":"), i // 4, (i % 4) * 2)
            l = QLabel("-"); self.st[n] = l
            g.addWidget(l, i // 4, (i % 4) * 2 + 1)
        lay.addWidget(box)
        lay.addWidget(muted("Both models always receive the same captured frame. When processing is slower than "
                            "the camera, stale frames are skipped instead of queued. Agreement is not accuracy."))
        self.b_refresh.clicked.connect(self.refresh_cameras)
        self.b_start.clicked.connect(self.start)
        self.b_stop.clicked.connect(self.stop)
        self.b_pause.clicked.connect(self.toggle_pause)
        self.b_shot.clicked.connect(self.screenshot)
        self.b_rec.clicked.connect(self.toggle_record)
        self.b_roi.toggled.connect(self._toggle_roi_mode)
        self.b_clear_roi.clicked.connect(self._clear_roi)
        for v in (self.v_a, self.v_b, self.v_c):
            v.roi_changed.connect(self._on_roi_changed)
        self._enable(False)
        self.refresh_cameras()
        self.ui_timer = QTimer(self)

    def _enable(self, running: bool):
        self.b_start.setEnabled(not running)
        for b in (self.b_stop, self.b_pause, self.b_shot, self.b_rec):
            b.setEnabled(running)

    def refresh_cameras(self):
        self.cam_box.clear()
        if self.cam is not None:
            QMessageBox.information(self, "Cameras", "Stop the camera before refreshing the list.")
            return
        cams = detect_cameras()
        for i, d in cams:
            self.cam_box.addItem(d, i)
        if not cams:
            self.cam_box.addItem("No camera detected (index 0)", 0)
            set_status(self.status, "No camera detected - you can still try an index manually via Settings.", "warn")
        else:
            idx = self.cam_box.findData(self.ctx.settings.camera_index)
            self.cam_box.setCurrentIndex(max(idx, 0))

    # ---------- start / stop
    def start(self):
        if self.cam is not None or (self.ctx.busy and "live" not in self.ctx.busy):
            QMessageBox.warning(self, "Busy", f"Models are in use: {self.ctx.busy}" if self.ctx.busy else "Already running.")
            return
        w, h = map(int, self.res.currentText().split("x"))
        self.buffer = LatestFrameBuffer()
        self.session_dir = next_session_dir(self.ctx.settings.output_dir)
        self.cam = CameraCaptureWorker(self.buffer, self.cam_box.currentData() or 0, w, h, self.fps.value())
        self.cam.error.connect(self._cam_error)
        self.cam.status.connect(lambda t: set_status(self.status, t, "ok"))
        self.cam.preview.connect(self._preview)
        self.cam.fps_updated.connect(self._cap_fps)
        self.cam.start()
        m = self.ctx.manager
        if m.both_loaded:
            s = self.ctx.settings
            comp = ComparisonEngine(ComparisonConfig(s.match_iou, s.low_overlap_iou, s.mask_diff_iou), m.class_map_b_to_a())
            logger = DisagreementLogger(self.session_dir, EventSettings(
                self.cb_save.isChecked(), set(s.disagreement_types), s.min_disagreement_frames, s.event_cooldown_s, s.max_storage_mb))
            self.cmp = LiveComparisonWorker(self.buffer, m, comp, self.mode.currentText(), self.interval.value(), logger)
            self.cmp.result.connect(self._result)
            self.cmp.error.connect(self._cmp_error)
            self.cmp.finished_session.connect(self._session_done)
            self.ctx.busy = "live comparison running"
            self.ctx.session_name = self.session_dir.name
            self.cmp.start()
        else:
            QMessageBox.information(self, "Preview only", "Only one or no model is loaded - showing the camera preview. "
                                    "Load both models in the Model Manager to compare them.")
            self.ctx.session_name = "Camera preview"
        self.paused = False
        self.b_pause.setText("Pause processing")
        self._enable(True)

    def stop(self):
        self._stop_recording()
        if self.cmp is not None:
            self.cmp.stop(); self.cmp.wait(10000)
        if self.cam is not None:
            self.cam.stop(); self.cam.wait(5000)
        self.cam = self.cmp = None
        self.ctx.busy = ""
        self._enable(False)
        set_status(self.status, "Camera stopped", "")

    def _session_done(self, summary):
        c, m = self.ctx, self.ctx.manager
        c.live_summary = summary
        c.last_session_dir = str(self.session_dir)
        if summary.get("frames"):
            c.db.add_session("live", m.paths["A"], m.paths["B"], f"camera {self.cam_box.currentData()} {self.res.currentText()}",
                             summary["frames"], {"A": m.configs["A"].to_dict(), "B": m.configs["B"].to_dict(),
                                                 "execution": self.mode.currentText(), "interval_ms": self.interval.value()},
                             {k: summary[k] for k in ("a_ms", "b_ms", "a_fps", "b_fps", "pipeline_fps")}, summary,
                             str(self.session_dir))

    def _cam_error(self, msg):
        QMessageBox.warning(self, "Camera", msg)
        self.stop()

    def _cmp_error(self, msg):
        QMessageBox.warning(self, "Live comparison", msg)
        self.stop()

    # ---------- display
    def _preview(self, frame):
        if self.cmp is None or self.last is None:
            self.v_c.set_image(frame)

    def _cap_fps(self, f):
        self.cap_fps = f
        self.st["Camera capture FPS"].setText(f"{f:.1f}")

    def _result(self, r):
        self.last = r
        self.display_rate.tick()
        self.v_a.set_image(r.img_a); self.v_b.set_image(r.img_b); self.v_c.set_image(r.img_cmp)
        s = r.stats
        vals = {"Compared-frame FPS": f"{s['pipeline_fps']:.1f}", "Display FPS": f"{self.display_rate.rate:.1f}",
                "Model A inference ms": f"{s['a_ms']:.1f}", "Model B inference ms": f"{s['b_ms']:.1f}",
                "Model A inference FPS": f"{s['a_fps']:.1f}", "Model B inference FPS": f"{s['b_fps']:.1f}",
                "Frames processed": str(s["frames"]), "Frames skipped (stale)": str(s["dropped_frames"]),
                "Matched": str(s["matched"]), "Model A only": str(s["a_only"]), "Model B only": str(s["b_only"]),
                "Class mismatches": str(s["class_mismatch"]), "Low overlap": str(s["low_overlap"]),
                "Agreement %": f"{s['agreement']:.1f}", "Events saved": str(sum(s["saved_events"].values()))}
        for k, v in vals.items():
            self.st[k].setText(v)
        if self.rec is not None:
            self.rec.push(cv2.hconcat([r.img_a, r.img_b, r.img_cmp]))

    # ---------- actions
    def toggle_pause(self):
        self.paused = not self.paused
        if self.cmp:
            self.cmp.set_paused(self.paused)
        self.b_pause.setText("Resume processing" if self.paused else "Pause processing")

    def screenshot(self):
        d = self.session_dir
        if d is None:
            return
        pkt = self.buffer.latest()
        stem = f"screenshot_{timestamp_str()}"
        if self.last is not None:
            imwrite(str(d / "original_frames" / f"{stem}.jpg"), self.last.frame)
            imwrite(str(d / "original_frames" / f"{stem}_comparison.jpg"), cv2.hconcat([self.last.img_a, self.last.img_b, self.last.img_cmp]))
        elif pkt is not None:
            imwrite(str(d / "original_frames" / f"{stem}.jpg"), pkt.frame)
        set_status(self.status, f"Screenshot saved in {d / 'original_frames'}", "ok")

    def toggle_record(self):
        if self.rec is not None:
            self._stop_recording()
            return
        if self.last is None:
            QMessageBox.information(self, "Record", "Recording stores the comparison panels; start the camera with both models loaded first.")
            return
        h, w = self.last.img_a.shape[:2]
        fps = max(1.0, self.last.stats["pipeline_fps"] or 10.0)  # measured rate of compared frames
        path = str(self.session_dir / "recordings" / f"comparison_{timestamp_str()}.mp4")
        self.rec = RecordingWorker(path, fps, (w * 3, h))
        self.rec.error.connect(lambda e: QMessageBox.warning(self, "Recording", e))
        self.rec.start()
        self.b_rec.setText("Stop recording")

    def _stop_recording(self):
        if self.rec is not None:
            self.rec.stop(); self.rec.wait(10000)
            set_status(self.status, f"Video saved: {Path(self.rec.path).name} ({self.rec.written} frames)", "ok")
            self.rec = None
        self.b_rec.setText("Record video")

    def _toggle_roi_mode(self, enabled: bool):
        for v in (self.v_a, self.v_b, self.v_c):
            v.set_roi_mode(enabled)

    def _on_roi_changed(self, rect):
        for v in (self.v_a, self.v_b, self.v_c):
            v.set_roi(rect)
        self.b_clear_roi.setEnabled(rect is not None)

    def _clear_roi(self):
        self._on_roi_changed(None)

    def shutdown(self):
        self.stop()
