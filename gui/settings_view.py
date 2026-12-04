from __future__ import annotations

from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                             QLineEdit, QMessageBox, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from core.model_adapter import available_devices
from gui.common import View, muted, title
from models.comparison_result import ALL_DISAGREEMENTS


class SettingsView(View):
    def __init__(self, ctx, on_theme):
        super().__init__(ctx)
        self.on_theme = on_theme
        outer = QVBoxLayout(self)
        outer.addWidget(title("Settings"))
        sc = QScrollArea(); sc.setWidgetResizable(True)
        host = QWidget(); lay = QVBoxLayout(host)
        sc.setWidget(host)
        outer.addWidget(sc, 1)
        s = ctx.settings
        self.w = {}

        def dir_row(key, label):
            e = QLineEdit(getattr(s, key)); b = QPushButton("Browse…")
            b.clicked.connect(lambda: e.setText(QFileDialog.getExistingDirectory(self, label, e.text()) or e.text()))
            r = QHBoxLayout(); r.addWidget(e, 1); r.addWidget(b)
            self.w[key] = e
            return r

        def dspin(key, lo, hi, step=0.05, dec=2):
            x = QDoubleSpinBox(); x.setRange(lo, hi); x.setSingleStep(step); x.setDecimals(dec); x.setValue(getattr(s, key)); self.w[key] = x; return x

        def ispin(key, lo, hi, suffix=""):
            x = QSpinBox(); x.setRange(lo, hi); x.setValue(getattr(s, key)); x.setSuffix(suffix); self.w[key] = x; return x

        g1 = QGroupBox("Folders"); f = QFormLayout(g1)
        f.addRow("Default model directory", dir_row("model_dir", "Model directory"))
        f.addRow("Default dataset directory", dir_row("dataset_dir", "Dataset directory"))
        f.addRow("Default output directory", dir_row("output_dir", "Output directory"))
        lay.addWidget(g1)
        g2 = QGroupBox("Inference defaults (applied to newly loaded models)"); f = QFormLayout(g2)
        f.addRow("Confidence threshold", dspin("conf", 0.001, 1, 0.05, 3)); f.addRow("IoU threshold", dspin("iou", 0.01, 1))
        f.addRow("Image size", ispin("imgsz", 32, 4096)); f.addRow("Max detections", ispin("max_det", 1, 10000))
        f.addRow("Batch size (offline)", ispin("batch_size", 1, 128))
        dev = QComboBox(); dev.addItems(available_devices()); dev.setCurrentText(s.device if s.device in available_devices() else "cpu"); self.w["device"] = dev
        f.addRow("Device (GPU selection)", dev)
        mode = QComboBox(); mode.addItems(["sequential", "concurrent"]); mode.setCurrentText(s.execution_mode); self.w["execution_mode"] = mode
        f.addRow("Execution mode", mode)
        lay.addWidget(g2)
        g3 = QGroupBox("Comparison thresholds"); f = QFormLayout(g3)
        f.addRow("Matching IoU (MATCHED)", dspin("match_iou", 0.05, 0.99)); f.addRow("Low-overlap IoU floor", dspin("low_overlap_iou", 0.01, 0.9))
        f.addRow("Mask difference IoU", dspin("mask_diff_iou", 0.05, 0.99)); f.addRow("Ground-truth IoU", dspin("gt_iou", 0.1, 0.99))
        lay.addWidget(g3)
        g4 = QGroupBox("Camera"); f = QFormLayout(g4)
        f.addRow("Camera index", ispin("camera_index", 0, 20)); f.addRow("Width", ispin("camera_width", 160, 7680))
        f.addRow("Height", ispin("camera_height", 120, 4320)); f.addRow("Camera FPS", ispin("camera_fps", 1, 240))
        f.addRow("Frame processing interval", ispin("frame_interval_ms", 0, 5000, " ms"))
        lay.addWidget(g4)
        g5 = QGroupBox("Disagreement collection"); f = QFormLayout(g5)
        cb = QCheckBox("Save disagreement frames during live sessions"); cb.setChecked(s.save_disagreements); self.w["save_disagreements"] = cb
        f.addRow(cb)
        self.types = {}
        for t in ALL_DISAGREEMENTS:
            c = QCheckBox(t.replace("_", " ")); c.setChecked(t in s.disagreement_types); self.types[t] = c; f.addRow(c)
        f.addRow("Minimum duration (consecutive frames)", ispin("min_disagreement_frames", 1, 1000))
        f.addRow("Cooldown between events (s)", dspin("event_cooldown_s", 0, 3600, 1, 1))
        f.addRow("Maximum storage (MB)", ispin("max_storage_mb", 1, 1000000))
        lay.addWidget(g5)
        g6 = QGroupBox("Appearance"); f = QFormLayout(g6)
        th = QComboBox(); th.addItems(["dark", "light"]); th.setCurrentText(s.theme); self.w["theme"] = th
        f.addRow("Theme", th)
        lay.addWidget(g6)
        lay.addStretch(1)
        row = QHBoxLayout()
        b = QPushButton("Save settings"); b.setObjectName("primary"); b.clicked.connect(self.save)
        row.addWidget(b); row.addWidget(muted("Saved to ~/.cv_model_comparator/settings.json")); row.addStretch(1)
        outer.addLayout(row)

    def save(self):
        s = self.ctx.settings
        for k, w in self.w.items():
            if isinstance(w, QLineEdit): v = w.text()
            elif isinstance(w, QComboBox): v = w.currentText()
            elif isinstance(w, QCheckBox): v = w.isChecked()
            else: v = w.value()
            setattr(s, k, v)
        s.disagreement_types = [t for t, c in self.types.items() if c.isChecked()]
        s.save()
        self.on_theme(s.theme)
        QMessageBox.information(self, "Settings", "Saved. Inference defaults apply to models loaded from now on.")
