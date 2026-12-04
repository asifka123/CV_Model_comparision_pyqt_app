from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                             QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout)

from core.model_adapter import available_devices
from gui.common import View, muted, set_status, title
from models.model_info import InferenceConfig


class LoadThread(QThread):
    done = pyqtSignal(str, object)
    failed = pyqtSignal(str, str)

    def __init__(self, manager, slot, path, cfg):
        super().__init__()
        self.manager, self.slot, self.path, self.cfg = manager, slot, path, cfg

    def run(self):
        try:
            self.done.emit(self.slot, self.manager.load(self.slot, self.path, self.cfg))
        except Exception as e:
            self.failed.emit(self.slot, str(e))


class SlotPanel(QGroupBox):
    changed = pyqtSignal()

    def __init__(self, slot: str, ctx):
        super().__init__(f"Model {slot}")
        self.slot, self.ctx = slot, ctx
        self.thread = None
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.btn_load, self.btn_reload, self.btn_remove = QPushButton("Load / Replace…"), QPushButton("Reload"), QPushButton("Remove")
        self.btn_load.setObjectName("primary")
        for b in (self.btn_load, self.btn_reload, self.btn_remove):
            row.addWidget(b)
        lay.addLayout(row)
        self.status = QLabel("Not loaded")
        lay.addWidget(self.status)
        form = QFormLayout()
        self.lbl = {k: QLabel("-") for k in ("Name", "Path", "Format", "Task", "Classes", "Input size", "Device", "Load / warm-up")}
        for k, v in self.lbl.items():
            v.setWordWrap(True)
            form.addRow(k + ":", v)
        lay.addLayout(form)
        self.names = QPlainTextEdit()
        self.names.setReadOnly(True)
        self.names.setMaximumHeight(90)
        lay.addWidget(QLabel("Class names"))
        lay.addWidget(self.names)
        cfg = QGroupBox("Inference parameters")
        f = QFormLayout(cfg)
        c = ctx.manager.configs[slot]
        self.conf = QDoubleSpinBox(); self.conf.setRange(0.001, 1); self.conf.setSingleStep(0.05); self.conf.setDecimals(3); self.conf.setValue(c.conf)
        self.iou = QDoubleSpinBox(); self.iou.setRange(0.01, 1); self.iou.setSingleStep(0.05); self.iou.setValue(c.iou)
        self.imgsz = QSpinBox(); self.imgsz.setRange(32, 4096); self.imgsz.setSingleStep(32); self.imgsz.setValue(c.imgsz)
        self.maxdet = QSpinBox(); self.maxdet.setRange(1, 10000); self.maxdet.setValue(c.max_det)
        self.batch = QSpinBox(); self.batch.setRange(1, 128); self.batch.setValue(c.batch_size)
        self.device = QComboBox(); self.device.addItems(available_devices())
        if c.device in available_devices():
            self.device.setCurrentText(c.device)
        for k, w in (("Confidence threshold", self.conf), ("IoU threshold (NMS)", self.iou), ("Image size", self.imgsz),
                     ("Max detections", self.maxdet), ("Device", self.device), ("Batch size (offline)", self.batch)):
            f.addRow(k, w)
        self.btn_apply = QPushButton("Apply parameters")
        f.addRow(self.btn_apply)
        lay.addWidget(cfg)
        self.btn_load.clicked.connect(self.pick)
        self.btn_reload.clicked.connect(self.reload)
        self.btn_remove.clicked.connect(self.remove)
        self.btn_apply.clicked.connect(self.apply)
        self.refresh()

    def config(self) -> InferenceConfig:
        return InferenceConfig(self.conf.value(), self.iou.value(), self.imgsz.value(), self.maxdet.value(),
                               self.device.currentText(), self.batch.value())

    def _guard(self) -> bool:
        if self.ctx.busy:
            QMessageBox.warning(self, "Busy", f"Cannot change models while: {self.ctx.busy}. Stop it first.")
            return False
        return True

    def pick(self):
        if not self._guard():
            return
        p, _ = QFileDialog.getOpenFileName(self, f"Select Model {self.slot}", self.ctx.settings.model_dir,
                                           "YOLO models (*.pt *.onnx)")
        if p:
            self._load(p)

    def _load(self, path):
        set_status(self.status, "Loading…", "warn")
        for b in (self.btn_load, self.btn_reload, self.btn_remove):
            b.setEnabled(False)
        self.thread = LoadThread(self.ctx.manager, self.slot, path, self.config())
        self.thread.done.connect(lambda s, i: self._after(None))
        self.thread.failed.connect(lambda s, e: self._after(e))
        self.thread.start()

    def _after(self, err):
        for b in (self.btn_load, self.btn_reload, self.btn_remove):
            b.setEnabled(True)
        if err:
            QMessageBox.critical(self, "Model could not be loaded", err)
        self.refresh()
        self.changed.emit()

    def reload(self):
        if self._guard() and self.ctx.manager.paths[self.slot]:
            self._load(self.ctx.manager.paths[self.slot])

    def remove(self):
        if self._guard():
            self.ctx.manager.unload(self.slot)
            self.ctx.manager.paths[self.slot] = ""
            self.refresh()
            self.changed.emit()

    def apply(self):
        self.ctx.manager.update_config(self.slot, self.config())
        QMessageBox.information(self, "Parameters", "Confidence / IoU / max detections apply immediately. "
                                "Image size, device and batch size take effect after 'Reload'.")

    def refresh(self):
        info = self.ctx.manager.info(self.slot)
        if info is None:
            set_status(self.status, "Not loaded", "muted")
            for v in self.lbl.values():
                v.setText("-")
            self.names.setPlainText("")
            return
        set_status(self.status, f"✔ {info.status}", "ok")
        vals = [info.name, info.path, info.format, info.task, str(info.num_classes), str(info.imgsz), info.device,
                f"{info.load_time_s:.2f} s / {info.warmup_time_s:.2f} s"]
        for v, t in zip(self.lbl.values(), vals):
            v.setText(t)
        self.names.setPlainText("\n".join(f"{i}: {n}" for i, n in sorted(info.class_names.items())))


class ModelManagerView(View):
    def __init__(self, ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        lay.addWidget(title("Model Manager"))
        lay.addWidget(muted("Load Model A and Model B (Ultralytics .pt or YOLO .onnx). Class names - not IDs - are compared."))
        row = QHBoxLayout()
        self.pa, self.pb = SlotPanel("A", ctx), SlotPanel("B", ctx)
        row.addWidget(self.pa)
        row.addWidget(self.pb)
        lay.addLayout(row, 1)
        box = QGroupBox("Compatibility")
        v = QVBoxLayout(box)
        self.compat = QLabel("Load both models to check compatibility.")
        self.compat.setWordWrap(True)
        v.addWidget(self.compat)
        v.addWidget(muted("Manual class mapping, one per line:  ModelB_class = ModelA_class"))
        self.map_edit = QPlainTextEdit()
        self.map_edit.setMaximumHeight(70)
        v.addWidget(self.map_edit)
        self.btn_map = QPushButton("Apply mapping")
        v.addWidget(self.btn_map)
        lay.addWidget(box)
        self.btn_map.clicked.connect(self.apply_mapping)
        self.pa.changed.connect(self.update_compat)
        self.pb.changed.connect(self.update_compat)

    def apply_mapping(self):
        m = {}
        for line in self.map_edit.toPlainText().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                m[k.strip()] = v.strip()
        self.ctx.manager.user_class_map = m
        self.update_compat()

    def update_compat(self):
        rep = self.ctx.manager.compatibility()
        if rep is None:
            set_status(self.compat, "Load both models to check compatibility.", "muted")
            return
        lines = [f"Task: A={self.ctx.manager.info('A').task}, B={self.ctx.manager.info('B').task}   "
                 f"| same class names: {rep.same_names}   | same order: {rep.same_order}"]
        if rep.mapping:
            lines.append("B→A mapping: " + ", ".join(f"{k}→{v}" for k, v in rep.mapping.items()))
        if rep.unmatched_b:
            lines.append("Unmatched B classes: " + ", ".join(rep.unmatched_b))
        if rep.unmatched_a:
            lines.append("Unmatched A classes: " + ", ".join(rep.unmatched_a))
        lines += ["⚠ " + w for w in rep.warnings]
        set_status(self.compat, "\n".join(lines), "ok" if rep.ok and not rep.warnings else "warn")

    def on_activated(self):
        self.pa.refresh(); self.pb.refresh(); self.update_compat()
