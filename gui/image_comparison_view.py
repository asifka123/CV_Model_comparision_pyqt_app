from __future__ import annotations

from pathlib import Path
from typing import List

from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView,
                             QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
                             QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout,
                             QWidget, QAbstractItemView)

from core.comparison_engine import ComparisonConfig
from core.dataset_loader import IMAGE_EXTS, list_images, read_image
from core.regression_detector import detect_regressions
from gui.comparison_viewer import ComparisonViewer
from gui.common import View, muted, title
from utils.image_utils import bgr_to_qpixmap, make_thumbnail
from workers.inference_worker import BatchComparisonWorker
from workers.report_worker import ReportWorker


class ImageComparisonView(View):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.paths: List[str] = []
        self.worker = None
        self.regressions = []
        self._thumb_queue: List[str] = []
        lay = QVBoxLayout(self)
        lay.addWidget(title("Image Comparison"))
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_images_tab(), "Images")
        self.tabs.addTab(self._build_results_tab(), "Results")
        self.viewer = ComparisonViewer()
        self.tabs.addTab(self.viewer, "Viewer")
        self.tabs.addTab(self._build_regression_tab(), "Regression review")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._load_thumbs)

    # ---------- images tab
    def _build_images_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.b_add, self.b_folder, self.b_ds = QPushButton("Add images…"), QPushButton("Add folder…"), QPushButton("Labelled dataset…")
        self.b_rm, self.b_clear = QPushButton("Remove selected"), QPushButton("Clear all")
        for b in (self.b_add, self.b_folder, self.b_ds, self.b_rm, self.b_clear):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.grid = QListWidget()
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setIconSize(QSize(96, 96))
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setGridSize(QSize(120, 130))
        self.grid.setWordWrap(True)
        lay.addWidget(self.grid, 1)
        gt = QGroupBox("Ground-truth evaluation (optional)")
        g = QHBoxLayout(gt)
        self.cb_gt = QCheckBox("Evaluate both models against YOLO labels")
        self.labels_edit = QLineEdit()
        self.labels_edit.setPlaceholderText("Labels folder (empty = auto-detect next to images)")
        self.b_labels = QPushButton("Browse…")
        self.gt_iou = QDoubleSpinBox(); self.gt_iou.setRange(0.1, 0.99); self.gt_iou.setSingleStep(0.05)
        self.gt_iou.setValue(self.ctx.settings.gt_iou)
        for x in (self.cb_gt, self.labels_edit, self.b_labels, QLabel("IoU"), self.gt_iou):
            g.addWidget(x)
        lay.addWidget(gt)
        lay.addWidget(muted("Tip: precision/recall/mAP depend on the confidence threshold used for inference. "
                            "Use a low threshold (e.g. 0.001) in Model Manager for standard mAP numbers."))
        run = QHBoxLayout()
        self.mode = QComboBox(); self.mode.addItems(["sequential", "concurrent"])
        self.mode.setCurrentText(self.ctx.settings.execution_mode)
        self.b_start, self.b_cancel = QPushButton("Start comparison"), QPushButton("Cancel")
        self.b_start.setObjectName("primary")
        self.b_cancel.setEnabled(False)
        for x in (QLabel("Execution:"), self.mode, self.b_start, self.b_cancel):
            run.addWidget(x)
        run.addStretch(1)
        lay.addLayout(run)
        self.bar = QProgressBar()
        self.prog_lbl = QLabel("Total: 0   Processed: 0   Remaining: 0   Current: -")
        lay.addWidget(self.bar)
        lay.addWidget(self.prog_lbl)
        self.b_add.clicked.connect(self.add_files)
        self.b_folder.clicked.connect(self.add_folder)
        self.b_ds.clicked.connect(self.add_dataset)
        self.b_rm.clicked.connect(self.remove_selected)
        self.b_clear.clicked.connect(self.clear)
        self.b_labels.clicked.connect(lambda: self.labels_edit.setText(
            QFileDialog.getExistingDirectory(self, "Labels folder", self.ctx.settings.dataset_dir) or self.labels_edit.text()))
        self.b_start.clicked.connect(self.start)
        self.b_cancel.clicked.connect(lambda: self.worker and self.worker.cancel())
        return w

    def _build_results_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setMaximumHeight(170)
        self.summary.setPlaceholderText("Summary appears here after a comparison.")
        lay.addWidget(self.summary)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["File", "A det.", "B det.", "A ms", "B ms", "Agreement %", "Disagreements"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self._open_row)
        lay.addWidget(self.table, 1)
        lay.addWidget(muted("Double-click a row to open it in the viewer."))
        return w

    def _build_regression_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.cls_filter = QComboBox(); self.cls_filter.addItem("All classes")
        self.b_open_reg, self.b_export_reg = QPushButton("Open in viewer"), QPushButton("Export regression examples…")
        for x in (QLabel("Class:"), self.cls_filter, self.b_open_reg, self.b_export_reg):
            top.addWidget(x)
        top.addStretch(1)
        lay.addLayout(top)
        lay.addWidget(muted("Model B is treated as the candidate. Without ground truth these are disagreements "
                            "(potential regressions), not confirmed errors."))
        self.reg_table = QTableWidget(0, 4)
        self.reg_table.setHorizontalHeaderLabels(["File", "Kind", "Detail", "Index"])
        self.reg_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.reg_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.reg_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        lay.addWidget(self.reg_table, 1)
        self.cls_filter.currentIndexChanged.connect(self._fill_regressions)
        self.b_open_reg.clicked.connect(self._open_regression)
        self.reg_table.cellDoubleClicked.connect(lambda *_: self._open_regression())
        self.b_export_reg.clicked.connect(self._export_regressions)
        return w

    # ---------- image list handling
    def _add_paths(self, new: List[str]):
        have = set(self.paths)
        for p in new:
            if p not in have:
                self.paths.append(p)
                have.add(p)
                it = QListWidgetItem(Path(p).name)
                it.setData(Qt.ItemDataRole.UserRole, p)
                self.grid.addItem(it)
                self._thumb_queue.append(p)
        self.ctx.dataset_status = f"{len(self.paths)} image(s)"
        if not self.timer.isActive():
            self.timer.start(15)

    def _load_thumbs(self):
        for _ in range(6):  # lazily, so large folders don't block the GUI
            if not self._thumb_queue:
                self.timer.stop()
                return
            p = self._thumb_queue.pop(0)
            img = read_image(p)
            if img is None:
                continue
            pm = bgr_to_qpixmap(make_thumbnail(img))
            for i in range(self.grid.count()):
                it = self.grid.item(i)
                if it.data(Qt.ItemDataRole.UserRole) == p:
                    it.setIcon(QIcon(pm))
                    break

    def add_files(self):
        exts = " ".join("*" + e for e in sorted(IMAGE_EXTS))
        fs, _ = QFileDialog.getOpenFileNames(self, "Select images", self.ctx.settings.dataset_dir, f"Images ({exts})")
        self._add_paths(fs)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Select image folder", self.ctx.settings.dataset_dir)
        if d:
            self._add_paths(list_images(d))

    def add_dataset(self):
        d = QFileDialog.getExistingDirectory(self, "Select YOLO dataset (folder with images/ and labels/ or images split)",
                                             self.ctx.settings.dataset_dir)
        if not d:
            return
        imgs = list_images(d)
        self._add_paths(imgs)
        self.cb_gt.setChecked(True)
        if not imgs:
            QMessageBox.information(self, "Dataset", "No images found in that folder.")

    def remove_selected(self):
        sel = {it.data(Qt.ItemDataRole.UserRole) for it in self.grid.selectedItems()}
        for it in self.grid.selectedItems():
            self.grid.takeItem(self.grid.row(it))
        self.paths = [p for p in self.paths if p not in sel]
        self._thumb_queue = [p for p in self._thumb_queue if p not in sel]
        self.ctx.dataset_status = f"{len(self.paths)} image(s)" if self.paths else "No dataset"

    def clear(self):
        self.grid.clear(); self.paths.clear(); self._thumb_queue.clear()
        self.ctx.dataset_status = "No dataset"

    # ---------- run
    def start(self):
        m = self.ctx.manager
        if not m.both_loaded:
            QMessageBox.warning(self, "Models", "Load Model A and Model B in the Model Manager first.")
            return
        if not self.paths:
            QMessageBox.warning(self, "Images", "Add at least one image.")
            return
        if self.ctx.busy:
            QMessageBox.warning(self, "Busy", f"Models are in use: {self.ctx.busy}")
            return
        rep = m.compatibility()
        if rep and not rep.task_match:
            if QMessageBox.question(self, "Task mismatch", "\n".join(rep.warnings) + "\n\nContinue anyway?") != QMessageBox.StandardButton.Yes:
                return
        if rep and rep.needs_manual_mapping:
            if QMessageBox.question(self, "Class definitions differ",
                                    "Some classes cannot be matched by name; they will appear as one-sided "
                                    "disagreements. Configure a mapping in Model Manager, or continue?") != QMessageBox.StandardButton.Yes:
                return
        s = self.ctx.settings
        cfg = ComparisonConfig(s.match_iou, s.low_overlap_iou, s.mask_diff_iou, False)
        self.worker = BatchComparisonWorker(m, list(self.paths), cfg, self.mode.currentText(), self.cb_gt.isChecked(),
                                            self.labels_edit.text() or None, self.gt_iou.value())
        self.worker.progress.connect(self._progress)
        self.worker.finished_ok.connect(self._finished)
        self.worker.error.connect(lambda e: QMessageBox.warning(self, "Comparison", e))
        self.ctx.busy = "image comparison running"
        self.ctx.session_name = f"Image comparison ({len(self.paths)} images)"
        self._set_running(True)
        self.bar.setValue(0)
        self.worker.start()

    def _set_running(self, r: bool):
        self.b_start.setEnabled(not r)
        self.b_cancel.setEnabled(r)

    def _progress(self, done, total, name):
        self.bar.setValue(int(100 * done / max(total, 1)))
        self.prog_lbl.setText(f"Total: {total}   Processed: {done}   Remaining: {total - done}   Current: {name}   "
                              f"({100 * done / max(total, 1):.0f}%)")

    def _finished(self, results, evals, cancelled):
        self.ctx.busy = ""
        self._set_running(False)
        self.worker = None
        if not results:
            return
        c = self.ctx
        c.image_results, c.evaluations = results, evals
        self.regressions = detect_regressions(results, evals.get("A"), evals.get("B")) if evals else detect_regressions(results)
        self._fill_results(cancelled)
        self.viewer.set_results(results)
        self._fill_regressions()
        self._save_history(cancelled)
        self.tabs.setCurrentIndex(1)

    def _fill_results(self, cancelled):
        rs, ev = self.ctx.image_results, self.ctx.evaluations
        ag = sum(r.comparison.agreement for r in rs) / len(rs)
        dis = sum(r.comparison.has_disagreement for r in rs)
        ta = sum(r.out_a.inference_ms for r in rs) / len(rs)
        tb = sum(r.out_b.inference_ms for r in rs) / len(rs)
        lines = [f"{'CANCELLED - partial results. ' if cancelled else ''}Images compared: {len(rs)}",
                 f"Mean agreement: {ag:.1f}%   Images with disagreements: {dis}",
                 f"Mean inference time: A {ta:.1f} ms ({1000 / max(ta, 1e-9):.1f} FPS)   B {tb:.1f} ms ({1000 / max(tb, 1e-9):.1f} FPS)",
                 "No ground truth: only agreement, confidence and speed are reported (no accuracy claims)." if not ev else ""]
        for slot, e in ev.items():
            lines.append(f"Model {slot} [{e.iou_type} IoU≥{e.iou_threshold}, conf≥{e.conf_threshold}]: P={e.precision:.3f} R={e.recall:.3f} "
                         f"F1={e.f1:.3f} mAP50={e.map50:.3f} mAP50-95={e.map50_95:.3f} (TP {e.tp}/FP {e.fp}/FN {e.fn})"
                         + (f"  maskP={e.mask_precision:.3f} maskR={e.mask_recall:.3f}" if e.mask_precision is not None else ""))
            if e.note:
                lines.append("  note: " + e.note)
        self.summary.setPlainText("\n".join(l for l in lines if l))
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rs))
        for row, r in enumerate(rs):
            vals = [Path(r.path).name, len(r.out_a.predictions), len(r.out_b.predictions), round(r.out_a.inference_ms, 2),
                    round(r.out_b.inference_ms, 2), round(r.comparison.agreement, 1), ", ".join(sorted(r.comparison.disagreement_types))]
            for col, v in enumerate(vals):
                it = QTableWidgetItem()
                it.setData(Qt.ItemDataRole.DisplayRole, v)
                it.setData(Qt.ItemDataRole.UserRole, r.index)
                self.table.setItem(row, col, it)
        self.table.setSortingEnabled(True)

    def _open_row(self, row, _col):
        idx = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        self.viewer.show_index(idx)
        self.tabs.setCurrentIndex(2)

    def _fill_regressions(self):
        cls = self.cls_filter.currentText()
        names = sorted({c for r in self.regressions for c in r.classes})
        if self.cls_filter.count() - 1 != len(names):
            self.cls_filter.blockSignals(True)
            self.cls_filter.clear(); self.cls_filter.addItem("All classes"); self.cls_filter.addItems(names)
            self.cls_filter.setCurrentText(cls if cls in names else "All classes")
            self.cls_filter.blockSignals(False)
        cls = self.cls_filter.currentText()
        shown = [r for r in self.regressions if cls == "All classes" or cls in r.classes]
        self.reg_table.setRowCount(len(shown))
        for row, r in enumerate(shown):
            for col, v in enumerate([Path(r.path).name, r.kind, r.detail, r.index]):
                self.reg_table.setItem(row, col, QTableWidgetItem(str(v)))

    def _open_regression(self):
        row = self.reg_table.currentRow()
        if row >= 0:
            self.viewer.show_index(int(self.reg_table.item(row, 3).text()))
            self.tabs.setCurrentIndex(2)

    def _export_regressions(self):
        if not self.regressions:
            QMessageBox.information(self, "Export", "No regression examples to export.")
            return
        d = QFileDialog.getExistingDirectory(self, "Export regression examples to…", self.ctx.settings.output_dir)
        if d:
            from gui.export_view import build_report_data
            w = ReportWorker("regressions", build_report_data(self.ctx), d, self)
            w.done.connect(lambda p: QMessageBox.information(self, "Export", f"Saved to {p}"))
            w.error.connect(lambda e: QMessageBox.warning(self, "Export", e))
            self._rep = w
            w.start()

    def _save_history(self, cancelled):
        c, m = self.ctx, self.ctx.manager
        rs = c.image_results
        perf = {"A_mean_ms": sum(r.out_a.inference_ms for r in rs) / len(rs), "B_mean_ms": sum(r.out_b.inference_ms for r in rs) / len(rs)}
        summ = {"mean_agreement": sum(r.comparison.agreement for r in rs) / len(rs),
                "disagreement_images": sum(r.comparison.has_disagreement for r in rs), "cancelled": cancelled,
                **{f"{k}_{x}": getattr(e, x) for k, e in c.evaluations.items() for x in ("precision", "recall", "f1", "map50", "map50_95")}}
        settings = {"A": m.configs["A"].to_dict(), "B": m.configs["B"].to_dict(), "match_iou": c.settings.match_iou,
                    "mode": self.mode.currentText(), "class_map": m.class_map_b_to_a()}
        src = str(Path(self.paths[0]).parent) if self.paths else ""
        c.session_meta = {"mode": "images", "source": src}
        c.db.add_session("images", m.paths["A"], m.paths["B"], src, len(rs), settings, perf, summ, c.settings.output_dir)

    def shutdown(self):
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(10000)
