"""Zoomable image views and the side-by-side comparison viewer (A | original | B)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QPainter, QShortcut
from PyQt6.QtWidgets import (QCheckBox, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QGridLayout,
                             QHBoxLayout, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget, QHeaderView)

from core.dataset_loader import read_image
from models.comparison_result import ImageResult
from utils.image_utils import bgr_to_qpixmap
from utils.visualization import draw_comparison, draw_predictions


class ImageView(QGraphicsView):
    zoomed = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self.setScene(self._scene)
        self.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMinimumSize(200, 150)
        self._fit = True

    def set_image(self, bgr: Optional[np.ndarray]) -> None:
        if bgr is None:
            self._item.setPixmap(bgr_to_qpixmap(np.zeros((2, 2, 3), np.uint8)))
            return
        first = self._item.pixmap().isNull()
        self._item.setPixmap(bgr_to_qpixmap(bgr))
        self._scene.setSceneRect(self._item.boundingRect())
        if self._fit or first:
            self.fit()

    def fit(self) -> None:
        self._fit = True
        self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def reset_zoom(self) -> None:
        self._fit = False
        self.resetTransform()
        self.zoomed.emit(self.transform().m11())

    def zoom_by(self, factor: float) -> None:
        self._fit = False
        self.scale(factor, factor)
        self.zoomed.emit(self.transform().m11())

    def set_zoom_silent(self, m11: float) -> None:
        self._fit = False
        self.blockSignals(True)
        self.resetTransform()
        self.scale(m11, m11)
        self.blockSignals(False)

    def wheelEvent(self, e) -> None:
        self.zoom_by(1.2 if e.angleDelta().y() > 0 else 1 / 1.2)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self._fit and not self._item.pixmap().isNull():
            self.fit()


def link_views(views: List[ImageView]) -> None:
    """Synchronise zoom and scrolling between several views."""
    for v in views:
        for o in views:
            if o is not v:
                v.zoomed.connect(o.set_zoom_silent)
                v.horizontalScrollBar().valueChanged.connect(o.horizontalScrollBar().setValue)
                v.verticalScrollBar().valueChanged.connect(o.verticalScrollBar().setValue)


class ComparisonViewer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.results: List[ImageResult] = []
        self.idx = 0
        self._img: Optional[np.ndarray] = None
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.btn_prev, self.btn_next = QPushButton("◀ Previous"), QPushButton("Next ▶")
        self.btn_in, self.btn_out = QPushButton("Zoom +"), QPushButton("Zoom −")
        self.btn_fit, self.btn_reset = QPushButton("Fit"), QPushButton("100%")
        for b in (self.btn_prev, self.btn_next, self.btn_in, self.btn_out, self.btn_fit, self.btn_reset):
            top.addWidget(b)
        self.cb = {}
        for key, text in (("boxes", "Boxes"), ("labels", "Labels"), ("conf", "Confidence"),
                          ("masks", "Masks"), ("diff", "Difference view")):
            c = QCheckBox(text)
            c.setChecked(key != "diff")
            c.toggled.connect(self.refresh)
            self.cb[key] = c
            top.addWidget(c)
        top.addStretch(1)
        lay.addLayout(top)
        self.info = QLabel("No results yet. Run an image comparison first.")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        views = QHBoxLayout()
        self.v_a, self.v_o, self.v_b = ImageView(), ImageView(), ImageView()
        for title, v in (("Model A", self.v_a), ("Original", self.v_o), ("Model B", self.v_b)):
            col = QVBoxLayout()
            col.addWidget(QLabel(title))
            col.addWidget(v, 1)
            views.addLayout(col, 1)
        lay.addLayout(views, 3)
        link_views([self.v_a, self.v_o, self.v_b])
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Status", "A class", "B class", "A conf", "B conf",
                                              "Δ conf (B−A)", "Box IoU", "Mask IoU"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        lay.addWidget(self.table, 1)
        self.btn_prev.clicked.connect(lambda: self.show_index(self.idx - 1))
        self.btn_next.clicked.connect(lambda: self.show_index(self.idx + 1))
        self.btn_in.clicked.connect(lambda: [v.zoom_by(1.25) for v in (self.v_a,)])
        self.btn_out.clicked.connect(lambda: [v.zoom_by(0.8) for v in (self.v_a,)])
        self.btn_fit.clicked.connect(lambda: [v.fit() for v in (self.v_a, self.v_o, self.v_b)])
        self.btn_reset.clicked.connect(lambda: self.v_a.reset_zoom())
        for key, fn in ((Qt.Key.Key_Left, lambda: self.show_index(self.idx - 1)),
                        (Qt.Key.Key_Right, lambda: self.show_index(self.idx + 1)),
                        (Qt.Key.Key_Plus, lambda: self.v_a.zoom_by(1.25)),
                        (Qt.Key.Key_Minus, lambda: self.v_a.zoom_by(0.8)),
                        (Qt.Key.Key_F, lambda: [v.fit() for v in (self.v_a, self.v_o, self.v_b)])):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)

    def set_results(self, results: List[ImageResult]) -> None:
        self.results = results
        self.show_index(0)

    def show_index(self, i: int) -> None:
        if not self.results:
            return
        self.idx = max(0, min(i, len(self.results) - 1))
        self._img = read_image(self.results[self.idx].path)
        self.refresh()

    def refresh(self) -> None:
        if not self.results or self._img is None:
            if self.results:
                self.info.setText("Image file could not be read: " + self.results[self.idx].path)
            return
        r, img, c = self.results[self.idx], self._img, self.cb
        kw = dict(boxes=c["boxes"].isChecked(), labels=c["labels"].isChecked(),
                  confidence=c["conf"].isChecked(), masks=c["masks"].isChecked())
        self.v_a.set_image(draw_predictions(img, r.out_a.predictions, **kw))
        self.v_b.set_image(draw_predictions(img, r.out_b.predictions, **kw))
        if c["diff"].isChecked():
            self.v_o.set_image(draw_comparison(img, r.comparison, difference=c["masks"].isChecked(),
                                               labels=c["labels"].isChecked(), title="Difference"))
        else:
            self.v_o.set_image(img)
        cmp = r.comparison
        self.info.setText(
            f"{Path(r.path).name}   [{self.idx + 1}/{len(self.results)}]   "
            f"A: {len(r.out_a.predictions)} pred, {r.out_a.inference_ms:.1f} ms   "
            f"B: {len(r.out_b.predictions)} pred, {r.out_b.inference_ms:.1f} ms   "
            f"Agreement {cmp.agreement:.0f}%   " + "  ".join(f"{k}={v}" for k, v in cmp.counts.items() if v))
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(cmp.pairs))
        for row, p in enumerate(cmp.pairs):
            vals = [p.category.value, p.a.class_name if p.a else "", p.b.class_name if p.b else "",
                    p.a.confidence if p.a else None, p.b.confidence if p.b else None, p.conf_diff,
                    p.iou if p.a and p.b else None, p.mask_iou]
            for col, v in enumerate(vals):
                it = QTableWidgetItem()
                if isinstance(v, float):
                    it.setData(Qt.ItemDataRole.DisplayRole, round(v, 4))
                elif v is not None:
                    it.setText(str(v))
                self.table.setItem(row, col, it)
        self.table.setSortingEnabled(True)
