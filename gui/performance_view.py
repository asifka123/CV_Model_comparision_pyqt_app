from __future__ import annotations

from PyQt6.QtWidgets import (QGridLayout, QHeaderView, QLabel, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget)

from core.performance_analyzer import analyze_outputs
from gui.common import View, muted, title


class PerformanceView(View):
    def __init__(self, ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        lay.addWidget(title("Performance Analysis"))
        self.note = muted()
        lay.addWidget(self.note)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Model", "Stage", "Mean ms", "Min ms", "Max ms", "Median ms", "P95 ms", "FPS (1000/mean)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(300)
        lay.addWidget(self.table)
        self.live = QLabel("")
        self.live.setWordWrap(True)
        lay.addWidget(self.live)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.host = QWidget()
        self.grid = QGridLayout(self.host)
        self.scroll.setWidget(self.host)
        lay.addWidget(self.scroll, 1)

    def on_activated(self):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from utils.report_generator import make_charts
        from gui.export_view import build_report_data
        c = self.ctx
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w:
                w.deleteLater()
        rs = c.image_results
        self.table.setRowCount(0)
        if not rs:
            self.note.setText("Run an image comparison to see timing statistics and charts. "
                              "Model loading and warm-up time are shown in Model Manager and excluded here.")
        else:
            self.note.setText("Timing is measured per image after warm-up. 'Inference' is the model forward pass; "
                              "pre/post-processing are reported separately (ONNX: measured; Ultralytics: its own speed report). "
                              + ("Accuracy charts come from the supplied ground truth." if c.evaluations
                                 else "No ground truth: accuracy charts are hidden."))
            for slot, getter in (("A", lambda r: r.out_a), ("B", lambda r: r.out_b)):
                for stage, s in analyze_outputs([getter(r) for r in rs]).items():
                    row = self.table.rowCount()
                    self.table.insertRow(row)
                    for col, v in enumerate([slot, stage, s["mean"], s["min"], s["max"], s["median"], s["p95"], s["fps"]]):
                        self.table.setItem(row, col, QTableWidgetItem(v if isinstance(v, str) else f"{v:.2f}"))
            for i, (t, fig) in enumerate(make_charts(build_report_data(c)).items()):
                canvas = FigureCanvasQTAgg(fig)
                canvas.setMinimumSize(420, 280)
                self.grid.addWidget(canvas, i // 2, i % 2)
        ls = c.live_summary
        self.live.setText("" if not ls.get("frames") else
                          f"Last live session: {ls['frames']} frames, A {ls['a_ms']:.1f} ms ({ls['a_fps']:.1f} inference FPS), "
                          f"B {ls['b_ms']:.1f} ms ({ls['b_fps']:.1f} inference FPS), compared-frame FPS {ls['pipeline_fps']:.1f}, "
                          f"agreement {ls['agreement']:.1f}%, stale frames skipped {ls.get('dropped_frames', 0)}")
