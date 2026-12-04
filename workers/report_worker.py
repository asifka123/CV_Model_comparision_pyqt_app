from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from core.dataset_loader import read_image
from utils.image_utils import imwrite
from utils.report_generator import ReportData, export_csv, export_excel, export_html
from utils.visualization import draw_comparison, draw_predictions


class ReportWorker(QThread):
    done = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, kind: str, data: ReportData, dest: str, parent=None):
        super().__init__(parent)
        self.kind, self.data, self.dest = kind, data, dest

    def run(self) -> None:
        try:
            if self.kind == "excel":
                export_excel(self.data, self.dest)
            elif self.kind == "html":
                export_html(self.data, self.dest)
            elif self.kind == "csv":
                export_csv(self.data, self.dest)
            elif self.kind in ("images", "disagreements", "regressions"):
                self._images()
            else:
                raise ValueError(self.kind)
            self.done.emit(self.dest)
        except Exception as e:
            self.error.emit(f"Export failed: {e}")

    def _images(self) -> None:
        out = Path(self.dest)
        out.mkdir(parents=True, exist_ok=True)
        reg_idx = {r.index for r in self.data.regressions}
        for r in self.data.results:
            if self.kind == "disagreements" and not r.comparison.has_disagreement:
                continue
            if self.kind == "regressions" and r.index not in reg_idx:
                continue
            img = read_image(r.path)
            if img is None:
                continue
            a = draw_predictions(img, r.out_a.predictions, title="Model A")
            b = draw_predictions(img, r.out_b.predictions, title="Model B")
            c = draw_comparison(img, r.comparison)
            imwrite(str(out / f"{r.index:05d}_{Path(r.path).stem}.jpg"), cv2.hconcat([a, c, b]))
