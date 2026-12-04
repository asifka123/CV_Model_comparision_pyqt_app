"""Builds every page offscreen and exercises the viewer with synthetic results (no camera/model needed)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import cv2
import pytest

pytest.importorskip("PyQt6")


def test_window_builds_and_viewer_renders(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication
    import config.settings as cs
    monkeypatch.setattr(cs, "DB_FILE", tmp_path / "h.sqlite")
    from core.model_manager import AppContext
    from gui.main_window import MainWindow, PAGES
    from core.comparison_engine import ComparisonEngine
    from models.comparison_result import ImageResult
    from models.prediction import ModelOutput
    from conftest import P
    app = QApplication.instance() or QApplication([])
    ctx = AppContext()
    ctx.settings.output_dir = str(tmp_path)
    ctx.db.close()
    from storage.database import Database
    ctx.db = Database(tmp_path / "h.sqlite")
    win = MainWindow(ctx)
    p = str(tmp_path / "x.png")
    cv2.imwrite(p, np.full((80, 120, 3), 200, np.uint8))
    oa = ModelOutput([P(0, "packet", .9, (5, 5, 50, 50))], (80, 120), 3.0)
    ob = ModelOutput([P(0, "packet", .8, (6, 6, 52, 52)), P(1, "scissor", .7, (60, 10, 100, 60))], (80, 120), 4.0)
    ctx.image_results = [ImageResult(0, p, oa, ob, ComparisonEngine().compare(oa, ob))]
    win.views[2].viewer.set_results(ctx.image_results)
    win.views[2].viewer.cb["diff"].setChecked(True)
    for i in range(len(PAGES)):          # every page can be opened with and without results
        win.go(i)
    app.processEvents()
    win.close()
