from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QMainWindow, QPushButton, QStackedWidget, QToolBar,
                             QSizePolicy, QWidget)

from core.model_manager import AppContext
from gui.dashboard import Dashboard
from gui.export_view import ExportView
from gui.history_view import HistoryView
from gui.image_comparison_view import ImageComparisonView
from gui.live_camera_view import LiveCameraView
from gui.model_manager_view import ModelManagerView
from gui.performance_view import PerformanceView
from gui.settings_view import SettingsView
from gui.theme import stylesheet

PAGES = ["Dashboard", "Model Manager", "Image Comparison", "Live Camera", "Performance Analysis",
         "Comparison History", "Export Reports", "Settings"]


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle("embsys model compare")
        self.resize(1500, 920)
        tb = QToolBar("Top")
        tb.setMovable(False)
        self.addToolBar(tb)
        name = QLabel("  <b>embsys model compare</b>  ")
        self.l_session, self.l_models, self.l_data = QLabel(), QLabel(), QLabel()
        b_set = QPushButton("⚙ Settings")
        b_set.clicked.connect(lambda: self.go(7))
        for w in (name, self.l_session, self.l_models, self.l_data):
            tb.addWidget(w)
            tb.addSeparator()
        tb.addWidget(b_set)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        logo = QLabel()
        logo.setPixmap(QPixmap(str(Path(__file__).resolve().parents[1] / "assets" / "embsys_logo.png")).scaledToHeight(
            36, Qt.TransformationMode.SmoothTransformation))
        tb.addWidget(logo)
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.addItems(PAGES)
        self.stack = QStackedWidget()
        lay.addWidget(self.nav)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.views = [Dashboard(ctx, self.go), ModelManagerView(ctx), ImageComparisonView(ctx), LiveCameraView(ctx),
                      PerformanceView(ctx), HistoryView(ctx), ExportView(ctx), SettingsView(ctx, self.apply_theme)]
        for v in self.views:
            self.stack.addWidget(v)
        self.nav.currentRowChanged.connect(self._changed)
        self.nav.setCurrentRow(0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_status)
        self.timer.start(1000)
        self.update_status()

    def apply_theme(self, name: str) -> None:
        self.setStyleSheet(stylesheet(name))

    def go(self, i: int) -> None:
        self.nav.setCurrentRow(i)

    def _changed(self, i: int) -> None:
        self.stack.setCurrentIndex(i)
        self.views[i].on_activated()

    def update_status(self) -> None:
        m = self.ctx.manager
        self.l_session.setText(f" Session: {self.ctx.session_name} ")
        parts = []
        for s in ("A", "B"):
            i = m.info(s)
            parts.append(f"{s}: {i.name} ({i.task})" if i else f"{s}: not loaded")
        self.l_models.setText(" Models - " + " | ".join(parts) + " ")
        self.l_data.setText(f" Dataset: {self.ctx.dataset_status} ")

    def closeEvent(self, e) -> None:
        for v in self.views:
            try:
                v.shutdown()          # stops threads, releases the camera
            except Exception:
                pass
        self.ctx.manager.unload_all()  # frees GPU memory
        self.ctx.db.close()
        super().closeEvent(e)
