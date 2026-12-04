from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox, QPushButton,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

from gui.common import View, muted, title
from utils.file_utils import open_in_explorer


class HistoryView(View):
    COLS = ["id", "created", "mode", "model_a", "model_b", "source", "n_items"]

    def __init__(self, ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        lay.addWidget(title("Comparison History"))
        lay.addWidget(muted("Metadata only is stored in SQLite; images stay on disk."))
        row = QHBoxLayout()
        self.b_ref, self.b_open, self.b_exp = QPushButton("Refresh"), QPushButton("Open output folder"), QPushButton("Export session (JSON)…")
        self.b_del, self.b_clear = QPushButton("Delete selected"), QPushButton("Delete all history")
        self.b_del.setObjectName("danger")
        for b in (self.b_ref, self.b_open, self.b_exp, self.b_del, self.b_clear):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels([c.replace("_", " ").title() for c in self.COLS])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        lay.addWidget(self.table, 1)
        self.detail = muted()
        lay.addWidget(self.detail)
        self.rows = []
        self.b_ref.clicked.connect(self.on_activated)
        self.b_open.clicked.connect(self.open_folder)
        self.b_exp.clicked.connect(self.export)
        self.b_del.clicked.connect(self.delete)
        self.b_clear.clicked.connect(self.clear)
        self.table.itemSelectionChanged.connect(self.show_detail)

    def on_activated(self):
        self.rows = self.ctx.db.list_sessions()
        self.table.setRowCount(len(self.rows))
        for r, s in enumerate(self.rows):
            for c, k in enumerate(self.COLS):
                v = s[k]
                self.table.setItem(r, c, QTableWidgetItem(Path(v).name if k in ("model_a", "model_b") and v else str(v)))

    def _sel(self):
        r = self.table.currentRow()
        return self.rows[r] if 0 <= r < len(self.rows) else None

    def show_detail(self):
        s = self._sel()
        self.detail.setText("" if s is None else f"Performance: {s['performance']}\nSummary: {s['summary']}\nSettings: {s['settings']}")

    def open_folder(self):
        s = self._sel()
        p = (s or {}).get("output_dir") or self.ctx.settings.output_dir
        if Path(p).exists():
            open_in_explorer(p)
        else:
            QMessageBox.information(self, "Folder", f"Folder does not exist: {p}")

    def export(self):
        s = self._sel()
        if s is None:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Export session", f"session_{s['id']}.json", "JSON (*.json)")
        if dest:
            self.ctx.db.export_session_json(s["id"], dest)

    def delete(self):
        s = self._sel()
        if s and QMessageBox.question(self, "Delete", f"Delete session {s['id']} from history?") == QMessageBox.StandardButton.Yes:
            self.ctx.db.delete_session(s["id"])
            self.on_activated()

    def clear(self):
        if QMessageBox.question(self, "Delete all", "Delete the whole comparison history? Saved images are kept.") == QMessageBox.StandardButton.Yes:
            self.ctx.db.clear()
            self.on_activated()
