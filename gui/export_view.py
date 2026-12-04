from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt6.QtWidgets import QFileDialog, QGridLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from core.regression_detector import detect_regressions
from gui.common import View, muted, set_status, title
from utils.file_utils import open_in_explorer, timestamp_str
from utils.report_generator import ReportData
from workers.report_worker import ReportWorker


def build_report_data(ctx) -> ReportData:
    m = ctx.manager
    rs = ctx.image_results
    ev = ctx.evaluations
    regs = detect_regressions(rs, ev.get("A"), ev.get("B")) if rs else []
    return ReportData(
        mode="images" if rs else "live",
        session={"title": ctx.session_name, "exported": datetime.now().isoformat(timespec="seconds"),
                 "source": ctx.session_meta.get("source", ""), "match IoU": ctx.settings.match_iou,
                 "execution mode": ctx.settings.execution_mode},
        model_info={s: m.info(s).to_dict() for s in ("A", "B") if m.info(s)},
        settings={s: m.configs[s].to_dict() for s in ("A", "B")},
        results=rs, evaluations=ev, regressions=regs, live_summary={k: v for k, v in ctx.live_summary.items() if not isinstance(v, dict)})


class ExportView(View):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.w = None
        lay = QVBoxLayout(self)
        lay.addWidget(title("Export Reports"))
        lay.addWidget(muted("Exports use the latest image comparison (and the latest live-session summary). "
                            "Sheets and sections that do not apply (e.g. ground truth) are omitted."))
        g = QGridLayout()
        self.btns = {}
        for i, (key, text) in enumerate([("excel", "Excel report (.xlsx)"), ("csv", "CSV tables…"), ("html", "HTML report (offline)"),
                                         ("images", "Comparison images…"), ("disagreements", "Disagreement images…"),
                                         ("video", "Open recorded videos folder")]):
            b = QPushButton(text)
            b.clicked.connect(lambda _, k=key: self.export(k))
            self.btns[key] = b
            g.addWidget(b, i // 2, i % 2)
        lay.addLayout(g)
        self.status = QLabel("")
        lay.addWidget(self.status)
        lay.addStretch(1)

    def export(self, kind: str):
        c = self.ctx
        if kind == "video":
            d = Path(c.last_session_dir) / "recordings" if c.last_session_dir else None
            if d and d.exists():
                open_in_explorer(str(d))
            else:
                QMessageBox.information(self, "Video", "No live session with recordings yet. Use Record video in Live Camera.")
            return
        if not c.image_results and not c.live_summary:
            QMessageBox.information(self, "Export", "Nothing to export yet. Run an image comparison or a live session.")
            return
        if kind in ("images", "disagreements") and not c.image_results:
            QMessageBox.information(self, "Export", "Image export needs an image comparison (live disagreement frames are saved automatically in the session folder).")
            return
        base = c.settings.output_dir
        if kind == "excel":
            dest, _ = QFileDialog.getSaveFileName(self, "Save Excel", str(Path(base) / f"comparison_{timestamp_str()}.xlsx"), "Excel (*.xlsx)")
        elif kind == "html":
            dest, _ = QFileDialog.getSaveFileName(self, "Save HTML", str(Path(base) / f"comparison_{timestamp_str()}.html"), "HTML (*.html)")
        else:
            dest = QFileDialog.getExistingDirectory(self, "Choose destination folder", base)
        if not dest:
            return
        self.w = ReportWorker(kind, build_report_data(c), dest, self)
        self.w.done.connect(lambda p: set_status(self.status, f"Saved: {p}", "ok"))
        self.w.error.connect(lambda e: set_status(self.status, e, "bad"))
        set_status(self.status, "Exporting…", "warn")
        self.w.start()

    def shutdown(self):
        if self.w is not None:
            self.w.wait(10000)
