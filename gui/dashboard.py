from __future__ import annotations

from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from gui.common import View, card, muted, set_status, title


class Dashboard(View):
    def __init__(self, ctx, navigate):
        super().__init__(ctx)
        self.navigate = navigate
        lay = QVBoxLayout(self)
        lay.addWidget(title("Dashboard"))
        lay.addWidget(muted("Compare two trained YOLO models on the same images or camera frames."))
        grid = QGridLayout()
        self.cards = {}
        for i, key in enumerate(["Model A", "Model B", "Compatibility", "Dataset", "Last image comparison", "Last live session"]):
            c = card()
            v = QVBoxLayout(c)
            v.addWidget(QLabel(f"<b>{key}</b>"))
            lbl = QLabel("-")
            lbl.setWordWrap(True)
            v.addWidget(lbl)
            self.cards[key] = lbl
            grid.addWidget(c, i // 3, i % 3)
        lay.addLayout(grid)
        row = QHBoxLayout()
        for text, idx in (("Load models", 1), ("Compare images", 2), ("Live camera", 3), ("History", 5)):
            b = QPushButton(text)
            b.clicked.connect(lambda _, i=idx: self.navigate(i))
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)

    def on_activated(self):
        m = self.ctx.manager
        for slot in ("A", "B"):
            i = m.info(slot)
            self.cards[f"Model {slot}"].setText(
                "Not loaded" if i is None else f"{i.name}\n{i.task}, {i.num_classes} classes, {i.device}, imgsz {i.imgsz}")
        rep = m.compatibility()
        self.cards["Compatibility"].setText("Load both models" if rep is None else
                                            ("Compatible" if rep.ok else "Needs attention: " + "; ".join(rep.warnings)))
        self.cards["Dataset"].setText(self.ctx.dataset_status)
        rs = self.ctx.image_results
        if rs:
            ag = sum(r.comparison.agreement for r in rs) / len(rs)
            self.cards["Last image comparison"].setText(f"{len(rs)} images, mean agreement {ag:.1f}%")
        else:
            self.cards["Last image comparison"].setText("None yet")
        ls = self.ctx.live_summary
        self.cards["Last live session"].setText(
            f"{ls['frames']} frames, agreement {ls['agreement']:.1f}%" if ls.get("frames") else "None yet")
