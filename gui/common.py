from __future__ import annotations

from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


def title(text: str) -> QLabel:
    l = QLabel(text)
    l.setObjectName("title")
    return l


def muted(text: str = "") -> QLabel:
    l = QLabel(text)
    l.setObjectName("muted")
    l.setWordWrap(True)
    return l


def set_status(label: QLabel, text: str, kind: str = "") -> None:
    label.setObjectName(kind)
    label.setText(text)
    label.style().unpolish(label)
    label.style().polish(label)


def card() -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    return f


class View(QWidget):
    """Base class: on_activated() is called when the page becomes visible, shutdown() on close."""

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx

    def on_activated(self) -> None:
        pass

    def shutdown(self) -> None:
        pass
