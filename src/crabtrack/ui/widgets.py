"""Small shared UI pieces: page header with step indicator, navigation bar."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

STEPS = ["Setup & calibration", "Parameters", "Run", "Results", "Viewer"]


def page_header(step: int, title: str, subtitle: str = "") -> QWidget:
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(4, 2, 4, 6)
    crumbs = []
    for i, s in enumerate(STEPS):
        if i == step:
            crumbs.append(f"<b style='color:palette(highlight)'>{i + 1}. {s}</b>")
        else:
            crumbs.append(f"<span style='color:gray'>{i + 1}. {s}</span>")
    c = QLabel(" &nbsp;›&nbsp; ".join(crumbs))
    c.setTextFormat(Qt.RichText)
    t = QLabel(f"<span style='font-size:18pt; font-weight:600'>{title}</span>")
    v.addWidget(c)
    v.addWidget(t)
    if subtitle:
        s = QLabel(subtitle)
        s.setWordWrap(True)
        s.setStyleSheet("color: gray;")
        v.addWidget(s)
    return w


class NavBar(QWidget):
    def __init__(self, back_text: str | None, next_text: str | None, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(4, 6, 4, 4)
        self.back = QPushButton(f"‹  {back_text}") if back_text else None
        self.next = QPushButton(f"{next_text}  ›") if next_text else None
        if self.back:
            h.addWidget(self.back)
        h.addStretch(1)
        self.hint = QLabel()
        self.hint.setStyleSheet("color: gray;")
        h.addWidget(self.hint)
        if self.next:
            self.next.setDefault(True)
            self.next.setMinimumWidth(170)
            h.addWidget(self.next)
