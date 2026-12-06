"""Start screen: new analysis or open previous results."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class StartPage(QWidget):
    newRequested = Signal()
    openRequested = Signal(str)  # "" = ask for a folder

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.addStretch(1)
        box = QWidget()
        box.setMaximumWidth(620)
        v = QVBoxLayout(box)
        title = QLabel("<span style='font-size:34pt; font-weight:700'>🦀 Crabtrack</span>")
        sub = QLabel("Track crabs in top-down video: paths, headings and shell size — "
                     "with an image behind every measurement.")
        sub.setWordWrap(True)
        sub.setStyleSheet("color: gray; font-size: 13pt;")
        v.addWidget(title)
        v.addWidget(sub)
        v.addSpacing(18)
        row = QHBoxLayout()
        b_new = QPushButton("New analysis")
        b_new.setMinimumHeight(44)
        b_new.setDefault(True)
        b_new.clicked.connect(self.newRequested)
        b_open = QPushButton("Open results…")
        b_open.setMinimumHeight(44)
        b_open.clicked.connect(lambda: self.openRequested.emit(""))
        row.addWidget(b_new, 1)
        row.addWidget(b_open, 1)
        v.addLayout(row)
        v.addSpacing(14)
        self.recent_box = QVBoxLayout()
        v.addLayout(self.recent_box)
        h = QHBoxLayout()
        h.addStretch(1)
        h.addWidget(box)
        h.addStretch(1)
        outer.addLayout(h)
        outer.addStretch(2)

    def set_recent(self, folders: list[str]):
        while self.recent_box.count():
            self.recent_box.takeAt(0).widget().deleteLater()
        existing = [f for f in folders if (Path(f) / "results.json").exists()]
        if not existing:
            return
        lab = QLabel("<b>Recent results</b>")
        self.recent_box.addWidget(lab)
        for f in existing[:6]:
            b = QPushButton(f"{Path(f).name}    —  {Path(f).parent}")
            b.setFlat(True)
            b.setStyleSheet("text-align: left; color: palette(link);")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, f=f: self.openRequested.emit(f))
            self.recent_box.addWidget(b)
