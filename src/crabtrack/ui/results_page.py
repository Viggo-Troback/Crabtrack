"""Step 4: summary of a finished run, output files and plots."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from crabtrack.export.plots import PLOTS
from crabtrack.pipeline.results import Results
from crabtrack.ui.widgets import page_header


def _card(value: str, label: str) -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.StyledPanel)
    v = QVBoxLayout(f)
    a = QLabel(f"<span style='font-size:22pt; font-weight:600'>{value}</span>")
    b = QLabel(label)
    b.setStyleSheet("color: gray;")
    v.addWidget(a)
    v.addWidget(b)
    return f


class ClickLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, e):
        self.clicked.emit()


class ResultsPage(QWidget):
    viewerRequested = Signal()
    newRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.results: Results | None = None
        root = QVBoxLayout(self)
        self.header_slot = QVBoxLayout()
        root.addLayout(self.header_slot)
        self.body = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.body)
        root.addWidget(scroll, 1)

        nav = QHBoxLayout()
        b_new = QPushButton("New analysis")
        b_new.clicked.connect(self.newRequested)
        b_folder = QPushButton("Open output folder")
        b_folder.clicked.connect(lambda: self.results and self._open(self.results.dir))
        self.b_view = QPushButton("Open video viewer  ›")
        self.b_view.setDefault(True)
        self.b_view.setMinimumWidth(200)
        self.b_view.clicked.connect(self.viewerRequested)
        nav.addWidget(b_new)
        nav.addStretch(1)
        nav.addWidget(b_folder)
        nav.addWidget(self.b_view)
        root.addLayout(nav)

    @staticmethod
    def _open(path: Path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def show_results(self, res: Results):
        self.results = res
        while self.header_slot.count():
            self.header_slot.takeAt(0).widget().deleteLater()
        self.header_slot.addWidget(page_header(3, "Results", f"{res.dir}"))

        old = self.body.layout()
        if old is not None:
            QWidget().setLayout(old)  # discard previous layout and its children
        v = QVBoxLayout(self.body)

        i = res.info
        c = res.crabs[~res.crabs["crab_id"].astype(int).isin(res.excluded)]   # kept crabs only
        cards = QHBoxLayout()
        dur = (i["frame_stop"] - i["frame_start"]) / i["fps"]
        width = c["carapace_width_mm"].median()
        cards.addWidget(_card(str(i["n_crabs"]), "crabs kept" if i.get("n_excluded") else "crabs tracked"))
        cards.addWidget(_card(str(i["n_flagged"]), "flagged for review"))
        if i.get("n_excluded"):
            n_not = i.get("n_not_crabs", 0)
            cards.addWidget(_card(str(i["n_excluded"]), "excluded in review"
                                  + (f" ({n_not} not crabs)" if n_not else "")))
        cards.addWidget(_card(f"{width:.1f} mm" if width == width else "–", "median carapace width"))
        cards.addWidget(_card(f"{dur:.0f} s", "of video analysed"))
        cards.addWidget(_card(f"{i['processing_s']:.0f} s", "processing time"))
        v.addLayout(cards)
        meta = QLabel(f"Video: {i['video']}<br>Detector: {i['detector']} · created {i['created']}")
        meta.setStyleSheet("color: gray;")
        v.addWidget(meta)

        # files
        v.addWidget(QLabel("<b>Files</b>"))
        fl = QGridLayout()
        for n, f in enumerate(x for x in i["files"] if not x.startswith("plots/")):
            p = res.dir / f
            b = QPushButton(f)
            b.setFlat(True)
            b.setStyleSheet("text-align:left; color: palette(link);")
            b.clicked.connect(lambda _=False, p=p: self._open(p))
            fl.addWidget(b, n // 3, n % 3)
        v.addLayout(fl)

        # plots
        if i.get("plots"):
            v.addWidget(QLabel("<b>Plots</b> <span style='color:gray'>(click to open)</span>"))
            pg = QGridLayout()
            for n, f in enumerate(i["plots"]):
                p = res.dir / f
                lab = ClickLabel()
                lab.setPixmap(QPixmap(str(p)).scaledToWidth(420, Qt.SmoothTransformation))
                lab.setToolTip(PLOTS.get(Path(f).stem, f))
                lab.setCursor(Qt.PointingHandCursor)
                lab.clicked.connect(lambda p=p: self._open(p))
                pg.addWidget(lab, n // 2, n % 2)
            v.addLayout(pg)

        # flagged crabs
        flagged = c[c["flags"] != ""]
        if len(flagged):
            v.addWidget(QLabel(f"<b>Flagged for review</b> ({len(flagged)}) — open them in the viewer, "
                               f"or check proofread images:"))
            txt = ", ".join(f"#{int(r.crab_id)} ({r.flags})" for r in flagged.itertuples())
            l2 = QLabel(txt)
            l2.setWordWrap(True)
            v.addWidget(l2)
        v.addStretch(1)
