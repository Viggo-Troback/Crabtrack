"""Step 3: run the pipeline in a background thread with live progress and preview."""

from __future__ import annotations

import threading
import time
import traceback

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from crabtrack.calibration import Calibration
from crabtrack.pipeline.config import RunConfig
from crabtrack.pipeline.runner import STAGES, Cancelled, run_pipeline
from crabtrack.ui.widgets import page_header

# share of the overall bar per stage (detection dominates)
_WEIGHTS = {"Detecting and tracking": 70, "Linking tracks": 2, "Analysing": 3, "Proofread images": 8,
            "Plots": 3, "Overlay video": 12, "Saving": 2}


class PipelineWorker(QThread):
    progress = Signal(str, int, int, object)
    succeeded = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, cfg: RunConfig, cal: Calibration):
        super().__init__()
        self.cfg, self.cal = cfg, cal
        self.cancel_event = threading.Event()

    def run(self):
        try:
            out = run_pipeline(self.cfg, self.cal,
                               progress=lambda s, d, t, i: self.progress.emit(s, d, t, i),
                               cancel=self.cancel_event)
            self.succeeded.emit(str(out))
        except Cancelled:
            self.cancelled.emit()
        except Exception as e:  # noqa: BLE001 - show any failure to the user
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


def _fmt_time(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class ProgressPage(QWidget):
    finished = Signal(str)       # results folder
    backRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker: PipelineWorker | None = None
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.addWidget(page_header(2, "Running analysis", "You can keep the app open while this runs."))

        body = QHBoxLayout()
        left = QVBoxLayout()
        self.stage_labels = {}
        sg = QGridLayout()
        for i, s in enumerate(STAGES):
            icon = QLabel("○")
            icon.setFixedWidth(22)
            lab = QLabel(s)
            sg.addWidget(icon, i, 0)
            sg.addWidget(lab, i, 1)
            self.stage_labels[s] = (icon, lab)
        left.addLayout(sg)
        left.addSpacing(12)
        left.addWidget(QLabel("Overall"))
        self.bar_total = QProgressBar()
        left.addWidget(self.bar_total)
        self.lbl_stage = QLabel("Current stage")
        left.addWidget(self.lbl_stage)
        self.bar_stage = QProgressBar()
        left.addWidget(self.bar_stage)
        self.lbl_stats = QLabel()
        self.lbl_stats.setWordWrap(True)
        self.lbl_stats.setTextFormat(Qt.RichText)
        left.addWidget(self.lbl_stats)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(330)
        body.addWidget(lw)

        right = QVBoxLayout()
        self.preview = QLabel("Live preview appears here")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(480, 270)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview.setStyleSheet("background:#1e1f22; color:gray; border-radius:4px;")
        right.addWidget(self.preview, 3)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setFont(QFont("Menlo", 11))
        self.log.setMaximumBlockCount(2000)
        right.addWidget(self.log, 1)
        body.addLayout(right, 1)
        root.addLayout(body, 1)

        nav = QHBoxLayout()
        self.btn_back = QPushButton("‹  Parameters")
        self.btn_back.clicked.connect(self.backRequested)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.cancel)
        nav.addWidget(self.btn_back)
        nav.addStretch(1)
        nav.addWidget(self.btn_cancel)
        root.addLayout(nav)

    # ------------------------------------------------------------------ control
    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def start(self, cfg: RunConfig, cal: Calibration):
        self.log.clear()
        self.preview.setText("Live preview appears here")
        self._last_pix = None
        self._stage_idx = -1
        for icon, lab in self.stage_labels.values():
            icon.setText("○")
            lab.setStyleSheet("color: gray;")
        self.bar_total.setValue(0)
        self.bar_stage.setValue(0)
        self.lbl_stats.setText("")
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText("Cancel")
        self.btn_back.setEnabled(False)
        self.t0 = time.time()
        self._log(f"Video: {cfg.video}")
        self._log(f"Output: {cfg.output_dir}")
        self.worker = PipelineWorker(cfg, cal)
        self.worker.progress.connect(self._on_progress)
        self.worker.succeeded.connect(self._on_success)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.start()

    def cancel(self):
        if self.running:
            self.worker.cancel_event.set()
            self.btn_cancel.setEnabled(False)
            self.btn_cancel.setText("Cancelling…")
            self._log("Cancelling…")

    # ------------------------------------------------------------------ slots
    def _log(self, msg: str):
        self.log.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _on_progress(self, stage: str, done: int, total: int, info: dict):
        idx = STAGES.index(stage) if stage in STAGES else self._stage_idx
        if idx != self._stage_idx:
            for i, s in enumerate(STAGES):
                icon, lab = self.stage_labels[s]
                if i < idx:
                    icon.setText("✓")
                    lab.setStyleSheet("")
                elif i == idx:
                    icon.setText("●")
                    lab.setStyleSheet("font-weight: 600;")
            self._stage_idx = idx
        frac = done / total if total else 0
        self.bar_stage.setValue(int(frac * 100))
        self.lbl_stage.setText(f"{stage}: {done}/{total}")
        before = sum(_WEIGHTS[s] for s in STAGES[:idx])
        self.bar_total.setValue(int(before + frac * _WEIGHTS.get(stage, 0)))

        if "log" in info:
            self._log(info["log"])
        if "fps" in info:
            self.lbl_stats.setText(
                f"<b>{info['fps']:.1f}</b> frames/s &nbsp;·&nbsp; ETA <b>{_fmt_time(info['eta_s'])}</b>"
                f"<br>Elapsed {_fmt_time(time.time() - self.t0)}"
                f"<br>Crabs on screen: <b>{info['n_active']}</b> &nbsp;·&nbsp; detections: {info['n_dets']}"
                f"<br>Tracks started so far: {info['n_total']}")
        if info.get("preview") is not None:
            self._show_preview(info["preview"])

    def _show_preview(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        pix = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        self._last_pix = pix
        self.preview.setPixmap(pix.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if getattr(self, "_last_pix", None) is not None:
            self.preview.setPixmap(self._last_pix.scaled(self.preview.size(), Qt.KeepAspectRatio,
                                                         Qt.SmoothTransformation))

    def _end(self):
        self.btn_cancel.setEnabled(False)
        self.btn_back.setEnabled(True)

    def _on_success(self, out: str):
        for icon, lab in self.stage_labels.values():
            if icon.text() != "✓":
                icon.setText("✓")
                lab.setStyleSheet("")
        self.bar_total.setValue(100)
        self._log(f"Finished in {_fmt_time(time.time() - self.t0)}.")
        self._end()
        self.finished.emit(out)

    def _on_failed(self, msg: str):
        self._log("FAILED: " + msg)
        if self._stage_idx >= 0:
            icon, lab = self.stage_labels[STAGES[self._stage_idx]]
            icon.setText("✗")
            lab.setStyleSheet("color: #e57373; font-weight: 600;")
        self.lbl_stage.setText("<span style='color:#e57373'>Failed — see log</span>")
        self._end()

    def _on_cancelled(self):
        self._log("Cancelled. The output folder may contain incomplete files.")
        self.lbl_stage.setText("Cancelled")
        self._end()
