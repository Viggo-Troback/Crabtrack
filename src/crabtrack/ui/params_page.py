"""Step 2: run parameters (video range, detector, Kalman tracker, analysis, outputs)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout,
    QWidget,
)

from crabtrack.export.plots import PLOTS
from crabtrack.pipeline.config import RunConfig, default_weights
from crabtrack.tracking.kalman import TrackerParams
from crabtrack.ui.widgets import NavBar, page_header


def _dspin(val, lo, hi, step=0.1, dec=2, suffix="", tip="") -> QDoubleSpinBox:
    s = QDoubleSpinBox(minimum=lo, maximum=hi, singleStep=step, decimals=dec, value=val)
    if suffix:
        s.setSuffix(f" {suffix}")
    s.setToolTip(tip)
    return s


def _ispin(val, lo, hi, suffix="", tip="") -> QSpinBox:
    s = QSpinBox(minimum=lo, maximum=hi, value=val)
    if suffix:
        s.setSuffix(f" {suffix}")
    s.setToolTip(tip)
    return s


def _form(box: QGroupBox, rows) -> QGroupBox:
    f = QFormLayout(box)
    for label, w in rows:
        if label is None:
            f.addRow(w)
        else:
            lab = QLabel(label)
            lab.setToolTip(w.toolTip())
            f.addRow(lab, w)
    return box


class ParamsPage(QWidget):
    backRequested = Signal()
    runRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fps = 25.0
        self.duration = 0.0
        self._build()
        self.load_config(RunConfig())

    def _build(self):
        root = QVBoxLayout(self)
        root.addWidget(page_header(
            1, "Parameters",
            "Defaults work for most videos. Hover any setting for an explanation. "
            "Settings are remembered between runs and saved with the results (run_config.json)."))

        body = QWidget()
        grid = QGridLayout(body)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        # ---------------------------------------------------------------- video range
        self.sp_start = _dspin(0, 0, 1e6, 1, 2, "s", "Start of the analysed part of the video.")
        self.sp_end = _dspin(0, 0, 1e6, 1, 2, "s", "End of the analysed part. 0 = until the end of the video.")
        self.sp_end.setSpecialValueText("end of video")
        self.sp_step = _ispin(1, 1, 100, "", "Process every Nth frame. Higher = faster, but crabs move further "
                                             "between processed frames (harder tracking).")
        self.lbl_eff = QLabel()
        self.sp_step.valueChanged.connect(self._update_eff)
        for s in (self.sp_start, self.sp_end):
            s.valueChanged.connect(self._update_eff)
        grid.addWidget(_form(QGroupBox("Video range"), [
            ("Start", self.sp_start), ("End", self.sp_end), ("Process every", self.sp_step),
            (None, self.lbl_eff)]), 0, 0)

        # ---------------------------------------------------------------- detection
        box = QGroupBox("Detection")
        v = QVBoxLayout(box)
        self.ed_weights = QLineEdit()
        self.ed_weights.setPlaceholderText("trained model (.pt)")
        bw = QPushButton("Browse…")
        bw.clicked.connect(self._browse_weights)
        bd = QPushButton("Default")
        bd.setToolTip("Use the model shipped with Crabtrack (best.pt in the project root).")
        bd.clicked.connect(lambda: self.ed_weights.setText(default_weights()))
        bd.setEnabled(bool(default_weights()))
        wrow = QHBoxLayout()
        wrow.addWidget(self.ed_weights, 1)
        wrow.addWidget(bw)
        wrow.addWidget(bd)
        self.sp_conf = _dspin(0.35, 0.05, 0.95, 0.05, 2, "", "Minimum detection confidence.")
        v.addWidget(QLabel("Trained model (YOLO-seg or YOLO-pose weights)"))
        v.addLayout(wrow)
        f = QFormLayout()
        f.addRow("Min. confidence", self.sp_conf)
        v.addLayout(f)
        grid.addWidget(box, 0, 1)

        # ---------------------------------------------------------------- tracking
        self.sp_q = _dspin(300, 1, 1e5, 50, 0, "mm/s²",
                           "Kalman process noise: how abruptly crabs may change speed/direction. "
                           "Higher follows erratic motion better but is more prone to ID swaps.")
        self.sp_r = _dspin(3, 0.1, 100, 0.5, 1, "mm",
                           "Kalman measurement noise: expected jitter of a detected crab centre.")
        self.sp_gate = _dspin(40, 1, 1000, 5, 0, "mm",
                              "Max distance between a track's predicted position and a detection "
                              "to be matched. About one carapace width works well.")
        self.sp_missed = _ispin(10, 0, 1000, "frames",
                                "How many processed frames a crab may go undetected (occlusion) before its "
                                "track ends.")
        self.sp_hits = _ispin(3, 1, 100, "frames", "Detections needed before a new track counts as a crab "
                                                   "(filters one-off false detections).")
        self.sp_sgap = _dspin(1.0, 0, 60, 0.5, 1, "s", "Join a track that ends with one that starts within this "
                                                      "time…")
        self.sp_sdist = _dspin(60, 0, 1000, 5, 0, "mm", "…and this distance (re-identify crabs after longer "
                                                        "occlusion).")
        self.sp_minlen = _dspin(1.0, 0, 600, 0.5, 1, "s", "Discard tracks shorter than this.")
        grid.addWidget(_form(QGroupBox("Tracking (Kalman filter)"), [
            ("Process noise", self.sp_q), ("Measurement noise", self.sp_r), ("Match gate", self.sp_gate),
            ("Max. missed", self.sp_missed), ("Confirm after", self.sp_hits),
            ("Link gaps up to", self.sp_sgap), ("Link distance", self.sp_sdist),
            ("Min. track length", self.sp_minlen)]), 1, 0)

        # ---------------------------------------------------------------- analysis
        self.sp_interval = _dspin(0.5, 0.02, 60, 0.1, 2, "s",
                                  "Sampling interval of the path/heading table (tracks.csv).")
        self.sp_smooth = _dspin(0.5, 0, 10, 0.1, 2, "s", "Smoothing window for positions before computing "
                                                         "speed and travel direction (0 = off).")
        self.sp_kp = _dspin(0.5, 0, 1, 0.05, 2, "", "Minimum keypoint confidence for a frame to be used for "
                                                    "measuring shell size.")
        self.sp_k = _ispin(5, 1, 100, "frames", "Size is also measured on this many next-best frames; the "
                                                "median is reported for comparison.")
        self.sp_flag = _dspin(10, 1, 100, 1, 0, "%", "Flag a crab for review when the chosen frame's width "
                                                     "differs from the median by more than this.")
        grid.addWidget(_form(QGroupBox("Analysis"), [
            ("Sampling interval", self.sp_interval), ("Smoothing window", self.sp_smooth),
            ("Keypoint conf. for size", self.sp_kp), ("Size check frames", self.sp_k),
            ("Flag size deviation >", self.sp_flag)]), 1, 1)

        # ---------------------------------------------------------------- outputs
        box = QGroupBox("Outputs")
        v = QVBoxLayout(box)
        always = QLabel("Always: <b>tracks.csv</b> (path, heading, speed per sample), "
                        "<b>crabs.csv</b> (one row per crab: size, direction, flags) and the data for the viewer.")
        always.setWordWrap(True)
        v.addWidget(always)
        self.cb_proof = QCheckBox("Proofread image per crab (keypoints + measurements)")
        self.cb_video = QCheckBox("Annotated overlay video (overlay.mp4) — slower")
        v.addWidget(self.cb_proof)
        v.addWidget(self.cb_video)
        v.addWidget(QLabel("Plots:"))
        self.cb_plots = {}
        pg = QGridLayout()
        for i, (k, label) in enumerate(PLOTS.items()):
            cb = QCheckBox(label)
            self.cb_plots[k] = cb
            pg.addWidget(cb, i // 2, i % 2)
        v.addLayout(pg)
        grid.addWidget(box, 2, 0, 1, 2)

        reset = QPushButton("Reset to defaults")
        reset.clicked.connect(lambda: self.load_config(RunConfig(video=self._video, output_dir=self._out,
                                                                 calibration_frame=self._calf)))
        grid.addWidget(reset, 3, 0)
        grid.setRowStretch(4, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        self.nav = NavBar("Setup", "Run analysis")
        self.nav.back.clicked.connect(self.backRequested)
        self.nav.next.clicked.connect(self.runRequested)
        root.addWidget(self.nav)

    # ------------------------------------------------------------------ helpers
    def set_video_info(self, fps: float, duration: float):
        self.fps, self.duration = fps, duration
        self.sp_start.setMaximum(max(duration, 0))
        self.sp_end.setMaximum(max(duration, 0))
        self._update_eff()

    def _update_eff(self):
        step = self.sp_step.value()
        end = self.sp_end.value() or self.duration
        n = max(0, int((end - self.sp_start.value()) * self.fps / step))
        self.lbl_eff.setText(f"<span style='color:gray'>→ {self.fps / step:.1f} frames/s analysed, "
                             f"≈ {n} frames</span>")

    def _browse_weights(self):
        p, _ = QFileDialog.getOpenFileName(self, "Model weights", str(Path.home()), "PyTorch weights (*.pt)")
        if p:
            self.ed_weights.setText(p)

    def validate(self) -> str | None:
        w = self.ed_weights.text().strip()
        if not w or not Path(w).exists():
            return "Choose the trained model weights file (.pt)."
        if self.sp_end.value() and self.sp_end.value() <= self.sp_start.value():
            return "End must be after start."
        return None

    # ------------------------------------------------------------------ config binding
    def load_config(self, c: RunConfig):
        self._video, self._out, self._calf = c.video, c.output_dir, c.calibration_frame
        self.sp_start.setValue(c.start_s)
        self.sp_end.setValue(c.end_s)
        self.sp_step.setValue(c.frame_step)
        w = c.weights if c.weights and Path(c.weights).is_file() else default_weights()
        self.ed_weights.setText(w)
        self.sp_conf.setValue(c.det_conf)
        t = c.tracker
        self.sp_q.setValue(t.process_noise)
        self.sp_r.setValue(t.measurement_noise)
        self.sp_gate.setValue(t.gate_mm)
        self.sp_missed.setValue(t.max_missed)
        self.sp_hits.setValue(t.min_hits)
        self.sp_sgap.setValue(c.stitch_gap_s)
        self.sp_sdist.setValue(c.stitch_dist_mm)
        self.sp_minlen.setValue(c.min_track_s)
        self.sp_interval.setValue(c.sample_interval_s)
        self.sp_smooth.setValue(c.smooth_window_s)
        self.sp_kp.setValue(c.kp_conf_min)
        self.sp_k.setValue(c.measure_k)
        self.sp_flag.setValue(c.size_flag_pct)
        self.cb_proof.setChecked(c.proofread_images)
        self.cb_video.setChecked(c.overlay_video)
        for k, cb in self.cb_plots.items():
            cb.setChecked(k in c.plots)
        self._update_eff()

    def to_config(self, video: str, output_dir: str, calibration_frame: int) -> RunConfig:
        return RunConfig(
            video=video, output_dir=output_dir, calibration_frame=calibration_frame,
            start_s=self.sp_start.value(), end_s=self.sp_end.value(), frame_step=self.sp_step.value(),
            detector="yolo",
            weights=self.ed_weights.text().strip(), det_conf=self.sp_conf.value(),
            tracker=TrackerParams(process_noise=self.sp_q.value(), measurement_noise=self.sp_r.value(),
                                  gate_mm=self.sp_gate.value(), max_missed=self.sp_missed.value(),
                                  min_hits=self.sp_hits.value()),
            stitch_gap_s=self.sp_sgap.value(), stitch_dist_mm=self.sp_sdist.value(),
            min_track_s=self.sp_minlen.value(),
            sample_interval_s=self.sp_interval.value(), smooth_window_s=self.sp_smooth.value(),
            kp_conf_min=self.sp_kp.value(), measure_k=self.sp_k.value(), size_flag_pct=self.sp_flag.value(),
            proofread_images=self.cb_proof.isChecked(), overlay_video=self.cb_video.isChecked(),
            plots=[k for k, cb in self.cb_plots.items() if cb.isChecked()],
        )
