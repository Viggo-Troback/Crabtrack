"""Step 1: choose the video and output folder, calibrate on a frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QRadioButton, QSlider, QSplitter, QStackedWidget, QVBoxLayout,
    QWidget,
)

from crabtrack.calibration import Calibration, calibrate_from_images, calibrate_manual, find_corners
from crabtrack.io import VIDEO_EXTS, FrameReader, video_timing
from crabtrack.ui.frame_view import FrameView
from crabtrack.ui.widgets import NavBar, page_header

GRID_MM = 100.0  # world grid spacing drawn over the frame
VIDEO_FILTER = "Video (*.mp4 *.mov *.MOV *.avi *.mkv *.m4v *.MTS *.mts)"


class SetupPage(QWidget):
    backRequested = Signal()
    nextRequested = Signal()

    def __init__(self, status, parent=None):
        super().__init__(parent)
        self._status = status  # callable(msg, timeout_ms=0)
        self.source: Path | None = None
        self.cap: FrameReader | None = None
        self.n_frames, self.fps, self.frame_idx = 0, 0.0, 0
        self.frame: np.ndarray | None = None
        self.output_dir: Path | None = None

        # calibration inputs (kept in pixels so they survive re-calibration)
        self.cal: Calibration | None = None
        self.board_frame_idx = 0
        self.board_corners: np.ndarray | None = None
        self.extra_views: list[np.ndarray] = []
        self.manual_line = None
        self.north_px = None

        self._build_ui()
        self._refresh()

    # ================================================================== UI
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.addWidget(page_header(
            0, "Video and calibration",
            "Choose the video and where results go. Scrub to a frame where the checkerboard lies flat "
            "on the ground and calibrate. Set north from the compass if you need compass bearings."))

        files = QFormLayout()
        self.lbl_source = QLabel("<i>none</i>")
        b = QPushButton("Choose video…")
        b.clicked.connect(lambda: self.open_source())
        files.addRow("Video", self._row(self.lbl_source, b))
        self.lbl_output = QLabel("<i>none</i>")
        b2 = QPushButton("Choose folder…")
        b2.clicked.connect(self.choose_output)
        files.addRow("Output folder", self._row(self.lbl_output, b2))
        root.addLayout(files)

        # viewer + timeline
        self.view = FrameView()
        self.view.lineFinished.connect(self._on_line)
        self.view.hoverPixel.connect(self._on_hover)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.seek)
        self.lbl_time = QLabel("–")
        self.lbl_time.setMinimumWidth(190)
        timeline = QHBoxLayout()
        timeline.addWidget(self.slider, 1)
        timeline.addWidget(self.lbl_time)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self.view, 1)
        lv.addLayout(timeline)

        right = QWidget()
        right.setMinimumWidth(330)
        right.setMaximumWidth(400)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self._calibration_panel())
        rv.addStretch(1)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        root.addWidget(split, 1)

        self.nav = NavBar("Start", "Parameters")
        self.nav.back.clicked.connect(self.backRequested)
        self.nav.next.clicked.connect(self.nextRequested)
        root.addWidget(self.nav)

    @staticmethod
    def _row(*widgets) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(widgets[0], 1)
        for x in widgets[1:]:
            h.addWidget(x)
        return w

    def _calibration_panel(self) -> QWidget:
        box = QGroupBox("Calibration")
        v = QVBoxLayout(box)

        row = QHBoxLayout()
        self.rb_board = QRadioButton("Checkerboard")
        self.rb_manual = QRadioButton("Known object")
        self.rb_board.setChecked(True)
        grp = QButtonGroup(box)
        grp.addButton(self.rb_board)
        grp.addButton(self.rb_manual)
        row.addWidget(self.rb_board)
        row.addWidget(self.rb_manual)
        v.addLayout(row)

        self.method_stack = QStackedWidget()
        pb = QWidget()
        fb = QFormLayout(pb)
        fb.setContentsMargins(0, 0, 0, 0)
        self.sp_square = QDoubleSpinBox(suffix=" mm", decimals=1, minimum=1, maximum=500, value=25.0)
        self.sp_square.valueChanged.connect(lambda _: self.board_corners is not None and self._rebuild())
        fb.addRow("Square size", self.sp_square)
        self.btn_detect = QPushButton("Detect board in this frame")
        self.btn_detect.clicked.connect(self.detect_board)
        fb.addRow(self.btn_detect)
        self.btn_extra = QPushButton("Add frame as extra board view")
        self.btn_extra.setToolTip("Move the board around and add ≥2 more views to correct lens distortion.")
        self.btn_extra.clicked.connect(self.add_extra_view)
        fb.addRow(self.btn_extra)
        pm = QWidget()
        fm = QFormLayout(pm)
        fm.setContentsMargins(0, 0, 0, 0)
        self.sp_length = QDoubleSpinBox(suffix=" mm", decimals=1, minimum=1, maximum=10000, value=100.0)
        self.sp_length.valueChanged.connect(lambda _: self.manual_line and self._rebuild())
        fm.addRow("Object length", self.sp_length)
        btn_line = QPushButton("Draw along object (2 clicks)")
        btn_line.clicked.connect(lambda: self._tool("line", "manual"))
        fm.addRow(btn_line)
        self.method_stack.addWidget(pb)
        self.method_stack.addWidget(pm)
        self.rb_board.toggled.connect(lambda on: self.method_stack.setCurrentIndex(0 if on else 1))
        v.addWidget(self.method_stack)

        btn_north = QPushButton("Set north from compass")
        btn_north.setToolTip("Click the compass needle tail, then its north tip.")
        btn_north.clicked.connect(lambda: self._tool("line", "north"))
        v.addWidget(btn_north)

        self.lbl_cal = QLabel()
        self.lbl_cal.setWordWrap(True)
        self.lbl_cal.setTextFormat(Qt.RichText)
        self.lbl_cal.setStyleSheet("padding:6px; background:palette(base); border-radius:4px;")
        v.addWidget(self.lbl_cal)

        h2 = QHBoxLayout()
        btn_load = QPushButton("Load…")
        btn_load.clicked.connect(self.load_calibration)
        self.btn_save = QPushButton("Save…")
        self.btn_save.clicked.connect(self.save_calibration)
        h2.addWidget(btn_load)
        h2.addWidget(self.btn_save)
        v.addLayout(h2)
        return box

    # ================================================================== state
    @property
    def ready(self) -> bool:
        return self.source is not None and self.cal is not None and self.output_dir is not None

    def _update_nav(self):
        missing = [n for n, ok in [("video", self.source), ("calibration", self.cal),
                                   ("output folder", self.output_dir)] if ok is None]
        self.nav.next.setEnabled(not missing)
        self.nav.hint.setText("Missing: " + ", ".join(missing) if missing else "")

    # ================================================================== source
    def open_source(self, path: str | None = None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open video", str(Path.home()), VIDEO_FILTER)
            if not path:
                return
        p = Path(path)
        if p.suffix.lower() not in VIDEO_EXTS:
            QMessageBox.warning(self, "Video", f"Unsupported file type: {p.suffix}")
            return
        try:
            cap = FrameReader(p)                     # frame-accurate seeking
        except ValueError:
            QMessageBox.warning(self, "Video", f"Could not open {p.name}")
            return
        if self.cap:
            self.cap.release()
        self.cap, self.source = cap, p
        self.fps, self.n_frames = video_timing(p)   # header fps can be wrong
        dur = self.n_frames / self.fps
        self.lbl_source.setText(f"<b>{p.name}</b> &nbsp; <span style='color:gray'>{dur:.1f} s · "
                                f"{self.fps:.2f} fps · {self.n_frames} frames</span>")
        if self.output_dir is None:
            self.set_output_dir(p.parent / f"{p.stem}_crabtrack")
        self.cal, self.board_corners, self.manual_line, self.north_px = None, None, None, None
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(self.n_frames - 1, 0))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.seek(0)
        self._refresh()
        self._status("Scrub to a frame showing the checkerboard, then press “Detect board”.")

    def set_output_dir(self, d: Path):
        self.output_dir = Path(d)
        self.lbl_output.setText(str(self.output_dir))
        self._update_nav()

    def choose_output(self):
        start = str(self.output_dir.parent if self.output_dir else Path.home())
        d = QFileDialog.getExistingDirectory(self, "Choose output folder", start)
        if d:
            self.set_output_dir(Path(d))

    def seek(self, idx: int):
        if self.cap is None:
            return
        self.frame_idx = idx
        frame = self.cap.read(idx)
        if frame is None:
            return
        self.frame = frame
        self.view.set_frame(frame)
        self.lbl_time.setText(f"frame {idx}/{max(self.n_frames - 1, 0)}   {idx / self.fps:7.2f} s")
        self._draw_overlay()

    # ================================================================== calibration
    def _tool(self, kind: str, purpose: str):
        if self.frame is None:
            return
        self._tool_purpose = purpose
        self.view.start_tool(kind)
        self.view.setFocus()
        msgs = {
            "north": "Click the compass needle's tail, then its north tip.  (Esc cancels)",
            "manual": "Click both ends of the reference object.  (Esc cancels)",
        }
        self._status(msgs[purpose])

    def detect_board(self):
        if self.frame is None:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            found = find_corners(self.frame)
        finally:
            QApplication.restoreOverrideCursor()
        if found is None:
            QMessageBox.warning(self, "Checkerboard", "No checkerboard found in this frame.")
            return
        self.board_frame = self.frame.copy()
        self.board_frame_idx = self.frame_idx
        self.board_pattern, self.board_corners = found
        self.extra_views = []
        self.rb_board.setChecked(True)
        self._rebuild()
        self._status(f"Board found ({found[0][0]}×{found[0][1]} inner corners).", 5000)

    def add_extra_view(self):
        if self.board_corners is None or self.frame is None:
            QMessageBox.information(self, "Extra view", "Detect the board on the ground frame first.")
            return
        if find_corners(self.frame, self.board_pattern) is None:
            QMessageBox.warning(self, "Extra view", "Board pattern not found in this frame.")
            return
        self.extra_views.append(self.frame.copy())
        self._rebuild()

    def _on_line(self, a, b):
        purpose = getattr(self, "_tool_purpose", None)
        if purpose == "north":
            self.north_px = (a, b)
        elif purpose == "manual":
            self.manual_line = (a, b)
            self.board_frame_idx = self.frame_idx
            self.rb_manual.setChecked(True)
        self._rebuild()
        self._status("")

    def _rebuild(self):
        """Recompute the calibration from all inputs kept in pixel space."""
        self.cal = None
        if self.frame is not None:
            h, w = self.frame.shape[:2]
            try:
                if self.rb_board.isChecked() and self.board_corners is not None:
                    self.cal = calibrate_from_images(
                        self.board_frame, self.sp_square.value(), self.board_pattern, self.extra_views)
                elif self.rb_manual.isChecked() and self.manual_line is not None:
                    self.cal = calibrate_manual((w, h), *self.manual_line, self.sp_length.value())
            except ValueError as e:
                QMessageBox.warning(self, "Calibration", str(e))
        if self.cal is not None and self.north_px:
            self.cal.set_north_from_pixels(*self.north_px)
        self._refresh()

    def save_calibration(self):
        if self.cal is None:
            return
        start = str((self.output_dir or Path.home()) / "calibration.json")
        path, _ = QFileDialog.getSaveFileName(self, "Save calibration", start, "Calibration (*.json)")
        if path:
            self.cal.save(path)
            self._status(f"Saved {path}", 6000)

    def load_calibration(self):
        start = str(self.output_dir or Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Load calibration", start, "Calibration (*.json)")
        if not path:
            return
        cal = Calibration.load(path)
        if self.frame is not None and tuple(cal.image_size) != (self.frame.shape[1], self.frame.shape[0]):
            QMessageBox.warning(self, "Calibration", "This calibration was made for a different video size.")
            return
        self.cal = cal
        self.board_corners, self.manual_line, self.north_px = None, None, None
        self._refresh()

    # ================================================================== display
    def _refresh(self):
        self.btn_save.setEnabled(self.cal is not None)
        self.lbl_cal.setText(self._cal_summary())
        self._draw_overlay()
        self._update_nav()

    def _cal_summary(self) -> str:
        c = self.cal
        if c is None:
            return "<span style='color:#e0a030'>● Not calibrated</span>"
        w, h = c.image_size
        m = c.meta
        lines = [f"<span style='color:#4caf50'>● Calibrated</span> ({c.method})",
                 f"Scale at centre: <b>{c.mm_per_px([[w / 2, h / 2]])[0]:.3f} mm/px</b>"]
        if c.method == "checkerboard":
            lines.append(f"Board: {m['pattern'][0]}×{m['pattern'][1]} corners, "
                         f"fit error {m['homography_rms_mm']:.2f} mm "
                         f"({m['n_outlier_corners']} corner(s) rejected)")
            lens = "corrected" if c.camera_matrix else f"not corrected ({m['n_views']}/3 views)"
            lines.append(f"Lens distortion: {lens}")
            if "warning" in m:
                lines.append(f"<span style='color:#e57373'>{m['warning']}</span>")
        lines.append("North: " + ("set from compass" if c.north_set else "<i>image up (not set)</i>"))
        return "<br>".join(lines)

    def _draw_overlay(self):
        v = self.view
        v.clear_overlay()
        if self.frame is None:
            return
        h, w = self.frame.shape[:2]
        if self.cal is not None:
            self._draw_grid(w, h)
        if self.board_corners is not None and self.rb_board.isChecked():
            v.add_points(self.board_corners, "#00e5ff", 3)
        if self.manual_line and self.rb_manual.isChecked():
            v.add_polyline(self.manual_line, "#00e5ff", 3)
        if self.north_px:
            v.add_polyline(self.north_px, "#ffd54f", 2, dashed=True)
        if self.cal is not None:
            self._draw_compass()

    def _draw_grid(self, w, h):
        """10 cm world grid projected into the image: a visual check of the calibration."""
        c = self.cal
        border = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        wb = c.pixel_to_world_mm(border)
        lo = np.floor(wb.min(0) / GRID_MM) * GRID_MM
        hi = np.ceil(wb.max(0) / GRID_MM) * GRID_MM
        t = np.linspace(0, 1, 400)
        for axis in (0, 1):
            for val in np.arange(lo[axis], hi[axis] + 1, GRID_MM):
                other = 1 - axis
                pts = np.empty((len(t), 2))
                pts[:, axis] = val
                pts[:, other] = lo[other] + t * (hi[other] - lo[other])
                px = c.world_mm_to_pixel(pts)
                ok = (px[:, 0] >= 0) & (px[:, 0] <= w) & (px[:, 1] >= 0) & (px[:, 1] <= h)
                if ok.sum() > 1:
                    self.view.add_polyline(px[ok], "#80ffffff", 1)
        self.view.add_text((12, h - 40), f"grid = {GRID_MM / 10:.0f} cm", "#ffffff", 13)

    def _draw_compass(self):
        c = self.cal
        o = np.array([90.0, 90.0])
        ow = c.pixel_to_world_mm([o])[0]
        tip = c.world_mm_to_pixel([ow + [0, 10.0]])[0]
        d = tip - o
        d = d / np.linalg.norm(d) * 60
        self.view.add_arrow(o - d * 0.2, o + d, "#ffd54f", 3, "N")

    def _on_hover(self, x, y):
        if self.cal is None or self.frame is None:
            return
        h, w = self.frame.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            X, Y = self.cal.pixel_to_world_m([[x, y]])[0]
            self._status(f"px ({x:.0f}, {y:.0f})  →  world ({X:+.3f}, {Y:+.3f}) m")
