"""Step 5: play the video with every crab annotated; side table with ID, heading and size.

Each crab's full path can be toggled on/off (also for crabs that already left the
screen) to compare whether crabs follow the same route.

Review (see pipeline/review.py), all reversible until and after saving:
  - exclude crabs from the final data (one by one, or all with a given flag); shown grey
  - join two tracks of the same crab ("Join with…", then click the other crab)
  - mark a crab as checked: its flags are cleared, so the remaining flags show what is left
  - "Not a crab": a false detection, removed from all data and statistics (reversible)
"Save changes" rewrites the csvs, plots and the proofread images that changed.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPushButton, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from crabtrack.io import FrameReader
from crabtrack.export.overlay import OverlayOptions, crab_color, draw_overlay
from crabtrack.pipeline.results import Results
from crabtrack.pipeline.review import NOT_CRAB, ReviewState, join_problem, rewrite_overlay, save_review
from crabtrack.ui.frame_view import FrameView

COL_KEEP, COL_PATH, COL_ID, COL_HEAD, COL_SIZE, COL_FLAGS = range(6)
ANY_FLAG = "any flag"
PROOF_PX = 170                      # proofread thumbnail size in the side panel
TRAILS = [("Off", 0), ("1 s", 1), ("3 s", 3), ("10 s", 10)]
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]


class NumItem(QTableWidgetItem):
    """Sorts numerically (by UserRole value) instead of as text."""

    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        try:
            return float(a) < float(b)
        except (TypeError, ValueError):
            return super().__lt__(other)


class OverlayWorker(QThread):
    """Re-renders overlay.mp4 from the saved review in the background."""
    progress = Signal(int, int)
    done = Signal(str)            # "" = ok, otherwise the error

    def __init__(self, folder, cfg):
        super().__init__()
        self.folder, self.cfg, self._stop = folder, cfg, False

    def stop(self):
        self._stop = True

    def _check(self):
        if self._stop:
            raise InterruptedError("cancelled")

    def run(self):
        try:
            rewrite_overlay(self.folder, self.cfg, lambda d, t: self.progress.emit(d, t), self._check)
            self.done.emit("")
        except InterruptedError:
            self.done.emit("cancelled")
        except Exception as e:  # noqa: BLE001 - reported in the UI
            self.done.emit(str(e))


class ViewerPage(QWidget):
    backRequested = Signal()
    reviewSaved = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.res: Results | None = None
        self.cap: FrameReader | None = None
        self.k = 0                      # index into res.frames
        self.opt = OverlayOptions()
        self._table_ids: list[int] = []
        self._raw: np.ndarray | None = None
        self.state = ReviewState()             # working copy of the review
        self._saved = ReviewState()            # as last saved
        self._join_from: int | None = None     # "Join with…" waiting for the second crab
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._build()

    # ================================================================== UI
    def _build(self):
        root = QVBoxLayout(self)

        # ---- video side
        self.view = FrameView()
        self.view.clickedPixel.connect(self._on_click)
        self.btn_play = QPushButton("▶")
        self.btn_play.setFixedWidth(44)
        self.btn_play.clicked.connect(self.toggle_play)
        b_prev = QPushButton("◀︎◀︎")
        b_prev.setFixedWidth(44)
        b_prev.clicked.connect(lambda: self.step(-1))
        b_next = QPushButton("▶︎▶︎")
        b_next.setFixedWidth(44)
        b_next.clicked.connect(lambda: self.step(1))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._on_slider)
        self.lbl_time = QLabel("–")
        self.lbl_time.setMinimumWidth(150)
        self.cb_speed = QComboBox()
        for s in SPEEDS:
            self.cb_speed.addItem(f"{s:g}×", s)
        self.cb_speed.setCurrentIndex(SPEEDS.index(1.0))
        self.cb_speed.currentIndexChanged.connect(self._update_timer)
        ctrl = QHBoxLayout()
        for w in (b_prev, self.btn_play, b_next):
            ctrl.addWidget(w)
        ctrl.addWidget(self.slider, 1)
        ctrl.addWidget(self.lbl_time)
        ctrl.addWidget(self.cb_speed)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(self.view, 1)
        lv.addLayout(ctrl)

        # ---- side panel
        side = QWidget()
        side.setMinimumWidth(360)
        side.setMaximumWidth(560)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)

        disp = QGroupBox("Display")
        dv = QHBoxLayout(disp)
        self.cb_boxes = QCheckBox("Boxes")
        self.cb_labels = QCheckBox("Labels")
        self.cb_heading = QCheckBox("Heading")
        self.cb_crab_mask = QCheckBox("Crab masks")
        self.cb_plate_mask = QCheckBox("Back plates")
        self.cb_crab_mask.setToolTip("Whole-crab mask from the segmentation model")
        self.cb_plate_mask.setToolTip("Back-plate outline the keypoints are measured on")
        for i, cb in enumerate((self.cb_boxes, self.cb_labels, self.cb_heading,
                                self.cb_crab_mask, self.cb_plate_mask)):
            cb.setChecked(True)
            cb.toggled.connect(self._options_changed)
            dv.addWidget(cb)
        trow = QHBoxLayout()
        trow.addWidget(QLabel("Trails"))
        self.cb_trail = QComboBox()
        for name, s in TRAILS:
            self.cb_trail.addItem(name, s)
        self.cb_trail.setCurrentIndex(2)
        self.cb_trail.currentIndexChanged.connect(self._options_changed)
        trow.addWidget(self.cb_trail)
        dv.addLayout(trow)

        crabs = QGroupBox("Crabs")
        cv = QVBoxLayout(crabs)
        row = QHBoxLayout()
        self.cb_onscreen = QCheckBox("Only crabs on screen")
        self.cb_onscreen.setChecked(True)
        self.cb_onscreen.toggled.connect(lambda _: self._update_table(force=True))
        b_all = QPushButton("Show paths")
        b_all.setToolTip("Show the full path of every crab listed in the table")
        b_all.clicked.connect(lambda: self._set_listed_paths(True))
        b_none = QPushButton("Hide paths")
        b_none.clicked.connect(lambda: self._set_listed_paths(False))
        row.addWidget(self.cb_onscreen)
        row.addStretch(1)
        row.addWidget(b_all)
        row.addWidget(b_none)
        cv.addLayout(row)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Keep", "Path", "ID", "Heading", "Width", "Flags"])
        self.table.horizontalHeaderItem(COL_KEEP).setToolTip(
            "Untick to exclude the crab from the final data (reversible; Save changes to apply)")
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        # Not ResizeToContents: Qt then re-measures the whole column on every cell change
        # (a 400-row rebuild took 12 s). Columns are sized once after each rebuild instead.
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setSectionResizeMode(COL_FLAGS, QHeaderView.Stretch)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(COL_ID, Qt.AscendingOrder)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._on_select)
        cv.addWidget(self.table, 1)
        self.lbl_count = QLabel()
        self.lbl_count.setStyleSheet("color: gray;")
        cv.addWidget(self.lbl_count)
        sv.addWidget(crabs, 1)          # the list takes all spare height

        rev = QGroupBox("Review")
        rv = QVBoxLayout(rev)            # two rows: one row made the window too wide for a laptop
        rv.setSpacing(4)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Exclude all with"))
        self.cb_flag = QComboBox()
        self.cb_flag.setToolTip("Flag set by the analysis, e.g. size_unstable or no_clean_frame")
        # do not widen to the longest flag name (that widened the whole window)
        self.cb_flag.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_flag.setMinimumContentsLength(10)
        r1.addWidget(self.cb_flag, 1)
        b_excl = QPushButton("Exclude")
        b_excl.clicked.connect(self._exclude_flagged)
        b_incl = QPushButton("Include all")
        b_incl.clicked.connect(self._include_all)
        b_incl.setToolTip("Include all excluded crabs again (not those marked \"not a crab\")")
        r1.addWidget(b_excl)
        r1.addWidget(b_incl)
        rv.addLayout(r1)
        r2 = QHBoxLayout()
        self.lbl_review = QLabel()
        self.lbl_review.setStyleSheet("color: gray;")
        # wraps instead of setting a minimum width: the status grows as you review and,
        # unwrapped, pushed the window wider than the screen
        self.lbl_review.setWordWrap(True)
        self.lbl_review.setMinimumWidth(140)
        self.b_save = QPushButton("Save changes")
        self.b_save.setToolTip("Rewrite crabs.csv, tracks.csv and the plots without the excluded crabs. "
                               "Excluded crabs are kept in excluded_crabs.csv and can be included again.")
        self.b_save.clicked.connect(self.save_review)
        self.b_overlay = QPushButton("Update overlay video")
        self.b_overlay.setToolTip("Re-render overlay.mp4 with the saved review: joined tracks, without "
                                  "excluded crabs and false detections. Runs in the background "
                                  "(decodes the whole video, minutes for long ones). Saves first.")
        self.b_overlay.clicked.connect(self._overlay_clicked)
        self._overlay_worker: OverlayWorker | None = None
        r2.addWidget(self.lbl_review, 1)
        r2.addWidget(self.b_overlay)
        r2.addWidget(self.b_save)
        rv.addLayout(r2)

        sel = QGroupBox("Selected crab")
        selv = QVBoxLayout(sel)
        self.lbl_proof = QLabel("Click a crab in the video or the table.")
        self.lbl_proof.setAlignment(Qt.AlignCenter)
        self.lbl_proof.setWordWrap(True)
        self.lbl_proof.setFixedSize(PROOF_PX, PROOF_PX)
        self.lbl_proof.setToolTip("Proofread image of the measurement frame (full size in the proofread/ folder)")
        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_info.setTextFormat(Qt.RichText)
        brow = QGridLayout()
        self.b_first = QPushButton("First frame")
        self.b_first.clicked.connect(lambda: self._goto_selected("first_frame"))
        self.b_meas = QPushButton("Measurement frame")
        self.b_meas.clicked.connect(lambda: self._goto_selected("measure_frame"))
        self.b_excl_one = QPushButton("Exclude crab")
        self.b_excl_one.clicked.connect(self._toggle_selected_excluded)
        self.b_check = QPushButton("Mark checked")
        self.b_check.setToolTip("You proofread this crab: clears its flags (remembered, reversible)")
        self.b_check.clicked.connect(self._toggle_checked)
        self.b_notcrab = QPushButton("Not a crab")
        self.b_notcrab.setToolTip("False detection: remove it and its track from all data and statistics "
                                  "(reversible; not undone by Include all). Key: N")
        self.b_notcrab.clicked.connect(self._toggle_not_crab)
        self.b_check.setToolTip(self.b_check.toolTip() + ". Key: C")
        self.b_join = QPushButton("Join with…")
        self.b_join.setToolTip("This crab's track continues as another ID: click that crab next "
                               "(in the video or the list). Esc cancels.")
        self.b_join.clicked.connect(self._start_join)
        for i, b in enumerate((self.b_first, self.b_meas, self.b_check,
                               self.b_join, self.b_excl_one, self.b_notcrab)):
            brow.addWidget(b, i // 3, i % 3)
        prow = QHBoxLayout()                 # image beside the text: keeps the panel short
        prow.addWidget(self.lbl_proof)
        prow.addWidget(self.lbl_info, 1)
        selv.addLayout(prow)
        selv.addLayout(brow)
        sv.addWidget(sel, 0)            # natural size

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([10_000, 500])       # side panel starts wide enough for the Flags column
        top = QHBoxLayout()
        top.addWidget(disp)
        top.addWidget(rev, 1)
        root.addLayout(top)
        root.addWidget(split, 1)

        nav = QHBoxLayout()
        b_back = QPushButton("‹  Results")
        b_back.clicked.connect(self._back)
        hint = QLabel("Space: play/pause · ←/→: step · scroll: zoom · double-click: fit")
        hint.setStyleSheet("color: gray;")
        nav.addWidget(b_back)
        nav.addStretch(1)
        nav.addWidget(hint)
        root.addLayout(nav)

        for key, fn in [(Qt.Key_Space, self.toggle_play), (Qt.Key_Right, lambda: self.step(1)),
                        (Qt.Key_Left, lambda: self.step(-1)), (Qt.Key_Escape, self._cancel_join),
                        (Qt.Key_N, self._toggle_not_crab), (Qt.Key_C, self._toggle_checked)]:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        self._select_enabled(False)

    # ================================================================== data
    def load(self, res: Results):
        self.pause()
        self.res = res
        if self.cap:
            self.cap.release()
        self.cap = FrameReader(res.video, res.fps)   # frame-accurate (cv2 seeking is not)
        self.opt.full_paths = set()
        self.opt.highlight = None
        self._table_ids = []
        self.state = res.state.copy()
        self._saved = res.state.copy()
        self._join_from = None
        self.k = 0
        self._raw = None
        has_masks = "outline" in res.obs and res.obs["outline"].notna().any()
        has_plates = "plate_outline" in res.obs and res.obs["plate_outline"].notna().any()
        for cb, ok in ((self.cb_crab_mask, has_masks), (self.cb_plate_mask, has_plates)):
            cb.setEnabled(bool(ok))
            cb.setToolTip(cb.toolTip() if ok else "Not available: this run used a model without masks")
        self._review_changed()
        self.fps_eff = res.fps / res.info["frame_step"]
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(res.frames) - 1, 0))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._options_changed()
        self.show_index(0)
        self._show_selected(None)

    def _back(self):
        self.pause()
        self._cancel_join()
        if self._dirty:
            a = QMessageBox.question(self, "Unsaved review",
                                     "You have unsaved review changes (excluded, joined or checked crabs). "
                                     "Save them?",
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if a == QMessageBox.Cancel:
                return
            if a == QMessageBox.Save:
                self.save_review()
            else:
                self.state = self._saved.copy()
                self.res.apply_review(self.state.copy())
                self._review_changed()
        self.backRequested.emit()

    # ================================================================== review
    @property
    def excluded(self) -> dict[int, str]:
        return self.state.excluded

    @property
    def _dirty(self) -> bool:
        return not self.state.same_decisions(self._saved)

    def _review_changed(self):
        """After any review decision: refresh tables/overlay and the status line. Only records
        the decision; joined crabs are re-analysed when the review is saved."""
        if self.res is None:
            return
        self.res.apply_review(self.state.copy())
        self.opt.excluded = set(self.state.excluded)
        self.opt.not_crabs = {c for c, why in self.state.excluded.items() if why == NOT_CRAB}
        c = self.res.crabs
        live = c[~c["excluded"]]
        had_flags = (live["flags"] != "") | (live["cleared_flags"] != "")
        n_flag, n_done = int(had_flags.sum()), int((had_flags & live["checked"]).sum())
        n_not = len(self.opt.not_crabs)
        parts = [f"checked {n_done}/{n_flag} flagged", f"{len(self.state.excluded) - n_not} excluded"]
        if n_not:
            parts.append(f"{n_not} not crabs")
        if self.state.joins:
            parts.append(f"{len(self.state.joins)} joined")
        dirty = self._dirty
        self.lbl_review.setText(" · ".join(parts) + (" · unsaved changes" if dirty else ""))
        self.lbl_review.setStyleSheet("color: #e5a050;" if dirty else "color: gray;")
        self.b_save.setEnabled(dirty)
        cur = self.cb_flag.currentText()
        flags = sorted({f for s in c["flags"] for f in str(s).split(";") if f})
        self.cb_flag.blockSignals(True)
        self.cb_flag.clear()
        self.cb_flag.addItems([ANY_FLAG] + flags)
        if cur in flags:
            self.cb_flag.setCurrentText(cur)
        self.cb_flag.blockSignals(False)
        self._update_table(force=True)
        self._render()
        self._show_selected(self.opt.highlight)

    def set_excluded(self, cid: int, excluded: bool, reason: str = "manual"):
        if excluded and cid not in self.excluded:
            self.excluded[cid] = reason
        elif not excluded and cid in self.excluded:
            del self.excluded[cid]
        else:
            return
        self._review_changed()

    # ---- overlay video
    def _overlay_clicked(self):
        if self._overlay_worker is not None:          # running: cancel
            self._overlay_worker.stop()
            self.b_overlay.setEnabled(False)
            return
        if self.res is None:
            return
        if self._dirty:
            self.save_review()
            if self._dirty:                           # save failed
                return
        w = OverlayWorker(self.res.dir, self.res.config)
        w.progress.connect(lambda d, t: self.b_overlay.setText(f"Cancel overlay ({100 * d // max(t, 1)}%)"))
        w.done.connect(self._overlay_done)
        self._overlay_worker = w
        self.b_overlay.setText("Cancel overlay (0%)")
        w.start()

    def _overlay_done(self, err: str):
        w, self._overlay_worker = self._overlay_worker, None
        if w is not None:
            w.wait()
        self.b_overlay.setEnabled(True)
        self.b_overlay.setText("Update overlay video")
        if err and err != "cancelled":
            QMessageBox.warning(self, "Overlay video", f"Could not write the overlay video:\n{err}")
        elif not err:
            if self.res is not None:
                self.res.reload_info()
            self.reviewSaved.emit()

    def _toggle_checked(self):
        cid = self.opt.highlight
        if cid is None:
            return
        if cid in self.state.checked:
            del self.state.checked[cid]
        else:
            self.state.checked[cid] = str(self.res.crabs.loc[cid]["flags"])
        self._review_changed()

    # ---- joining tracks
    def _start_join(self):
        if self.opt.highlight is None:
            return
        self._join_from = self.opt.highlight
        self.b_join.setText("Click the other crab…")
        self.b_join.setStyleSheet("color: #e5a050;")

    def _cancel_join(self):
        if self._join_from is not None:
            self._join_from = None
            self.b_join.setText("Join with…")
            self.b_join.setStyleSheet("")

    def _do_join(self, a: int, b: int):
        self._cancel_join()
        problem = join_problem(self.res.obs, a, b)
        if problem:
            QMessageBox.information(self, "Join tracks", f"Cannot join: {problem}")
            return
        first = self.res.crabs["first_frame"]
        keep, other = (a, b) if first[a] <= first[b] else (b, a)   # the earlier track keeps its ID
        self.state.joins.append((keep, other))
        for d in (self.state.checked, self.state.excluded):     # the joined crab needs a fresh look
            d.pop(other, None)
        self.state.checked.pop(keep, None)
        self.opt.full_paths.discard(other)
        self.opt.highlight = keep
        self._review_changed()
        self._reselect(keep)

    def _exclude_flagged(self):
        if self.res is None:
            return
        flag = self.cb_flag.currentText()
        n = 0
        for cid, fl in zip(self.res.crabs["crab_id"].astype(int), self.res.crabs["flags"].astype(str)):
            hit = bool(fl) if flag == ANY_FLAG else flag in fl.split(";")
            if hit and cid not in self.excluded:
                self.excluded[cid] = fl
                n += 1
        if n:
            self._review_changed()

    def _include_all(self):
        """Include every excluded crab again, except those marked "not a crab"."""
        back = [c for c, why in self.excluded.items() if why != NOT_CRAB]
        for c in back:
            del self.excluded[c]
        if back:
            self._review_changed()

    def _toggle_not_crab(self):
        cid = self.opt.highlight
        if cid is None:
            return
        if self.excluded.get(cid) == NOT_CRAB:
            del self.excluded[cid]
        else:
            self.excluded[cid] = NOT_CRAB
            self.state.checked.pop(cid, None)
        self._review_changed()

    def _toggle_selected_excluded(self):
        cid = self.opt.highlight
        if cid is not None:
            self.set_excluded(cid, cid not in self.excluded)

    def _update_selected_button(self):
        cid = self.opt.highlight
        self.b_excl_one.setText("Include crab" if cid is not None and cid in self.excluded else "Exclude crab")
        self.b_notcrab.setText("It is a crab" if cid is not None and self.excluded.get(cid) == NOT_CRAB
                               else "Not a crab")
        self.b_check.setText("Unmark checked" if cid is not None and cid in self.state.checked else "Mark checked")

    def save_review(self):
        if self.res is None:
            return
        if self._overlay_worker is not None:
            QMessageBox.information(self, "Save review", "The overlay video is being updated. "
                                    "Save when it is done (or cancel it).")
            return
        self.setCursor(Qt.WaitCursor)
        try:
            save_review(self.res.dir, self.state, self.res.config, self.res.obs_raw)
        except Exception as e:  # noqa: BLE001 - show any write error to the user
            QMessageBox.warning(self, "Save review", f"Could not save:\n{e}")
            return
        finally:
            self.unsetCursor()
        self._saved = self.state.copy()        # save_review recorded the redone proofread images
        self.res.reload_info()
        self.res.apply_review(self.state.copy(), analyse=True)   # the viewer shows the saved numbers
        self._review_changed()
        self.reviewSaved.emit()

    # ================================================================== playback
    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
        else:
            if self.res is None:
                return
            if self.k >= len(self.res.frames) - 1:
                self.show_index(0)
            self.btn_play.setText("❚❚")
            self._update_timer()
            self.timer.start()

    def pause(self):
        self.timer.stop()
        self.btn_play.setText("▶")

    def _update_timer(self):
        if self.res is not None:
            self.timer.setInterval(int(1000 / (self.fps_eff * self.cb_speed.currentData())))

    def _tick(self):
        if self.res is None or self.k >= len(self.res.frames) - 1:
            self.pause()
            return
        self.show_index(self.k + 1)

    def step(self, d: int):
        if self.res is not None:
            self.pause()
            self.show_index(int(np.clip(self.k + d, 0, len(self.res.frames) - 1)))

    def _on_slider(self, v: int):
        if v != self.k:
            self.show_index(v)

    def _read(self, f: int) -> np.ndarray | None:
        return self.cap.read(f)

    def show_index(self, k: int):
        if self.res is None or len(self.res.frames) == 0:
            return
        self.k = k
        f = int(self.res.frames[k])
        img = self._read(f)
        if img is None:
            return
        self._raw = img
        self.slider.blockSignals(True)
        self.slider.setValue(k)
        self.slider.blockSignals(False)
        t = f / self.res.fps
        self.lbl_time.setText(f"{t:7.2f} s   frame {f}")
        self._render()
        self._update_table()

    def _render(self):
        if self._raw is None:
            return
        f = int(self.res.frames[self.k])
        rows = self.res.rows_at(f)
        self.view.set_frame(draw_overlay(self._raw, rows.itertuples(), self.res.paths, self.res.sizes,
                                         self.opt, f))

    def _options_changed(self):
        self.opt.boxes = self.cb_boxes.isChecked()
        self.opt.labels = self.cb_labels.isChecked()
        self.opt.heading = self.cb_heading.isChecked()
        self.opt.crab_masks = self.cb_crab_mask.isChecked() and self.cb_crab_mask.isEnabled()
        self.opt.plate_masks = self.cb_plate_mask.isChecked() and self.cb_plate_mask.isEnabled()
        if self.res is not None:
            self.opt.trail_frames = int(self.cb_trail.currentData() * self.res.fps)
        self._render()

    # ================================================================== table
    def _update_table(self, force: bool = False):
        if self.res is None:
            return
        f = int(self.res.frames[self.k])
        rows = self.res.rows_at(f)
        heading = dict(zip(rows["crab_id"].astype(int), rows["body_heading_deg"]))
        ids = sorted(heading) if self.cb_onscreen.isChecked() else self.res.crabs["crab_id"].astype(int).tolist()
        self.lbl_count.setText(f"{len(heading)} on screen · {len(self.res.crabs)} total")

        self.table.blockSignals(True)
        if force or ids != self._table_ids:
            selected = self.opt.highlight
            self.table.setSortingEnabled(False)
            self.table.setRowCount(len(ids))
            crabs = self.res.crabs
            for r, cid in enumerate(ids):
                c = crabs.loc[cid]
                path = QTableWidgetItem()
                path.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                path.setCheckState(Qt.Checked if cid in self.opt.full_paths else Qt.Unchecked)
                path.setData(Qt.UserRole, cid)
                b, g, rr = crab_color(cid)
                path.setBackground(QColor(rr, g, b, 90))
                idi = NumItem(f"#{cid}")
                idi.setData(Qt.UserRole, cid)
                w = c["carapace_width_mm"]
                wi = NumItem(f"{w:.1f} mm" if np.isfinite(w) else "–")
                wi.setData(Qt.UserRole, float(w) if np.isfinite(w) else -1)
                fl = QTableWidgetItem(str(c["flags"]))
                if c["flags"]:
                    fl.setForeground(QColor("#e57373"))
                elif c["checked"]:
                    fl.setText("✓ checked" + (f" ({c['cleared_flags']})" if c["cleared_flags"] else ""))
                    fl.setForeground(QColor("#66bb6a"))
                keep = NumItem()
                keep.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                gone = cid in self.excluded
                keep.setCheckState(Qt.Unchecked if gone else Qt.Checked)
                keep.setData(Qt.UserRole, 0 if gone else 1)
                keep.setData(Qt.UserRole + 1, cid)
                if gone:
                    for it in (idi, wi, fl):
                        it.setForeground(QColor("gray"))
                    fl.setText(NOT_CRAB if self.excluded[cid] == NOT_CRAB else f"excluded ({self.excluded[cid]})")
                self.table.setItem(r, COL_KEEP, keep)
                self.table.setItem(r, COL_PATH, path)
                self.table.setItem(r, COL_ID, idi)
                self.table.setItem(r, COL_HEAD, NumItem())
                self.table.setItem(r, COL_SIZE, wi)
                self.table.setItem(r, COL_FLAGS, fl)
            self.table.setSortingEnabled(True)
            for col in (COL_KEEP, COL_PATH, COL_ID, COL_HEAD, COL_SIZE):
                self.table.resizeColumnToContents(col)
            self._table_ids = ids
            self._reselect(selected)
        for r in range(self.table.rowCount()):  # live heading
            cid = self.table.item(r, COL_ID).data(Qt.UserRole)
            h = heading.get(cid, np.nan)
            it = self.table.item(r, COL_HEAD)
            it.setText(f"{h:5.0f}°" if np.isfinite(h) else "–")
            it.setData(Qt.UserRole, float(h) if np.isfinite(h) else -1)
        self.table.blockSignals(False)

    def _reselect(self, cid):
        self.table.clearSelection()
        if cid is None:
            return
        for r in range(self.table.rowCount()):
            if self.table.item(r, COL_ID).data(Qt.UserRole) == cid:
                self.table.selectRow(r)
                return

    def _on_item_changed(self, item: QTableWidgetItem):
        if item.column() == COL_KEEP:
            self.set_excluded(int(item.data(Qt.UserRole + 1)), item.checkState() != Qt.Checked)
            return
        if item.column() != COL_PATH:
            return
        cid = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked:
            self.opt.full_paths.add(cid)
        else:
            self.opt.full_paths.discard(cid)
        self._render()

    def _set_listed_paths(self, on: bool):
        ids = set(self._table_ids)
        self.opt.full_paths = (self.opt.full_paths | ids) if on else (self.opt.full_paths - ids)
        self._update_table(force=True)
        self._render()

    # ================================================================== selection
    def _on_select(self):
        rows = self.table.selectionModel().selectedRows()
        cid = self.table.item(rows[0].row(), COL_ID).data(Qt.UserRole) if rows else None
        if cid != self.opt.highlight:
            self._show_selected(cid)

    def _on_click(self, x: float, y: float):
        if self.res is None:
            return
        rows = self.res.rows_at(int(self.res.frames[self.k]))
        inside = rows[(rows.box_x1 <= x) & (x <= rows.box_x2) & (rows.box_y1 <= y) & (y <= rows.box_y2)]
        if inside.empty:
            self._show_selected(None)
            self.table.clearSelection()
            return
        d = np.hypot(inside.cx - x, inside.cy - y)
        cid = int(inside.iloc[int(np.argmin(d.to_numpy()))].crab_id)
        self._show_selected(cid)
        self.table.blockSignals(True)
        self._reselect(cid)
        self.table.blockSignals(False)

    def _select_enabled(self, on: bool):
        for b in (self.b_first, self.b_meas, self.b_excl_one, self.b_check, self.b_join, self.b_notcrab):
            b.setEnabled(on)

    def _show_selected(self, cid):
        if self._join_from is not None and cid is not None and cid != self._join_from:
            self._do_join(self._join_from, cid)
            return
        if cid is not None and self.res is not None and cid not in self.res.crabs.index:
            cid = None                              # e.g. merged away by a join
        self.opt.highlight = cid
        self._render()
        self._select_enabled(cid is not None)
        self._update_selected_button()
        if cid is None:
            self.lbl_proof.setPixmap(QPixmap())
            self.lbl_proof.setText("Click a crab in the video or the table.")
            self.lbl_info.setText("")
            return
        c = self.res.crabs.loc[cid]
        img = c["proofread_image"]
        if img:
            pix = QPixmap(str(self.res.dir / img))
            self.lbl_proof.setPixmap(pix.scaled(PROOF_PX, PROOF_PX, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.lbl_proof.setPixmap(QPixmap())
            self.lbl_proof.setText("(no proofread image)")

        def fmt(v, unit="", d=1):
            return f"{v:.{d}f}{unit}" if isinstance(v, (int, float)) and np.isfinite(v) else "–"

        flags = f"<br><span style='color:#e57373'>Flags: {c['flags']}</span>" if c["flags"] else ""
        if c["checked"]:
            flags += "<br><span style='color:#66bb6a'>✓ Checked</span>" + (
                f" <span style='color:gray'>(was: {c['cleared_flags']})</span>" if c["cleared_flags"] else "")
        joined = [b for a, b in self.state.joins if a == cid]
        if joined:
            flags += f"<br>Joined with {', '.join(f'#{b}' for b in joined)}"
            if c["pending"]:
                flags += " <span style='color:#e5a050'>(size, path and measurement frame update on Save)</span>"
        if cid in self.excluded:
            flags += f"<br><span style='color:gray'>Excluded ({self.excluded[cid]})</span>"
        self.lbl_info.setText(
            f"<b>Crab #{cid}</b> · {fmt(c['duration_s'], ' s')} on screen<br>"
            f"Carapace {fmt(c['carapace_width_mm'], ' mm')} × {fmt(c['carapace_length_mm'], ' mm')}"
            f" (median width {fmt(c['median_carapace_width_mm'], ' mm')})<br>"
            f"Net direction {fmt(c['net_direction_deg'], '°', 0)} · mean body heading "
            f"{fmt(c['mean_body_heading_deg'], '°', 0)}<br>"
            f"Path {fmt(c['path_length_m'] * 100, ' cm')} · mean speed {fmt(c['mean_speed_m_s'] * 100, ' cm/s')}"
            f"{flags}")

    def _goto_selected(self, col: str):
        cid = self.opt.highlight
        if cid is None or self.res is None:
            return
        f = int(self.res.crabs.loc[cid][col])
        k = int(np.searchsorted(self.res.frames, f))
        self.pause()
        self.show_index(min(k, len(self.res.frames) - 1))
