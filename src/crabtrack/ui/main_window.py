"""Main window: workflow Start → Setup → Parameters → Run → Results → Viewer."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox, QStackedWidget

from crabtrack.pipeline.config import RunConfig
from crabtrack.pipeline.results import Results
from crabtrack.ui.params_page import ParamsPage
from crabtrack.ui.progress_page import ProgressPage
from crabtrack.ui.results_page import ResultsPage
from crabtrack.ui.setup_page import SetupPage
from crabtrack.ui.start_page import StartPage
from crabtrack.ui.viewer_page import ViewerPage


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Crabtrack")
        # 1500 x 920, but never larger than the screen's free area (menu bar and Dock excluded)
        scr = QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr else None
        if avail is not None:
            self.resize(min(1500, avail.width() - 20), min(920, avail.height() - 40))
        else:
            self.resize(1500, 920)
        ini = os.environ.get("CRABTRACK_SETTINGS")  # override (tests), else the user's prefs
        self.settings = QSettings(ini, QSettings.IniFormat) if ini else QSettings("Crabtrack", "Crabtrack")
        self.results: Results | None = None

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.start = StartPage()
        self.setup = SetupPage(status=lambda m, t=0: self.statusBar().showMessage(m, t))
        self.params = ParamsPage()
        self.progress = ProgressPage()
        self.results_page = ResultsPage()
        self.viewer = ViewerPage()
        for p in (self.start, self.setup, self.params, self.progress, self.results_page, self.viewer):
            self.stack.addWidget(p)

        self.start.newRequested.connect(lambda: self.stack.setCurrentWidget(self.setup))
        self.start.openRequested.connect(self.open_results)
        self.setup.backRequested.connect(self.go_start)
        self.setup.nextRequested.connect(self.go_params)
        self.params.backRequested.connect(lambda: self.stack.setCurrentWidget(self.setup))
        self.params.runRequested.connect(self.run)
        self.progress.backRequested.connect(lambda: self.stack.setCurrentWidget(self.params))
        self.progress.finished.connect(self.open_results)
        self.results_page.viewerRequested.connect(self.go_viewer)
        self.results_page.newRequested.connect(self.go_start)
        self.viewer.backRequested.connect(lambda: self.stack.setCurrentWidget(self.results_page))
        self.viewer.reviewSaved.connect(lambda: self.results and self.results_page.show_results(self.results))
        self.go_start()

    # ------------------------------------------------------------------ navigation
    def go_start(self):
        self.start.set_recent(self._recent())
        self.stack.setCurrentWidget(self.start)

    def go_params(self):
        s = self.setup
        last = self.settings.value("last_config", "")
        cfg = RunConfig.from_dict(json.loads(last)) if last else RunConfig()
        cfg.video, cfg.output_dir, cfg.calibration_frame = str(s.source), str(s.output_dir), s.board_frame_idx
        self.params.load_config(cfg)
        self.params.set_video_info(s.fps, s.n_frames / s.fps if s.fps else 0)
        self.stack.setCurrentWidget(self.params)

    def run(self):
        err = self.params.validate()
        if err:
            QMessageBox.warning(self, "Parameters", err)
            return
        s = self.setup
        out = Path(s.output_dir)
        if Results.is_results_dir(out):
            r = QMessageBox.question(self, "Overwrite?",
                                     f"{out} already contains results. Overwrite them?")
            if r != QMessageBox.Yes:
                return
        cfg = self.params.to_config(str(s.source), str(out), s.board_frame_idx)
        self.settings.setValue("last_config", json.dumps(cfg.to_dict()))
        self.stack.setCurrentWidget(self.progress)
        self.progress.start(cfg, s.cal)

    def open_results(self, folder: str = ""):
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Open results folder", str(Path.home()))
            if not folder:
                return
        if not Results.is_results_dir(folder):
            QMessageBox.warning(self, "Open results", "That folder has no Crabtrack results (results.json).")
            return
        try:
            self.results = Results(folder)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Open results", f"Could not load results:\n{e}")
            return
        self._add_recent(folder)
        self._viewer_loaded = False
        self.results_page.show_results(self.results)
        self.stack.setCurrentWidget(self.results_page)

    def go_viewer(self):
        if self.results is None:
            return
        if not Path(self.results.video).exists():
            QMessageBox.warning(self, "Viewer", f"Video not found:\n{self.results.video}")
            return
        if not getattr(self, "_viewer_loaded", False):
            self.viewer.load(self.results)
            self._viewer_loaded = True
        self.stack.setCurrentWidget(self.viewer)

    # ------------------------------------------------------------------ recent results
    def _recent(self) -> list[str]:
        v = self.settings.value("recent_results", "[]")
        try:
            return json.loads(v)
        except (TypeError, ValueError):
            return []

    def _add_recent(self, folder: str):
        folder = str(Path(folder).resolve())
        r = [folder] + [f for f in self._recent() if f != folder]
        self.settings.setValue("recent_results", json.dumps(r[:10]))

    def closeEvent(self, e):
        if self.progress.running:
            r = QMessageBox.question(self, "Quit", "An analysis is running. Cancel it and quit?")
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.progress.cancel()
            self.progress.worker.wait(10000)
        e.accept()
