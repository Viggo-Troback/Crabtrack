"""Launch the Crabtrack desktop app."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from crabtrack.pipeline.results import Results
from crabtrack.ui.main_window import MainWindow


def run(path: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Crabtrack")
    win = MainWindow()
    win.show()
    if path:
        if Results.is_results_dir(path):
            win.open_results(path)
        elif Path(path).is_file():
            win.setup.open_source(path)
            win.stack.setCurrentWidget(win.setup)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1] if len(sys.argv) > 1 else None))
