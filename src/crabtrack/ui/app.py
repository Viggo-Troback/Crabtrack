"""Launch the Crabtrack desktop app."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from crabtrack.ui.main_window import MainWindow


def run(path: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Crabtrack")
    win = MainWindow()
    win.show()
    if path:
        win.open_source(path)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1] if len(sys.argv) > 1 else None))
