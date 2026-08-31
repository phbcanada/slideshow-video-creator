#!/usr/bin/env python3
# Copyright (c) 2026 Paul H. Breslin
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#

"""Entry point for the slideshow editor GUI.

    python app.py                  # start empty
    python app.py project.json     # open an existing project on startup

Requires PySide6 and pyqtgraph (see requirements.txt). Rendering is
handled separately by render.py, which consumes the JSON this app exports.
"""
import argparse
import signal
import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from widgets.main_window import MainWindow


def main():
    ap = argparse.ArgumentParser(description="Slideshow editor GUI.")
    ap.add_argument("project_json", nargs="?", default=None, help="Project JSON to open on startup.")
    args, qt_args = ap.parse_known_args()

    app = QApplication([sys.argv[0]] + qt_args)
    # Needed for QSettings' default constructor (used in MainWindow to
    # remember window position/size) to know where to store things —
    # ~/Library/Preferences/... on macOS, ~/.config/... on Linux, the
    # registry on Windows.
    app.setOrganizationName("phbcanada")
    app.setApplicationName("SlideshowEditor")
    win = MainWindow()
    if args.project_json:
        win.load_project(args.project_json)
    win.show()

    # Ctrl+C in the terminal sends SIGINT, but Qt's event loop is a C-level
    # loop that only hands control back to the Python interpreter
    # occasionally — so Python's default SIGINT handling (raise
    # KeyboardInterrupt) ends up firing in the middle of whatever Qt/
    # pyqtgraph call happens to be running at that moment, which is what
    # produced the "Error calling Python override of
    # QGraphicsWidget::boundingRect()" crash. Installing our own handler
    # that just asks the app to quit — and a periodic no-op timer, so the
    # interpreter actually gets scheduled often enough to notice the
    # signal at all — is the standard fix for this in PySide6/PyQt apps.
    # win.close() rather than app.quit() so this still goes through
    # MainWindow.closeEvent()'s unsaved-changes prompt instead of
    # bypassing it.
    signal.signal(signal.SIGINT, lambda *_: win.close())
    _sigint_pump = QTimer()
    _sigint_pump.timeout.connect(lambda: None)
    _sigint_pump.start(200)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
