"""Entry point for the slideshow editor GUI.

    python app.py                  # start empty
    python app.py project.json     # open an existing project on startup

Requires PySide6 and pyqtgraph (see requirements.txt). Rendering is
handled separately by render.py, which consumes the JSON this app exports.
"""
import argparse
import sys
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
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
