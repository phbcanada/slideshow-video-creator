"""Main application window: ties thumbnail reordering + waveform timeline
into a Project, and exports it to JSON. Rendering itself is delegated to
render.py, run out-of-process (see render_project()) so the GUI stays
responsive and stays decoupled from ffmpeg.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QProcess
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QTableWidget,
    QTableWidgetItem, QDoubleSpinBox, QFileDialog, QMessageBox, QLabel,
    QPushButton, QStatusBar,
)

from models import Project, ImageSlide, Transition, AudioTrack
from audio import extract_envelope, get_duration
from widgets.thumbnails import ThumbnailList
from widgets.timeline import TimelineWidget

DEFAULT_FADE = 1.0
RENDER_SCRIPT = Path(__file__).resolve().parent.parent / "render.py"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Slideshow Editor")
        self.resize(1200, 700)

        self.audio_path: str | None = None
        self.audio_duration: float = 0.0
        self.boundaries: List[float] = []
        self.fades: List[float] = []
        self.current_project_path: Optional[str] = None  # set once the project has been saved/loaded
        self.render_process: Optional[QProcess] = None

        self._build_ui()
        self._build_menu()

    # -- CLI entry point ---------------------------------------------------
    def load_project(self, path: str) -> None:
        """Load a project JSON given a path (used by both the Open dialog
        and the `python app.py project.json` command-line argument)."""
        project = Project.load(path)
        self.thumbnails.clear()
        self.thumbnails.add_images([img.path for img in project.images])
        if project.audio_tracks:
            self.audio_path = project.audio_tracks[0].path
            self.timeline.set_waveform(extract_envelope(self.audio_path), project.duration)
        self.audio_duration = project.duration
        self.boundaries = [t.at for t in project.transitions]
        self.fades = [t.fade for t in project.transitions]
        self.duration_label.setText(f"Duration: {project.duration:.1f}s")
        self.current_project_path = str(path)
        self._sync_ui_from_state()

    # -- UI construction --------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        self.thumbnails = ThumbnailList()
        self.thumbnails.orderChanged.connect(self._on_order_changed)
        root.addWidget(self.thumbnails)

        splitter = QSplitter(Qt.Horizontal)
        self.timeline = TimelineWidget()
        self.timeline.boundaryMoved.connect(self._on_boundary_moved)
        splitter.addWidget(self.timeline)

        self.transitions_table = QTableWidget(0, 3)
        self.transitions_table.setHorizontalHeaderLabels(["#", "Between", "Fade (s)"])
        self.transitions_table.setMaximumWidth(320)
        splitter.addWidget(self.transitions_table)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

        controls = QHBoxLayout()
        self.duration_label = QLabel("Duration: 0.0s")
        controls.addWidget(self.duration_label)
        controls.addStretch(1)
        export_btn = QPushButton("Export Project JSON…")
        export_btn.clicked.connect(self.export_json)
        controls.addWidget(export_btn)
        render_btn = QPushButton("Render")
        render_btn.clicked.connect(self.render_project)
        controls.addWidget(render_btn)
        root.addLayout(controls)

        self.setStatusBar(QStatusBar())

    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        m.addAction("Open Images…", self.open_images)
        m.addAction("Open Audio…", self.open_audio)
        m.addSeparator()
        m.addAction("Open Project JSON…", self.open_project)
        m.addAction("Export Project JSON…", self.export_json)
        m.addSeparator()
        m.addAction("Quit", self.close)

        r = self.menuBar().addMenu("&Render")
        r.addAction("Render Current Project", self.render_project)

    # -- file actions -----------------------------------------------------
    def open_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose images", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if paths:
            self.thumbnails.add_images(paths)

    def open_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose audio", "", "Audio (*.mp3 *.wav *.m4a *.flac *.ogg)"
        )
        if not path:
            return
        try:
            self.audio_duration = get_duration(path)
            envelope = extract_envelope(path)
        except Exception as e:
            QMessageBox.critical(self, "Audio error", f"Could not read audio:\n{e}")
            return
        self.audio_path = path
        self.timeline.set_waveform(envelope, self.audio_duration)
        self.duration_label.setText(f"Duration: {self.audio_duration:.1f}s")
        self._reset_boundaries_if_needed(force=True)

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "JSON (*.json)")
        if not path:
            return
        self.load_project(path)

    def export_json(self):
        if not self.audio_path:
            QMessageBox.warning(self, "No audio", "Load an audio track first.")
            return
        image_paths = self.thumbnails.image_paths()
        if not image_paths:
            QMessageBox.warning(self, "No images", "Add at least one image.")
            return

        project = Project(
            resolution=(1920, 1080),
            fps=30,
            duration=self.audio_duration,
            audio_tracks=[AudioTrack(path=self.audio_path)],
            images=[ImageSlide(path=p) for p in image_paths],
            transitions=[Transition(at=b, fade=f) for b, f in zip(self.boundaries, self.fades)],
        )
        problems = project.validate()
        if problems:
            QMessageBox.warning(self, "Project has issues", "\n".join(problems))
            return

        path, _ = QFileDialog.getSaveFileName(self, "Export project JSON", "project.json", "JSON (*.json)")
        if not path:
            return
        project.save(path)
        self.current_project_path = path
        self.statusBar().showMessage(f"Saved {path}", 5000)

    # -- rendering (out-of-process, via render.py) -------------------------
    def render_project(self):
        if not self.current_project_path:
            QMessageBox.information(self, "Nothing to render", "Export (save) the project first.")
            return
        if self.render_process is not None and self.render_process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "Already rendering", "A render is already in progress.")
            return

        json_path = Path(self.current_project_path)
        output_path = json_path.with_suffix(".mp4")

        self.statusBar().showMessage(f"Rendering {output_path.name}…")
        proc = QProcess(self)
        proc.setProgram(sys.executable)
        proc.setArguments([str(RENDER_SCRIPT), str(json_path), str(output_path)])
        proc.finished.connect(lambda code, status: self._on_render_finished(proc, output_path, code, status))
        self.render_process = proc
        proc.start()

    def _on_render_finished(self, proc: QProcess, output_path: Path, exit_code: int, exit_status) -> None:
        if exit_code == 0:
            self.statusBar().showMessage(f"Rendered {output_path}", 8000)
        else:
            err = bytes(proc.readAllStandardError()).decode(errors="replace")
            QMessageBox.critical(self, "Render failed", err[-3000:] or f"ffmpeg exited with code {exit_code}.")
            self.statusBar().showMessage("Render failed", 8000)
        self.render_process = None

    # -- state sync -----------------------------------------------------
    def _on_order_changed(self, image_paths: List[str]):
        self._reset_boundaries_if_needed()
        self._sync_ui_from_state()

    def _on_boundary_moved(self, index: int, new_time: float):
        self.boundaries[index] = new_time
        self._refresh_table()

    def _reset_boundaries_if_needed(self, force: bool = False):
        n = self.thumbnails.count()
        needed = max(0, n - 1)
        if force or len(self.boundaries) != needed:
            if self.audio_duration > 0 and n > 1:
                step = self.audio_duration / n
                self.boundaries = [step * (i + 1) for i in range(needed)]
            else:
                self.boundaries = [0.0] * needed
            self.fades = [min(DEFAULT_FADE, self.audio_duration / max(n, 1)) for _ in range(needed)]

    def _sync_ui_from_state(self):
        self.timeline.set_boundaries(self.boundaries, self.fades)
        self._refresh_table()

    def _refresh_table(self):
        image_paths = self.thumbnails.image_paths()
        self.transitions_table.setRowCount(len(self.boundaries))
        for i in range(len(self.boundaries)):
            self.transitions_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            left = Path(image_paths[i]).name if i < len(image_paths) else "?"
            right = Path(image_paths[i + 1]).name if i + 1 < len(image_paths) else "?"
            self.transitions_table.setItem(i, 1, QTableWidgetItem(f"{left} → {right}"))

            spin = QDoubleSpinBox()
            spin.setRange(0.0, 30.0)
            spin.setSingleStep(0.1)
            spin.setValue(self.fades[i])
            spin.valueChanged.connect(lambda v, idx=i: self._on_fade_changed(idx, v))
            self.transitions_table.setCellWidget(i, 2, spin)

    def _on_fade_changed(self, index: int, value: float):
        self.fades[index] = value
        self.timeline.set_fade(index, value)
