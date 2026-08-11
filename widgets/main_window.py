"""Main application window: ties thumbnail reordering + waveform timeline
into a Project, and exports it to JSON. Rendering itself is delegated to
render.py, run out-of-process (see render_project()) so the GUI stays
responsive and stays decoupled from ffmpeg.

Image bookkeeping: MainWindow.images is the master, ordered list of every
image added (enabled or not) — each entry is a dict with a stable "id"
(never reused, even across drag-reorders) plus path/fit/enabled. The
thumbnail strip only ever displays *enabled* images; disabling one removes
it from the strip, and re-enabling reinserts it at the position matching
its rank among the master list's other enabled images. boundaries/fades
stay indexed against the *full* master list (like a timeline that assumes
nothing is disabled) — disabled images don't shrink that array, so
re-enabling one restores its original transition timing automatically,
not just its position. render.py (via Project.rendered_clips()) is what
actually drops disabled images and collapses the gaps they leave.
"""
from __future__ import annotations

import bisect
import sys
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QProcess, QTimer, QUrl, QSettings
from PySide6.QtGui import QColor, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTableWidget,
    QTableWidgetItem, QDoubleSpinBox, QCheckBox, QFileDialog, QMessageBox,
    QLabel, QPushButton, QStatusBar, QHeaderView, QProgressDialog, QSlider,
)

from models import Project, ImageSlide, Transition, AudioTrack
from audio import extract_envelope, get_duration
from widgets.thumbnails import ThumbnailList, ID_ROLE
from widgets.timeline import TimelineWidget

DEFAULT_FADE = 0.5
RENDER_SCRIPT = Path(__file__).resolve().parent.parent / "render.py"
PLAYHEAD_TICK_MS = 33  # ~30fps playhead/autoscroll updates while playing


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Slideshow Editor")
        self.resize(1200, 700)

        self.audio_path: str | None = None
        self.audio_duration: float = 0.0
        self.boundaries: List[float] = []
        self.fades: List[float] = []
        self.images: List[dict] = []   # master list: {"id", "path", "fit", "enabled"}
        self._next_id: int = 0
        self.current_project_path: Optional[str] = None  # set once the project has been saved/loaded
        self.render_process: Optional[QProcess] = None
        self.render_dialog: Optional[QProgressDialog] = None
        self._render_canceled = False
        self._syncing_selection = False  # re-entrancy guard for thumbnail <-> image-list selection sync
        self._dirty = False  # True once the in-memory project differs from what's on disk
        self._loading = False  # True while load_project() is repopulating state, to suppress dirty-marking

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.playbackStateChanged.connect(self._on_playback_state_changed)
        self.player.mediaStatusChanged.connect(self._on_media_status_changed)
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(PLAYHEAD_TICK_MS)
        self._playback_timer.timeout.connect(self._on_playback_tick)
        self._playback_selected_boundary: Optional[int] = None  # last "upcoming" row we selected

        self._build_ui()
        self._build_menu()

        # Window-scoped, not tied to any one widget's focus — but a widget
        # that has its own meaning for Space (a focused checkbox toggling,
        # a focused button activating) still gets first refusal, since Qt
        # only falls through to shortcuts once the focused widget declines
        # the key event.
        self._play_pause_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._play_pause_shortcut.activated.connect(self._toggle_playback)

        # "Ctrl+D" in a QKeySequence string is Qt's portable spelling —
        # it becomes Cmd+D on macOS automatically, no platform branching
        # needed.
        self._duplicate_shortcut = QShortcut(QKeySequence("Ctrl+D"), self)
        self._duplicate_shortcut.activated.connect(self._duplicate_selected_image)

        self._save_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        self._save_shortcut.activated.connect(self._save_current)
        self._save_as_shortcut = QShortcut(QKeySequence("Ctrl+Shift+S"), self)
        self._save_as_shortcut.activated.connect(self._save_project_as)

        self._restore_window_state()
        self._update_window_title()

    # -- window geometry persistence ---------------------------------------
    def _restore_window_state(self) -> None:
        """Restore position/size from the last session, if any (first run,
        or a settings file that's been cleared, just keeps the resize(...)
        default set above)."""
        settings = QSettings()
        geometry = settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)

    def closeEvent(self, event) -> None:
        if not self._confirm_discard_changes("closing"):
            event.ignore()
            return
        QSettings().setValue("window/geometry", self.saveGeometry())
        QSettings().setValue("audio/volume", self.volume_slider.value())
        super().closeEvent(event)

    # -- unsaved-changes tracking -------------------------------------------
    def _mark_dirty(self) -> None:
        if self._loading:
            return
        self._dirty = True
        self._update_window_title()

    def _mark_clean(self) -> None:
        self._dirty = False
        self._update_window_title()

    def _update_window_title(self) -> None:
        name = Path(self.current_project_path).name if self.current_project_path else "Untitled"
        star = "*" if self._dirty else ""
        self.setWindowTitle(f"{name}{star} — Slideshow Editor")

    def _confirm_discard_changes(self, verb: str) -> bool:
        """If there are unsaved changes, ask before an action (closing the
        window, opening a different project, rendering) that would
        otherwise lose or ignore them. Returns True if it's safe to
        proceed."""
        if not self._dirty:
            return True
        if verb == "rendering":
            # No sensible "discard" option here — render.py reads the JSON
            # file, not this window's state, so the only choices are save
            # first or don't render.
            buttons = QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel
            message = (
                "You have unsaved changes. Rendering uses the last saved file, not what's "
                "on screen — save now?"
            )
        else:
            buttons = (
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel
            )
            message = f"You have unsaved changes. Save before {verb}?"
        choice = QMessageBox.question(
            self, "Unsaved changes", message, buttons, QMessageBox.StandardButton.Save,
        )
        if choice == QMessageBox.StandardButton.Discard:
            return True
        if choice == QMessageBox.StandardButton.Save:
            return self._save_current()
        return False  # Cancel

    def _save_current(self) -> bool:
        """Save to the already-known path if there is one — no dialog at
        all — otherwise fall back to Save As. Returns True if the project
        ended up saved, False if the user backed out or validation
        failed."""
        if self.current_project_path:
            return self._save_project(self.current_project_path)
        return self._save_project_as()

    def _save_project_as(self) -> bool:
        if not self.audio_path:
            QMessageBox.warning(self, "No audio", "Load an audio track first.")
            return False
        if not self.images:
            QMessageBox.warning(self, "No images", "Add at least one image.")
            return False
        # Default to the current filename, if there is one, rather than
        # always "project.json" — makes this useful for re-saving under a
        # tweaked name instead of just picking a location from scratch.
        default_name = Path(self.current_project_path).name if self.current_project_path else "project.json"
        path, _ = QFileDialog.getSaveFileName(self, "Save Project As", default_name, "JSON (*.json)")
        if not path:
            return False
        return self._save_project(path)

    def _save_project(self, path: str) -> bool:
        project = self._build_project()
        problems = project.validate()
        if problems:
            QMessageBox.warning(self, "Project has issues", "\n".join(problems))
            return False
        project.save(path)
        self.current_project_path = path
        self._mark_clean()
        self.statusBar().showMessage(f"Saved {path}", 5000)
        return True

    def _build_project(self) -> Project:
        return Project(
            resolution=(1920, 1080),
            fps=30,
            duration=self.audio_duration,
            audio_tracks=[AudioTrack(path=self.audio_path)] if self.audio_path else [],
            images=[ImageSlide(path=e["path"], fit=e["fit"], enabled=e["enabled"]) for e in self.images],
            transitions=[Transition(at=b, fade=f) for b, f in zip(self.boundaries, self.fades)],
        )

    # -- CLI entry point ---------------------------------------------------
    def load_project(self, path: str) -> None:
        """Load a project JSON given a path (used by both the Open dialog
        and the `python app.py project.json` command-line argument)."""
        self._loading = True  # suppress dirty-marking while state gets repopulated below
        try:
            project = Project.load(path)
            self.thumbnails.clear()
            self.images = []
            self._next_id = 0
            for img in project.images:
                self.images.append({
                    "id": self._next_id, "path": img.path, "fit": img.fit, "enabled": img.enabled,
                })
                self._next_id += 1

            if project.audio_tracks:
                self.audio_path = project.audio_tracks[0].path
                self.timeline.set_waveform(extract_envelope(self.audio_path), project.duration)
                self._load_audio_into_player()
            self.audio_duration = project.duration
            self.boundaries = [t.at for t in project.transitions]
            self.fades = [t.fade for t in project.transitions]
            self.duration_label.setText(f"Duration: {project.duration:.1f}s")
            self.current_project_path = str(path)

            pairs = [(e["id"], e["path"]) for e in self.images if e["enabled"]]
            self.thumbnails.add_images(pairs)  # triggers _on_order_changed -> _sync_ui_from_state
        finally:
            self._loading = False
        self._mark_clean()

    # -- UI construction --------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        self.thumbnails = ThumbnailList()
        self.thumbnails.orderChanged.connect(self._on_order_changed)
        self.thumbnails.itemSelectionChanged.connect(self._on_thumbnail_selected)
        self.thumbnails.itemDoubleClicked.connect(self._on_thumbnail_double_clicked)
        root.addWidget(self.thumbnails)

        self.timeline = TimelineWidget()
        self.timeline.boundaryMoved.connect(self._on_boundary_moved)
        self.timeline.boundaryClicked.connect(self._on_transition_clicked)
        self.timeline.seekRequested.connect(self._on_seek_requested)
        root.addWidget(self.timeline, stretch=3)

        transport = QHBoxLayout()
        transport.addStretch(1)
        self.play_btn = QPushButton("Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_playback)
        # Fixed width (sized off the wider of "Play"/"Pause", plus button
        # chrome) so toggling the label doesn't reflow the row it's in.
        self.play_btn.setFixedWidth(self.play_btn.fontMetrics().horizontalAdvance("Pause") + 28)
        transport.addWidget(self.play_btn)

        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Same idea — sized for a generous worst case ("99:59 / 99:59")
        # so it doesn't resize as the digits change during playback.
        self.time_label.setFixedWidth(self.time_label.fontMetrics().horizontalAdvance("99:59 / 99:59") + 8)
        transport.addWidget(self.time_label)

        transport.addSpacing(20)
        transport.addWidget(QLabel("Volume:"))
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setFixedWidth(120)
        self.volume_slider.setValue(QSettings().value("audio/volume", 100, type=int))
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        transport.addWidget(self.volume_slider)

        transport.addStretch(1)
        root.addLayout(transport)

        # "Image list": one row per image (enable checkbox, filename, fade
        # into the next image), including disabled images — it's the only
        # place a disabled image (removed from the thumbnail strip above)
        # can be found again to re-enable it. No max-height cap (below) so
        # it can share vertical stretch with the timeline instead of
        # staying pinned to a fixed size while the timeline absorbs all
        # extra window height.
        self.image_table = QTableWidget(0, 4)
        self.image_table.setHorizontalHeaderLabels(["Enabled", "Filename", "Fade to next (s)", "Duration"])
        self.image_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.image_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.image_table.setMinimumHeight(120)
        self.image_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.image_table.setSelectionMode(QTableWidget.SingleSelection)
        self.image_table.itemSelectionChanged.connect(self._on_image_row_selected)
        self.image_table.cellDoubleClicked.connect(self._on_image_cell_double_clicked)
        root.addWidget(self.image_table, stretch=2)

        controls = QHBoxLayout()
        self.duration_label = QLabel("Duration: 0.0s")
        controls.addWidget(self.duration_label)
        controls.addStretch(1)
        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self._save_current)
        controls.addWidget(save_btn)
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
        m.addAction("Save", self._save_current)
        m.addAction("Save As…", self._save_project_as)
        m.addSeparator()
        m.addAction("Quit", self.close)

        r = self.menuBar().addMenu("&Render")
        r.addAction("Render Current Project", self.render_project)

    # -- file actions -----------------------------------------------------
    def open_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose images", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not paths:
            return
        pairs = []
        for p in paths:
            self.images.append({"id": self._next_id, "path": p, "fit": "contain", "enabled": True})
            pairs.append((self._next_id, p))
            self._next_id += 1
        self.thumbnails.add_images(pairs)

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
        self._load_audio_into_player()
        self.duration_label.setText(f"Duration: {self.audio_duration:.1f}s")
        self._reset_boundaries_if_needed(force=True)
        self._sync_ui_from_state()

    def open_project(self):
        if not self._confirm_discard_changes("opening a different project"):
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "JSON (*.json)")
        if not path:
            return
        self.load_project(path)

    # -- playback -----------------------------------------------------
    def _load_audio_into_player(self):
        self.player.setSource(QUrl.fromLocalFile(self.audio_path))
        self.play_btn.setEnabled(True)
        self.time_label.setText(f"0:00 / {_fmt_time(self.audio_duration)}")
        self._playback_selected_boundary = None  # don't carry over a stale index from the last file

    def _on_volume_changed(self, value: int) -> None:
        self.audio_output.setVolume(value / 100.0)

    def _toggle_playback(self):
        if not self.play_btn.isEnabled():
            return  # no audio loaded yet
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _on_playback_state_changed(self, state):
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self.play_btn.setText("Pause")
            self._playback_timer.start()
        else:
            self.play_btn.setText("Play")
            self._playback_timer.stop()

    def _on_media_status_changed(self, status):
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.player.setPosition(0)
            self.timeline.set_playhead(0.0)

    def _on_playback_tick(self):
        t = self.player.position() / 1000.0
        self.timeline.set_playhead(t)
        self.timeline.autoscroll_to_playhead(t)
        self.time_label.setText(f"{_fmt_time(t)} / {_fmt_time(self.audio_duration)}")
        self._update_playback_selection(t)

    def _update_playback_selection(self, t: float) -> None:
        """Keep the *upcoming* transition (and its image, in both the
        thumbnail strip and the image list) selected as playback advances.
        "Upcoming" is the first boundary time still ahead of the playhead —
        bisect_right gives exactly that index, and since row `i`'s own
        outgoing transition is boundaries[i] everywhere else in this file
        (_on_transition_clicked, duplicate, drag-crossover...), that same
        index doubles as the row to select. Re-selecting only happens when
        this index actually changes, i.e. right as playback crosses a
        marker — not on every ~33ms tick.
        """
        if not self.boundaries:
            return
        row = bisect.bisect_right(self.boundaries, t)
        if row == self._playback_selected_boundary:
            return
        self._playback_selected_boundary = row
        self._syncing_selection = True
        try:
            self._select_image_row(row)
            self.thumbnails.select_by_id(self.images[row]["id"])
        finally:
            self._syncing_selection = False
        self._reveal_transition_for_row(row)

    def _on_seek_requested(self, t: float):
        """User either dragged the playhead line, or double-clicked open
        waveform, to request a seek. On a drag the playhead is already
        visually at `t` (that's what was dragged); set_playhead() here is
        a no-op in that case and the one that actually matters for a
        double-click seek, where nothing has moved the line yet."""
        self.player.setPosition(int(t * 1000))
        self.timeline.set_playhead(t)
        self.time_label.setText(f"{_fmt_time(t)} / {_fmt_time(self.audio_duration)}")

    # -- rendering (out-of-process, via render.py) -------------------------
    def render_project(self):
        if not self.current_project_path:
            QMessageBox.information(self, "Nothing to render", "Export (save) the project first.")
            return
        # render.py reads the JSON file, not this window's in-memory state —
        # if there are unsaved edits, rendering now would silently use the
        # stale on-disk version. No "render anyway" option: either save
        # first or cancel.
        if not self._confirm_discard_changes("rendering"):
            return
        if self.render_process is not None and self.render_process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "Already rendering", "A render is already in progress.")
            return

        # Resolve to an absolute path up front: self.current_project_path
        # can be relative (e.g. a relative path passed on the command
        # line), and QUrl.fromLocalFile() — used later to open the
        # rendered video — needs an absolute path to build a valid file://
        # URL. A relative one produces a URL most OS handlers silently
        # fail to open.
        json_path = Path(self.current_project_path).resolve()
        output_path = json_path.with_suffix(".mp4")

        self._render_canceled = False
        dialog = QProgressDialog(f"Rendering {output_path.name}…", "Cancel", 0, 0, self)
        dialog.setWindowTitle("Rendering")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(self._cancel_render)
        self.render_dialog = dialog

        proc = QProcess(self)
        proc.setProgram(sys.executable)
        proc.setArguments([str(RENDER_SCRIPT), str(json_path), str(output_path)])
        proc.finished.connect(lambda code, status: self._on_render_finished(proc, output_path, code, status))
        self.render_process = proc
        proc.start()
        dialog.show()

    def _cancel_render(self):
        self._render_canceled = True
        if self.render_process is not None:
            self.render_process.kill()

    def _on_render_finished(self, proc: QProcess, output_path: Path, exit_code: int, exit_status) -> None:
        # Snapshot before touching the dialog: QProgressDialog.closeEvent()
        # unconditionally emits `canceled`, so closing it programmatically
        # here would otherwise re-enter _cancel_render() and flip this flag
        # to True for a perfectly successful render, right before the check
        # below — which deleted the just-rendered file. Disconnecting first
        # stops that re-entry; the snapshot is a second line of defense.
        was_canceled = self._render_canceled
        if self.render_dialog is not None:
            try:
                self.render_dialog.canceled.disconnect(self._cancel_render)
            except (TypeError, RuntimeError):
                pass
            self.render_dialog.close()
            self.render_dialog = None

        if was_canceled:
            output_path.unlink(missing_ok=True)  # remove whatever partial file ffmpeg left behind
            self.statusBar().showMessage("Render canceled", 5000)
        elif exit_code == 0:
            self.statusBar().showMessage(f"Rendered {output_path}", 8000)
            self._show_render_complete_dialog(output_path)
        else:
            err = bytes(proc.readAllStandardError()).decode(errors="replace")
            QMessageBox.critical(self, "Render failed", err[-3000:] or f"ffmpeg exited with code {exit_code}.")
            self.statusBar().showMessage("Render failed", 8000)
        self.render_process = None

    def _show_render_complete_dialog(self, output_path: Path) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("Render Complete")
        box.setText(f"Render {output_path.name} completed successfully.")
        open_btn = box.addButton("Open Video", QMessageBox.ActionRole)
        continue_btn = box.addButton("Continue", QMessageBox.RejectRole)
        box.setDefaultButton(continue_btn)  # Enter just dismisses, doesn't launch a player
        # Wire the button's own clicked signal directly rather than
        # comparing box.clickedButton() to open_btn after exec() returns —
        # QMessageBox/QAbstractButton wrapper-object comparisons across
        # PySide6's Qt/Python boundary aren't reliably `is`-safe, and this
        # sidesteps the question entirely: it only ever fires for this
        # exact button.
        open_btn.clicked.connect(lambda: self._open_video(output_path))
        box.exec()

    def _open_video(self, output_path: Path) -> None:
        # QDesktopServices.openUrl hands the file to the OS's default
        # handler for it — the Qt-portable equivalent of `open` on macOS,
        # `start` on Windows, and `xdg-open` (or whatever the desktop
        # environment uses) on Linux — so no platform branching is needed.
        # It returns False on failure instead of raising, so surface that
        # rather than failing silently.
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(output_path))):
            QMessageBox.warning(
                self, "Couldn't open video",
                f"Your system didn't open:\n{output_path}\n\n"
                "The render itself succeeded — you may need to open the file manually.",
            )

    # -- state sync -----------------------------------------------------
    def _on_order_changed(self, ids: List[int]):
        """Thumbnail strip changed — either a drag-reorder, or an add/remove
        done directly on the widget (not via the image-list checkbox).
        Reconcile self.images: keep disabled entries exactly where they
        are, and place the (possibly reordered) enabled ids into the
        enabled "slots" in the new order.
        """
        ids_set = set(ids)
        # An enabled entry that vanished from the thumbnail widget without
        # going through _on_enabled_toggled (i.e. a real removal, not a
        # disable) is gone for good.
        self.images = [e for e in self.images if not e["enabled"] or e["id"] in ids_set]

        id_to_entry = {e["id"]: e for e in self.images}
        enabled_positions = [i for i, e in enumerate(self.images) if e["enabled"]]
        for pos, image_id in zip(enabled_positions, ids):
            self.images[pos] = id_to_entry[image_id]

        self._reset_boundaries_if_needed()
        self._sync_ui_from_state()

        # Re-sync selection now that self.images reflects the new order.
        # The thumbnail widget already keeps the dragged item selected
        # throughout the drag (see ThumbnailList._reorder_to), but the
        # itemSelectionChanged signal that selection triggers fires mid-
        # drag, before self.images had caught up to the new order — so the
        # row/transition it revealed at that point was stale. Redo it here
        # now that image order, boundaries, and the table are consistent.
        image_id = self.thumbnails.selected_id()
        if image_id is not None:
            row = next((i for i, e in enumerate(self.images) if e["id"] == image_id), None)
            if row is not None:
                self._syncing_selection = True
                try:
                    self._select_image_row(row)
                finally:
                    self._syncing_selection = False
                self._reveal_transition_for_row(row)

    def _on_boundary_moved(self, index: int, new_time: float):
        """A transition marker finished being dragged. This fires once per
        drag gesture, on mouse-up (TimelineWidget only emits it from
        sigPositionChangeFinished), which is what makes resolving crossovers
        here workable even if the marker crossed several neighbors mid-drag.

        If the drop landed within the marker's existing gap between its
        neighbors, this is just a time update. If it crossed one or more
        neighboring markers, the marker is kept attached to *the same
        image* (the fix the user asked for, over reinterpreting it as a
        different image's transition): that image moves across however
        many neighbors got crossed, and boundaries/fades/image order are
        all re-derived together so the result is still strictly ordered.
        """
        moved_image = self.images[index]
        moved_fade = self.fades[index]
        other_boundaries = self.boundaries[:index] + self.boundaries[index + 1:]

        # Where new_time sorts among every *other* (unmoved) boundary. If
        # that's still `index`, nothing was crossed.
        j = bisect.bisect_left(other_boundaries, new_time)

        if j == index:
            self.boundaries[index] = new_time
            self._sync_ui_from_state()
            return

        other_images = self.images[:index] + self.images[index + 1:]
        other_fades = self.fades[:index] + self.fades[index + 1:]
        self.images = other_images[:j] + [moved_image] + other_images[j:]
        self.boundaries = other_boundaries[:j] + [new_time] + other_boundaries[j:]
        self.fades = other_fades[:j] + [moved_fade] + other_fades[j:]

        # Defer the Qt-side rebuild (thumbnails, timeline redraw, table,
        # selection) to the next event-loop turn rather than doing it here.
        # This handler runs from inside pyqtgraph's own mouse-release
        # dispatch for the very InfiniteLine that just moved; destroying and
        # recreating graphics items in that window is exactly what caused
        # the "Internal C++ object (InfiniteLine) already deleted" crash
        # fixed earlier (see TimelineWidget._on_line_clicked). The plain
        # Python state above is safe to update immediately — only the
        # widget rebuild needs to wait until that dispatch has unwound.
        QTimer.singleShot(0, lambda: self._finish_boundary_reorder(j, moved_image))

    def _finish_boundary_reorder(self, new_index: int, moved_image: dict) -> None:
        self._apply_images_order_to_thumbnails()
        self._sync_ui_from_state()
        self._syncing_selection = True
        try:
            self._select_image_row(new_index)
            self.thumbnails.select_by_id(moved_image["id"])
        finally:
            self._syncing_selection = False
        self.timeline.reveal_boundary(new_index)

    def _apply_images_order_to_thumbnails(self) -> None:
        """Push self.images' current order into the thumbnail strip
        (enabled images only), bypassing the usual orderChanged ->
        _on_order_changed reconciliation. That path exists for the
        opposite direction — the thumbnail widget being the source of
        truth after the user drags a thumbnail. Here, after a timeline-drag
        reorder, self.images is already authoritative and the thumbnail
        widget just needs to catch up."""
        self.thumbnails.blockSignals(True)
        try:
            self.thumbnails.clear()
            pairs = [(e["id"], e["path"]) for e in self.images if e["enabled"]]
            self.thumbnails.add_images(pairs)
        finally:
            self.thumbnails.blockSignals(False)

    def _reset_boundaries_if_needed(self, force: bool = False):
        """Keep existing transition timings untouched whenever possible.

        - force=True (new audio loaded): recompute everything from scratch.
        - image count unchanged (pure reorder, or an enable/disable, which
          never changes len(self.images)): do nothing.
        - images removed: drop the trailing transitions, keep the rest.
        - images appended: keep all existing transitions exactly as they
          are, and only add new ones spanning the time from the last
          existing transition to the end of the audio.
        """
        n = len(self.images)
        needed = max(0, n - 1)

        if force or not self.boundaries:
            if self.audio_duration > 0 and n > 1:
                step = self.audio_duration / n
                self.boundaries = [step * (i + 1) for i in range(needed)]
            else:
                self.boundaries = [0.0] * needed
            self.fades = [min(DEFAULT_FADE, self.audio_duration / max(n, 1)) for _ in range(needed)]
            return

        if needed == len(self.boundaries):
            return  # reorder, enable/disable toggle, or no-op

        if needed < len(self.boundaries):
            self.boundaries = self.boundaries[:needed]
            self.fades = self.fades[:needed]
            return

        # Images appended: divide the leftover time (from the last existing
        # transition to the end of the audio) among the old last image and
        # the newly added ones, leaving everything before that untouched.
        added = needed - len(self.boundaries)
        last_boundary = self.boundaries[-1] if self.boundaries else 0.0
        remaining = max(0.0, self.audio_duration - last_boundary)
        segments = added + 1
        segment_len = remaining / segments if segments else 0.0
        for j in range(1, added + 1):
            self.boundaries.append(last_boundary + j * segment_len)
            self.fades.append(min(DEFAULT_FADE, segment_len))

    def _sync_ui_from_state(self):
        self.timeline.set_boundaries(self.boundaries, self.fades)
        self._refresh_table()
        self._mark_dirty()

    def _refresh_table(self):
        """Rebuild the image list from the master image list (all images,
        enabled or not). The fade column holds the fade *into the next*
        image, so the last row has none (there's no next image).
        """
        n = len(self.images)
        self.image_table.setRowCount(n)
        for i, entry in enumerate(self.images):
            is_enabled = entry["enabled"]

            checkbox = QCheckBox()
            checkbox.setChecked(is_enabled)
            checkbox.toggled.connect(lambda checked, row=i: self._on_enabled_toggled(row, checked))
            self.image_table.setCellWidget(i, 0, checkbox)

            name_item = QTableWidgetItem(Path(entry["path"]).name)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            name_item.setForeground(QColor("black") if is_enabled else QColor("gray"))
            self.image_table.setItem(i, 1, name_item)

            if i < len(self.fades):
                spin = QDoubleSpinBox()
                spin.setRange(0.0, 30.0)
                spin.setSingleStep(0.1)
                spin.setValue(self.fades[i])
                spin.valueChanged.connect(lambda v, idx=i: self._on_fade_changed(idx, v))
                self.image_table.setCellWidget(i, 2, spin)
            else:
                self.image_table.removeCellWidget(i, 2)  # last row: no next image to fade into

        self._update_durations()

    def _update_durations(self) -> None:
        """Fill in the info-only Duration column: on-screen exposure time,
        derived the same way Project.clips() does in models.py (a
        crossfade extends each side's visible time by half the fade), but
        never stored — just recomputed from self.boundaries/self.fades.
        Split out from _refresh_table() so a lone fade edit can refresh
        just this column (see _on_fade_changed) without rebuilding every
        row's checkbox/spinbox widgets.
        """
        n = len(self.images)
        for i, entry in enumerate(self.images):
            start = 0.0 if i == 0 else self.boundaries[i - 1] - self.fades[i - 1] / 2
            end = self.audio_duration if i == n - 1 else self.boundaries[i] + self.fades[i] / 2
            duration_item = QTableWidgetItem(f"{max(0.0, end - start):.2f}s")
            duration_item.setFlags(duration_item.flags() & ~Qt.ItemIsEditable)
            duration_item.setForeground(QColor("black") if entry["enabled"] else QColor("gray"))
            self.image_table.setItem(i, 3, duration_item)

    def _on_fade_changed(self, index: int, value: float):
        self.fades[index] = value
        self.timeline.set_fade(index, value)
        self._update_durations()
        self._mark_dirty()

    def _on_image_row_selected(self):
        if self._syncing_selection:
            return
        rows = {idx.row() for idx in self.image_table.selectedIndexes()}
        if len(rows) != 1:
            return
        row = next(iter(rows))
        if row >= len(self.images):
            return
        self._syncing_selection = True
        try:
            self.thumbnails.select_by_id(self.images[row]["id"])
        finally:
            self._syncing_selection = False
        self._reveal_transition_for_row(row)

    def _on_thumbnail_selected(self):
        if self._syncing_selection:
            return
        image_id = self.thumbnails.selected_id()
        if image_id is None:
            return
        row = next((i for i, e in enumerate(self.images) if e["id"] == image_id), None)
        if row is None:
            return
        self._syncing_selection = True
        try:
            self._select_image_row(row)
        finally:
            self._syncing_selection = False
        self._reveal_transition_for_row(row)

    def _on_transition_clicked(self, index: int):
        """A transition marker was clicked directly on the timeline — select
        (and scroll to) the image it belongs to in both the thumbnail strip
        and the image list. The timeline itself needs no scroll here; it's
        already showing what was just clicked.
        """
        if index >= len(self.images):
            return
        self._syncing_selection = True
        try:
            self._select_image_row(index)
            self.thumbnails.select_by_id(self.images[index]["id"])
        finally:
            self._syncing_selection = False

    def _select_image_row(self, row: int):
        self.image_table.selectRow(row)
        item = self.image_table.item(row, 1)
        if item is not None:
            self.image_table.scrollToItem(item)

    def _reveal_transition_for_row(self, row: int):
        """Scroll/highlight the timeline transition at the end of the image
        in this row. The last image has no outgoing transition, so fall
        back to its incoming one (there's nothing to show for a single,
        transition-less image)."""
        if row < len(self.boundaries):
            idx = row
        elif row > 0 and row - 1 < len(self.boundaries):
            idx = row - 1
        else:
            return
        self.timeline.reveal_boundary(idx)

    def _on_enabled_toggled(self, row: int, checked: bool):
        entry = self.images[row]
        entry["enabled"] = checked
        if checked:
            # Reinsert at the position matching how many enabled images
            # come before it in the master list — restores its old spot.
            index = sum(1 for e in self.images[:row] if e["enabled"])
            self.thumbnails.add_item(entry["id"], entry["path"], index=index)
        else:
            self.thumbnails.remove_by_id(entry["id"])
        # add_item()/remove_by_id() above synchronously emit orderChanged,
        # which re-syncs boundaries/fades and rebuilds this table — nothing
        # left to do here.

    # -- duplicate image ----------------------------------------------------
    def _duplicate_selected_image(self) -> None:
        """Ctrl+D (Cmd+D on macOS) — duplicate whichever image is currently
        selected in the image list."""
        rows = {idx.row() for idx in self.image_table.selectedIndexes()}
        if len(rows) != 1:
            return
        row = next(iter(rows))
        if row >= len(self.images):
            return
        self._duplicate_image(self.images[row]["id"])

    def _on_thumbnail_double_clicked(self, item) -> None:
        image_id = item.data(ID_ROLE)
        if image_id is not None:
            self._duplicate_image(image_id)

    def _on_image_cell_double_clicked(self, row: int, column: int) -> None:
        if column != 1 or row >= len(self.images):  # filename column only
            return
        self._duplicate_image(self.images[row]["id"])

    def _duplicate_image(self, image_id: int) -> None:
        """Insert a copy of the image with this id immediately after it.

        The new image's timing is carved out of the original's own
        on-screen slot (split in half) rather than following
        _reset_boundaries_if_needed()'s normal "images appended" rule,
        which only makes sense for growth at the very end — inserting in
        the middle needs a boundary inserted at the matching position, not
        tacked on after the last one.
        """
        idx = next((i for i, e in enumerate(self.images) if e["id"] == image_id), None)
        if idx is None:
            return
        orig = self.images[idx]

        orig_start = self.boundaries[idx - 1] if idx > 0 else 0.0
        orig_end = self.boundaries[idx] if idx < len(self.boundaries) else self.audio_duration
        mid = (orig_start + orig_end) / 2

        # Replicate the original's existing fade (its fade-to-next, or if
        # it has none — the last image — its fade-from-previous) for the
        # new original-to-duplicate transition, rather than a hard cut.
        # Clamped to the new half-slot's length so it can't ask for a
        # longer fade than the slot it's now in has room for.
        desired_fade = self.fades[idx] if idx < len(self.fades) else (self.fades[idx - 1] if idx > 0 else DEFAULT_FADE)
        half_span = max(0.0, (orig_end - orig_start) / 2)
        new_fade = min(desired_fade, half_span)

        new_entry = {
            "id": self._next_id, "path": orig["path"], "fit": orig["fit"], "enabled": orig["enabled"],
        }
        self._next_id += 1

        self.images.insert(idx + 1, new_entry)
        self.boundaries.insert(idx, mid)
        self.fades.insert(idx, new_fade)

        if new_entry["enabled"]:
            # Position among enabled thumbnails = count of enabled images
            # before it in the master list (same rule _on_enabled_toggled
            # uses). add_item() emits orderChanged -> _on_order_changed,
            # which finds self.images/boundaries already consistent (we
            # just made them so, above) and ends up a no-op reconciliation
            # that still refreshes the timeline/table for us.
            thumb_index = sum(1 for e in self.images[:idx + 1] if e["enabled"])
            self.thumbnails.add_item(new_entry["id"], new_entry["path"], index=thumb_index)
        else:
            self._sync_ui_from_state()

        new_row = idx + 1
        self._syncing_selection = True
        try:
            self._select_image_row(new_row)
            self.thumbnails.select_by_id(new_entry["id"])
        finally:
            self._syncing_selection = False
        self._reveal_transition_for_row(new_row)
