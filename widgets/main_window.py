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
    QLabel, QPushButton, QStatusBar, QHeaderView, QProgressDialog,
)

from models import Project, ImageSlide, Transition, AudioTrack
from audio import extract_envelope, get_duration
from widgets.thumbnails import ThumbnailList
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

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.playbackStateChanged.connect(self._on_playback_state_changed)
        self.player.mediaStatusChanged.connect(self._on_media_status_changed)
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(PLAYHEAD_TICK_MS)
        self._playback_timer.timeout.connect(self._on_playback_tick)

        self._build_ui()
        self._build_menu()

        # Window-scoped, not tied to any one widget's focus — but a widget
        # that has its own meaning for Space (a focused checkbox toggling,
        # a focused button activating) still gets first refusal, since Qt
        # only falls through to shortcuts once the focused widget declines
        # the key event.
        self._play_pause_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._play_pause_shortcut.activated.connect(self._toggle_playback)

        self._restore_window_state()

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
        QSettings().setValue("window/geometry", self.saveGeometry())
        super().closeEvent(event)

    # -- CLI entry point ---------------------------------------------------
    def load_project(self, path: str) -> None:
        """Load a project JSON given a path (used by both the Open dialog
        and the `python app.py project.json` command-line argument)."""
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

    # -- UI construction --------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        self.thumbnails = ThumbnailList()
        self.thumbnails.orderChanged.connect(self._on_order_changed)
        self.thumbnails.itemSelectionChanged.connect(self._on_thumbnail_selected)
        root.addWidget(self.thumbnails)

        self.timeline = TimelineWidget()
        self.timeline.boundaryMoved.connect(self._on_boundary_moved)
        self.timeline.boundaryClicked.connect(self._on_transition_clicked)
        self.timeline.seekRequested.connect(self._on_seek_requested)
        root.addWidget(self.timeline, stretch=3)

        transport = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_playback)
        transport.addWidget(self.play_btn)
        self.time_label = QLabel("0:00 / 0:00")
        transport.addWidget(self.time_label)
        transport.addStretch(1)
        root.addLayout(transport)

        # "Image list": one row per image (enable checkbox, filename, fade
        # into the next image), including disabled images — it's the only
        # place a disabled image (removed from the thumbnail strip above)
        # can be found again to re-enable it.
        self.image_table = QTableWidget(0, 3)
        self.image_table.setHorizontalHeaderLabels(["Enabled", "Filename", "Fade to next (s)"])
        self.image_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.image_table.setMaximumHeight(200)
        self.image_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.image_table.setSelectionMode(QTableWidget.SingleSelection)
        self.image_table.itemSelectionChanged.connect(self._on_image_row_selected)
        root.addWidget(self.image_table)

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
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "JSON (*.json)")
        if not path:
            return
        self.load_project(path)

    def export_json(self):
        if not self.audio_path:
            QMessageBox.warning(self, "No audio", "Load an audio track first.")
            return
        if not self.images:
            QMessageBox.warning(self, "No images", "Add at least one image.")
            return

        project = Project(
            resolution=(1920, 1080),
            fps=30,
            duration=self.audio_duration,
            audio_tracks=[AudioTrack(path=self.audio_path)],
            images=[ImageSlide(path=e["path"], fit=e["fit"], enabled=e["enabled"]) for e in self.images],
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

    # -- playback -----------------------------------------------------
    def _load_audio_into_player(self):
        self.player.setSource(QUrl.fromLocalFile(self.audio_path))
        self.play_btn.setEnabled(True)
        self.time_label.setText(f"0:00 / {_fmt_time(self.audio_duration)}")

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

    def _on_fade_changed(self, index: int, value: float):
        self.fades[index] = value
        self.timeline.set_fade(index, value)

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
