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

"""Waveform + transition timeline widget.

Shows the audio amplitude envelope. A slideshow with N images has N
"boundaries" — one exit marker per image, including the last (see
models.Transition). For every image but the last, a boundary's fade is
centered on its cut time and shown as a symmetric shaded region. The
*last* boundary is different: it's the last image's own exit from the
slideshow, its fade happens entirely before its cut time (fading to
background, not crossfading into anything), and its shaded region is
drawn asymmetrically to match — see _redraw_markers(). Dragging a boundary
line moves the cut time; fade duration is set numerically (see
MainWindow's transition table) to avoid ambiguous click-and-drag-edge
interactions.

Boundaries always come in as the *full* N-length list regardless of which
images are enabled/disabled (see MainWindow's docstring) — set_boundaries()
also takes a same-length `active` mask, and a boundary whose entry is False
(its own image is disabled) is tracked internally at its normal index but
never actually added to the plot, so it's neither visible nor
clickable/draggable. Keeping every boundary's index stable (rather than
dropping inactive ones from the list) is what lets the rest of this widget
and MainWindow keep treating "boundary index" and "image row index" as the
same number everywhere else.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout

NORMAL_LINE_PEN = pg.mkPen("#ffcc00", width=2)
SELECTED_LINE_PEN = pg.mkPen("#ff4444", width=3)
NORMAL_REGION_BRUSH = pg.mkBrush(255, 200, 0, 60)
SELECTED_REGION_BRUSH = pg.mkBrush(255, 60, 60, 100)
PLAYHEAD_PEN = pg.mkPen("#4be34b", width=2)

# Zoom bounds for the timeline. Max zoom-out is capped at the whole
# waveform (maxXRange=duration) so scrolling out stops at the "100%" view
# instead of continuing into empty space. Min zoom-in is capped at this
# many seconds of visible audio — well above typical fade durations, so
# there's still plenty of room to fine-tune one transition, but the view
# can't be zoomed down to uselessness.
MIN_ZOOM_SECONDS = 1.0

# Fraction of the currently visible time range panned per "notch" of wheel
# rotation (Qt reports one notch as an angleDelta() of 120) when scrolling
# horizontally. Expressed as a fraction rather than a fixed number of
# seconds so a swipe pans by the same felt amount whether the view is
# zoomed all the way out or in tight on one transition.
PAN_FRACTION_PER_NOTCH = 0.15


class _TimelineViewBox(pg.ViewBox):
    """pg.ViewBox's own wheelEvent zooms on *any* wheel axis, vertical or
    horizontal — which means a Magic Mouse's native left/right scroll
    gesture (or a trackpad's two-finger horizontal swipe) zooms the
    timeline instead of scrolling it, unlike every other horizontally-
    scrollable list in this app (e.g. the thumbnail strip). This override
    keeps vertical wheel motion zooming as before, but routes horizontal
    motion to panning instead.

    Note this handler receives a QGraphicsSceneWheelEvent, not a plain
    QWheelEvent — items inside a QGraphicsScene (ViewBox included) get
    events translated into that older, scene-specific type, which never
    picked up Qt's newer two-axis angleDelta() API and still only exposes
    a single delta() + orientation() pair (this is also why pyqtgraph's
    own ViewBox.wheelEvent, called below via super(), reads ev.delta()
    rather than ev.angleDelta()). A compound gesture with motion on both
    axes arrives as two separate wheelEvent calls, one per orientation,
    rather than one event carrying both — so there's no magnitude
    comparison to make here, just a branch on which axis this particular
    event represents.
    """

    def wheelEvent(self, ev, axis=None):
        if ev.orientation() == Qt.Horizontal:
            width = self.viewRange()[0][1] - self.viewRange()[0][0]
            # Negative sign: swiping left (negative delta) moves the
            # visible window right, i.e. the waveform appears to follow
            # the swipe direction, matching the thumbnail strip's own
            # scroll feel. Flip the sign here if that ends up feeling
            # backwards.
            self.translateBy(x=-ev.delta() / 120.0 * PAN_FRACTION_PER_NOTCH * width)
            ev.accept()
            return
        super().wheelEvent(ev, axis=axis)


class TimelineWidget(QWidget):
    boundaryMoved = Signal(int, float)   # index, new_time
    boundaryClicked = Signal(int)
    seekRequested = Signal(float)        # user dragged the playhead to this time

    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True)

        self._duration = 0.0
        self._boundaries: List[float] = []
        self._fades: List[float] = []
        self._active: List[bool] = []
        self._lines: List[pg.InfiniteLine] = []
        self._regions: List[pg.LinearRegionItem] = []
        self._selected_index: Optional[int] = None
        self._playhead: Optional[pg.InfiniteLine] = None

        self.plot = pg.PlotWidget(background="#1e1e1e", viewBox=_TimelineViewBox())
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.setYRange(0, 1.05)
        self.plot.showGrid(x=True, y=False, alpha=0.2)
        self.plot.setLabel("bottom", "time", units="s")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot)

        # Double-click-to-seek on open waveform. Transition markers and the
        # playhead already handle their own clicks/drags via their own
        # per-item signals (sigClicked / sigPositionChangeFinished); this
        # is scene-level and only acts when the double-click didn't land
        # near one of those.
        self.plot.scene().sigMouseClicked.connect(self._on_scene_clicked)

    # -- waveform ---------------------------------------------------------
    def set_waveform(self, envelope: np.ndarray, duration: float) -> None:
        self._duration = duration
        self.plot.clear()
        self._lines.clear()
        self._regions.clear()

        x = np.linspace(0, duration, len(envelope))
        curve = pg.PlotCurveItem(
            x, envelope, pen=pg.mkPen("#5aa9e6", width=1),
            fillLevel=0, brush=pg.mkBrush(90, 169, 230, 80),
        )
        self.plot.addItem(curve)

        # plot.clear() above wipes every item, so the playhead (like the
        # curve) needs recreating here. Kept separate from self._lines /
        # self._regions so _redraw_markers() — called whenever a boundary
        # or fade is edited — never touches it.
        self._playhead = pg.InfiniteLine(
            pos=0.0, angle=90, movable=True, pen=PLAYHEAD_PEN, bounds=[0, duration],
        )
        self._playhead.setZValue(10)  # draw above the transition lines/regions
        self._playhead.sigPositionChangeFinished.connect(
            lambda: self.seekRequested.emit(float(self._playhead.value()))
        )
        self.plot.addItem(self._playhead)

        self.plot.setXRange(0, duration)
        view_box = self.plot.getPlotItem().getViewBox()
        if duration > 0:
            view_box.setLimits(
                xMin=0, xMax=duration,
                minXRange=min(MIN_ZOOM_SECONDS, duration),
                maxXRange=duration,
            )
        self._redraw_markers()

    # -- playback ---------------------------------------------------------
    def set_playhead(self, t: float) -> None:
        """Move the playhead to `t` without emitting seekRequested (that's
        only for user-initiated drags — see the sigPositionChangeFinished
        wiring above, which setPos here does not trigger)."""
        if self._playhead is not None:
            self._playhead.setPos(t)

    def autoscroll_to_playhead(self, t: float) -> None:
        self._recenter_if_offscreen(t)

    def _on_scene_clicked(self, ev) -> None:
        if self._duration <= 0 or not ev.double() or ev.button() != Qt.LeftButton:
            return
        view_box = self.plot.getPlotItem().getViewBox()
        if not view_box.sceneBoundingRect().contains(ev.scenePos()):
            return  # double-click landed outside the plot area entirely

        t = float(view_box.mapSceneToView(ev.scenePos()).x())

        # Leave it alone if the click is close enough to an existing
        # transition marker that it was probably aimed at that marker, not
        # the open waveform behind it. "Close" is judged in screen pixels
        # (via viewPixelSize) so it means the same thing at any zoom level.
        px_width, _ = view_box.viewPixelSize()
        tolerance = px_width * 8
        active_boundaries = [
            b for b, a in zip(self._boundaries, self._active or [True] * len(self._boundaries)) if a
        ]
        if any(abs(t - b) <= tolerance for b in active_boundaries):
            return

        t = max(0.0, min(t, self._duration))
        self.seekRequested.emit(t)

    # -- boundaries ---------------------------------------------------------
    def set_boundaries(
        self, boundaries: List[float], fades: List[float], active: Optional[List[bool]] = None,
    ) -> None:
        """boundaries: N exit-marker times for N images (one per image,
        including the last). fades: matching durations. active (optional,
        same length): False for a boundary whose owning image is disabled,
        which hides that marker instead of drawing it. Defaults to
        all-True (every boundary shown) if omitted.
        """
        assert len(boundaries) == len(fades)
        if active is None:
            active = [True] * len(boundaries)
        assert len(active) == len(boundaries)
        if len(boundaries) != len(self._boundaries):
            # Structural change (images added/removed) — any prior
            # highlighted transition may no longer refer to the same one.
            self._selected_index = None
        self._boundaries = list(boundaries)
        self._fades = list(fades)
        self._active = list(active)
        self._redraw_markers()

    def set_fade(self, index: int, duration: float) -> None:
        self._fades[index] = duration
        self._redraw_markers()

    def _redraw_markers(self) -> None:
        for ln in self._lines:
            self.plot.removeItem(ln)
        for rg in self._regions:
            self.plot.removeItem(rg)
        self._lines = []
        self._regions = []

        for i, (b, f) in enumerate(zip(self._boundaries, self._fades)):
            active = self._active[i] if i < len(self._active) else True
            selected = i == self._selected_index
            # The last boundary is the last image's own exit marker: its
            # fade happens entirely *before* its cut time (fading to
            # background, see render.py), not centered on it — shade it
            # asymmetrically to match, instead of the normal centered
            # region used for every interior (shared, crossfade) boundary.
            is_tail = i == len(self._boundaries) - 1
            region_range = (b - f, b) if is_tail else (b - f / 2, b + f / 2)
            region = pg.LinearRegionItem(
                values=region_range,
                movable=False,
                brush=SELECTED_REGION_BRUSH if selected else NORMAL_REGION_BRUSH,
                pen=pg.mkPen(None),
            )
            if active:
                self.plot.addItem(region)
            self._regions.append(region)

            line = pg.InfiniteLine(
                pos=b, angle=90, movable=True,
                pen=SELECTED_LINE_PEN if selected else NORMAL_LINE_PEN,
                bounds=[0, self._duration],
            )
            line.sigPositionChangeFinished.connect(
                lambda ln=line, idx=i: self._on_line_moved(idx, ln)
            )
            # sigClicked fires for a plain click (no drag) — distinct from
            # sigPositionChangeFinished, which only fires after an actual
            # drag. Guarded with hasattr since it's a less universally-known
            # part of the API than the drag signals.
            if hasattr(line, "sigClicked"):
                line.sigClicked.connect(lambda ln, ev, idx=i: self._on_line_clicked(idx))
            # Inactive (neighboring image disabled) markers are built but
            # never added to the plot — they stay at their normal index in
            # self._lines/self._regions (everything elsewhere in this
            # class, and MainWindow, indexes by boundary position), but an
            # item that was never added to the scene can't be seen, clicked,
            # or dragged, which is exactly "removed from the timeline" from
            # the user's point of view without disturbing that indexing.
            if active:
                self.plot.addItem(line)
            self._lines.append(line)

    def _on_line_moved(self, index: int, line: pg.InfiniteLine) -> None:
        new_time = float(line.value())
        self._boundaries[index] = new_time
        f = self._fades[index]
        is_tail = index == len(self._boundaries) - 1
        region_range = (new_time - f, new_time) if is_tail else (new_time - f / 2, new_time + f / 2)
        self._regions[index].setRegion(region_range)
        self.boundaryMoved.emit(index, new_time)

    def _on_line_clicked(self, index: int) -> None:
        # Restyle in place — do NOT call _redraw_markers() here. This runs
        # synchronously from inside pyqtgraph's own click-event dispatch
        # (GraphicsScene.mouseReleaseEvent -> sendClickEvent), which still
        # holds a live reference to the very InfiniteLine that was clicked
        # and touches it again right after this handler returns. Removing
        # and recreating that line mid-dispatch deletes its underlying Qt
        # object out from under pyqtgraph, which then crashes with
        # "Internal C++ object (InfiniteLine) already deleted."
        self._selected_index = index
        self._apply_selection_highlight()
        self.boundaryClicked.emit(index)

    def boundaries(self) -> List[float]:
        return list(self._boundaries)

    def fades(self) -> List[float]:
        return list(self._fades)

    def _apply_selection_highlight(self) -> None:
        """Update just the pen/brush of the already-existing lines/regions
        to reflect self._selected_index, without removing or recreating
        any of them (see _on_line_clicked for why that matters)."""
        for i, (line, region) in enumerate(zip(self._lines, self._regions)):
            selected = i == self._selected_index
            line.setPen(SELECTED_LINE_PEN if selected else NORMAL_LINE_PEN)
            region.setBrush(SELECTED_REGION_BRUSH if selected else NORMAL_REGION_BRUSH)

    # -- selection sync (from thumbnail/image-list picks) -------------------
    def reveal_boundary(self, index: int) -> None:
        """Highlight the transition at `index` and, if it's currently
        outside the visible x-range, scroll the plot (minimally — same
        zoom level, just re-centered) so it comes into view.
        """
        if index < 0 or index >= len(self._boundaries):
            return
        self._selected_index = index
        self._apply_selection_highlight()
        self._recenter_if_offscreen(self._boundaries[index])

    def _recenter_if_offscreen(self, t: float) -> None:
        """Re-center the view (same zoom level) on `t`, but only if it's
        currently outside the visible range — used both when a transition
        is revealed via selection sync and, during playback, to autoscroll
        as the playhead moves. Only acting once the target leaves view
        (rather than continuously re-centering every tick) is what gives
        playback its "page forward" scroll behavior for free."""
        view_box = self.plot.getPlotItem().getViewBox()
        (x_min, x_max), _ = view_box.viewRange()
        if x_min <= t <= x_max:
            return  # already visible — leave the current zoom/pan alone
        span = max(x_max - x_min, 1.0)
        new_min = max(0.0, min(t - span / 2, self._duration - span))
        new_max = new_min + span
        self.plot.getPlotItem().setXRange(new_min, new_max, padding=0)
