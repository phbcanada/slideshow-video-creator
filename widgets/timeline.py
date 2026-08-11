"""Waveform + transition timeline widget.

Shows the audio amplitude envelope. A slideshow with N images has N-1
internal transition points ("boundaries") plus an implicit start (0) and
end (audio duration). Each boundary has a nominal cut time and a fade
duration; the fade is centered on the cut time and shown as a shaded
region. Dragging a boundary line moves the cut time; fade duration is set
numerically (see MainWindow's transition table) to avoid ambiguous
click-and-drag-edge interactions.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout


class TimelineWidget(QWidget):
    boundaryMoved = Signal(int, float)   # index, new_time
    boundaryClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True)

        self._duration = 0.0
        self._boundaries: List[float] = []
        self._fades: List[float] = []
        self._lines: List[pg.InfiniteLine] = []
        self._regions: List[pg.LinearRegionItem] = []

        self.plot = pg.PlotWidget(background="#1e1e1e")
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.setYRange(0, 1.05)
        self.plot.showGrid(x=True, y=False, alpha=0.2)
        self.plot.setLabel("bottom", "time", units="s")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot)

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
        self.plot.setXRange(0, duration)
        self._redraw_markers()

    # -- boundaries ---------------------------------------------------------
    def set_boundaries(self, boundaries: List[float], fades: List[float]) -> None:
        """boundaries: N-1 cut times for N images. fades: matching durations."""
        assert len(boundaries) == len(fades)
        self._boundaries = list(boundaries)
        self._fades = list(fades)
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
            region = pg.LinearRegionItem(
                values=(b - f / 2, b + f / 2),
                movable=False,
                brush=pg.mkBrush(255, 200, 0, 60),
                pen=pg.mkPen(None),
            )
            self.plot.addItem(region)
            self._regions.append(region)

            line = pg.InfiniteLine(
                pos=b, angle=90, movable=True,
                pen=pg.mkPen("#ffcc00", width=2),
                bounds=[0, self._duration],
            )
            line.sigPositionChangeFinished.connect(
                lambda ln=line, idx=i: self._on_line_moved(idx, ln)
            )
            self.plot.addItem(line)
            self._lines.append(line)

    def _on_line_moved(self, index: int, line: pg.InfiniteLine) -> None:
        new_time = float(line.value())
        self._boundaries[index] = new_time
        f = self._fades[index]
        self._regions[index].setRegion((new_time - f / 2, new_time + f / 2))
        self.boundaryMoved.emit(index, new_time)

    def boundaries(self) -> List[float]:
        return list(self._boundaries)

    def fades(self) -> List[float]:
        return list(self._fades)
