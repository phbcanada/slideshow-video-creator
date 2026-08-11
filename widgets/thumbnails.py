"""Reorderable image thumbnail strip.

Reordering is implemented with plain mouse events instead of Qt's built-in
QDrag/drag-and-drop pipeline. Qt's `IconMode` + `InternalMove` combination
is unreliable in practice — dropping on top of another item can replace it
instead of inserting before it, and drops are sometimes rejected outright
(the item animates back to its start position) depending on how the view's
dragEnterEvent/canDrop/clearOrRemove machinery interacts with IconMode's
layout code. This is a long-standing, widely-reported Qt issue, not
something fixable with a bit of configuration — see e.g.
https://forum.qt.io/topic/99772/internalmove-for-listview-not-working-when-view-mode-is-iconmode

Rolling reordering by hand with mousePressEvent/mouseMoveEvent/
mouseReleaseEvent avoids that machinery entirely: press-and-hold an item,
drag past a small threshold, and the item under the cursor swaps position
live as you move. Simpler to reason about and to verify by inspection than
the QDrag pipeline's many interacting virtual methods.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, Signal, QSize, QPoint
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QListWidget, QListWidgetItem, QAbstractItemView, QApplication,
)


class ThumbnailList(QListWidget):
    """Horizontal icon-mode list. Press-and-drag an item to reorder; emits
    orderChanged with the new ordered list of image paths whenever the
    order changes (by drag or by add/remove).
    """

    orderChanged = Signal(list)

    def __init__(self, parent=None, thumb_size: int = 120):
        super().__init__(parent)
        self.setViewMode(QListWidget.IconMode)
        self.setFlow(QListWidget.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QListWidget.Static)
        self.setDragDropMode(QAbstractItemView.NoDragDrop)  # reordering is hand-rolled below
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setIconSize(QSize(thumb_size, thumb_size))
        self.setResizeMode(QListWidget.Adjust)
        self.setSpacing(6)
        self.setFixedHeight(thumb_size + 40)

        self._press_item: Optional[QListWidgetItem] = None
        self._press_pos: Optional[QPoint] = None
        self._dragging = False

    # -- population -----------------------------------------------------
    def add_images(self, paths: List[str]) -> None:
        for p in paths:
            item = QListWidgetItem(QIcon(p), Path(p).name)
            item.setData(Qt.UserRole, str(p))
            item.setToolTip(str(p))
            self.addItem(item)
        self._emit_order()

    def remove_selected(self) -> None:
        for item in self.selectedItems():
            self.takeItem(self.row(item))
        self._emit_order()

    def image_paths(self) -> List[str]:
        return [self.item(i).data(Qt.UserRole) for i in range(self.count())]

    # -- manual drag-to-reorder --------------------------------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._press_item = self.itemAt(event.pos())
            self._press_pos = event.pos()
            self._dragging = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press_item is not None and (event.buttons() & Qt.LeftButton):
            if not self._dragging:
                moved = (event.pos() - self._press_pos).manhattanLength()
                if moved >= QApplication.startDragDistance():
                    self._dragging = True
            if self._dragging:
                self._reorder_to(event.pos())
                return  # suppress default rubber-band selection while dragging
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        was_dragging = self._dragging
        self._press_item = None
        self._press_pos = None
        self._dragging = False
        if was_dragging:
            self._emit_order()
            return
        super().mouseReleaseEvent(event)

    def _reorder_to(self, pos: QPoint) -> None:
        target_item = self.itemAt(pos)
        if target_item is None or target_item is self._press_item:
            return
        from_row = self.row(self._press_item)
        to_row = self.row(target_item)
        if from_row == to_row:
            return
        item = self.takeItem(from_row)
        self.insertItem(to_row, item)
        item.setSelected(True)
        self.setCurrentItem(item)

    # -- internals --------------------------------------------------------
    def _emit_order(self, *args) -> None:
        self.orderChanged.emit(self.image_paths())
