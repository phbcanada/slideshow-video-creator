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

This widget only ever displays *enabled* images — MainWindow keeps the
full image list (enabled and disabled) and adds/removes items here to
match. Each item carries the image's stable id (assigned by MainWindow),
not just its path, so a disabled-then-re-enabled image can be removed and
reinserted precisely even if another image shares the same file path.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, Signal, QSize, QPoint
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QListWidget, QListWidgetItem, QAbstractItemView, QApplication,
)


ID_ROLE = Qt.UserRole + 2


class ThumbnailList(QListWidget):
    """Horizontal icon-mode list. Press-and-drag an item to reorder; emits
    orderChanged with the new ordered list of image ids whenever the order
    changes (by drag, or by add/remove).
    """

    orderChanged = Signal(list)  # List[int] of image ids, in the new order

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
    def add_item(self, image_id: int, path: str, index: Optional[int] = None) -> None:
        """Add a single image, optionally inserted at a specific row (used
        to put a re-enabled image back where it belongs)."""
        item = QListWidgetItem(QIcon(path), Path(path).name)
        item.setData(Qt.UserRole, str(path))
        item.setData(ID_ROLE, image_id)
        item.setToolTip(str(path))
        if index is None or index >= self.count():
            self.addItem(item)
        else:
            self.insertItem(index, item)
        self._emit_order()

    def add_images(self, pairs: List[Tuple[int, str]]) -> None:
        """Bulk-append (image_id, path) pairs, in order."""
        for image_id, path in pairs:
            item = QListWidgetItem(QIcon(path), Path(path).name)
            item.setData(Qt.UserRole, str(path))
            item.setData(ID_ROLE, image_id)
            item.setToolTip(str(path))
            self.addItem(item)
        self._emit_order()

    def remove_by_id(self, image_id: int) -> None:
        for i in range(self.count()):
            if self.item(i).data(ID_ROLE) == image_id:
                self.takeItem(i)
                break
        self._emit_order()

    def remove_selected(self) -> None:
        for item in self.selectedItems():
            self.takeItem(self.row(item))
        self._emit_order()

    def image_paths(self) -> List[str]:
        return [self.item(i).data(Qt.UserRole) for i in range(self.count())]

    def image_ids(self) -> List[int]:
        return [self.item(i).data(ID_ROLE) for i in range(self.count())]

    def selected_id(self) -> Optional[int]:
        """The id of the single selected thumbnail, or None if zero or more
        than one are selected."""
        items = self.selectedItems()
        if len(items) != 1:
            return None
        return items[0].data(ID_ROLE)

    def select_by_id(self, image_id: int) -> bool:
        """Select and scroll to the thumbnail with this id (used when the
        matching row is picked in the image list). Returns False if the
        image isn't currently shown here (e.g. it's disabled)."""
        self.clearSelection()
        for i in range(self.count()):
            item = self.item(i)
            if item.data(ID_ROLE) == image_id:
                item.setSelected(True)
                self.setCurrentItem(item)
                self.scrollToItem(item)
                return True
        return False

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
        self.orderChanged.emit(self.image_ids())
