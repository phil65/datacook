"""Tables dock: the current tables, i.e. the end of every line of steps (left, above Steps).

The list is derived from the tree (`engine.tables`): adding a step to a table changes its row
in place, a branch adds a row. `TablesModel` holds ids only and reads the session in `data()`;
it never computes a frame, so the shape is empty until a table was computed once. Selecting a
row writes `app.state.current`; while the current step is no table (a middle step), nothing
is selected. Renaming names the table's last step (undoable).
"""

from typing import TYPE_CHECKING, Any

from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.app.docks.nodetree import (
    NODE_ID_ROLE,
    RenameDelegate,
    format_bytes,
    format_shape,
    node_status,
    status_icon,
    status_lines,
)
from datacook.app.uimodules import DockSpec
from datacook.engine.tables import op_title, table_ids, table_name
from datacook.i18n import _


if TYPE_CHECKING:
    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow


type Index = QtCore.QModelIndex | QtCore.QPersistentModelIndex
_ROOT = QtCore.QModelIndex()
HEADERS = (_("Name"), _("Last step"), _("Shape"))


class TablesModel(QtCore.QAbstractTableModel):
    """One row per table; the ids follow the session's structure."""

    synced = QtCore.Signal()
    """The rows match the session again (after every structure change)."""

    def __init__(self, app: AppController, parent: QtCore.QObject | None = None):
        super().__init__(parent)
        self.app = app
        self.session = app.session
        self._ids = list(table_ids(self.session))
        self.syncing = False
        """Rows are being changed: the view's current row moves, that is no user choice."""
        bridge = app.bridge
        for structure in (
            bridge.nodes_added,
            bridge.nodes_removed,
            bridge.nodes_moved,
            bridge.structure_reset,
        ):
            structure.connect(self.sync)
        for content in (
            bridge.nodes_changed,
            bridge.nodes_invalidated,
            bridge.nodes_materialized,
            bridge.nodes_evicted,
            bridge.node_error,
            app.jobs_changed,
            app.state.current_changed,
            app.state.preview_changed,  # pins its inputs
        ):
            content.connect(self.refresh)
        app.state.language_changed.connect(self._on_language)

    def sync(self, *_args: object) -> None:
        """Take over the session's tables, touching only the rows that differ."""
        new = list(table_ids(self.session))
        old = self._ids
        start = 0
        while start < min(len(old), len(new)) and old[start] == new[start]:
            start += 1
        tail = 0
        while tail < min(len(old), len(new)) - start and old[-1 - tail] == new[-1 - tail]:
            tail += 1
        old_end, new_end = len(old) - tail, len(new) - tail
        common = min(old_end, new_end)
        self.syncing = True
        try:
            # remove first, then replace: no id is ever in two rows
            if old_end > common:
                self.beginRemoveRows(_ROOT, common, old_end - 1)
                del old[common:old_end]
                self.endRemoveRows()
            if common > start:
                old[start:common] = new[start:common]
                last = self.index(common - 1, len(HEADERS) - 1)
                self.dataChanged.emit(self.index(start, 0), last)
            if new_end > common:
                self.beginInsertRows(_ROOT, common, new_end - 1)
                old[common:common] = new[common:new_end]
                self.endInsertRows()
        finally:
            self.syncing = False
        self.refresh()
        self.synced.emit()

    def refresh(self, *_args: object) -> None:
        """Repaint every row: a name can come from any earlier step of the line."""
        if self._ids:
            last = self.index(len(self._ids) - 1, len(HEADERS) - 1)
            self.dataChanged.emit(self.index(0, 0), last)

    def _on_language(self, _language: object) -> None:
        self.headerDataChanged.emit(QtCore.Qt.Orientation.Horizontal, 0, len(HEADERS) - 1)
        self.refresh()

    # --- lookups -----------------------------------------------------------------------
    def ids(self) -> list[str]:
        return list(self._ids)

    def node_id(self, index: Index) -> str | None:
        return self._ids[index.row()] if index.isValid() else None

    def index_of(self, nid: str | None) -> QtCore.QModelIndex:
        """The name cell of a table (invalid: `nid` is none)."""
        if nid is None or nid not in self._ids:
            return QtCore.QModelIndex()
        return self.index(self._ids.index(nid), 0)

    def _tooltip(self, nid: str) -> str:
        lines = [table_name(self.session, nid), *status_lines(self.app, nid)]
        if (summary := self.session.summary(nid)) is not None:
            lines.insert(1, f"{format_shape(summary)}, {format_bytes(summary.nbytes)}")
        return "\n".join(lines)

    # --- Qt model API ------------------------------------------------------------------
    def rowCount(self, parent: Index = _ROOT) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._ids)

    def columnCount(self, parent: Index = _ROOT) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(HEADERS)

    def headerData(  # noqa: N802
        self, section: int, orientation: QtCore.Qt.Orientation, role: int = 0
    ) -> Any:
        if (
            orientation == QtCore.Qt.Orientation.Horizontal
            and role == QtCore.Qt.ItemDataRole.DisplayRole
            and 0 <= section < len(HEADERS)
        ):
            return str(HEADERS[section])
        return None

    def flags(self, index: Index) -> QtCore.Qt.ItemFlag:
        flags = super().flags(index)
        if index.isValid() and index.column() == 0:
            flags |= QtCore.Qt.ItemFlag.ItemIsEditable
        return flags

    def data(self, index: Index, role: int = 0) -> Any:  # noqa: PLR0911
        nid = self.node_id(index)
        node = None if nid is None else self.session.get(nid)
        if nid is None or node is None:  # removed, the event is on its way
            return None
        col = index.column()
        match role:
            case QtCore.Qt.ItemDataRole.DisplayRole if col == 1:
                return op_title(self.session, node)
            case QtCore.Qt.ItemDataRole.DisplayRole if col > 1:
                return format_shape(self.session.summary(nid))
            case QtCore.Qt.ItemDataRole.DisplayRole | QtCore.Qt.ItemDataRole.EditRole:
                return table_name(self.session, nid)
            case QtCore.Qt.ItemDataRole.DecorationRole if col == 0:
                return status_icon(node_status(self.app, nid))
            case QtCore.Qt.ItemDataRole.ToolTipRole:
                return self._tooltip(nid)
            case QtCore.Qt.ItemDataRole.TextAlignmentRole if col > 1:
                return int(
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
                )
            case QtCore.Qt.ItemDataRole.ForegroundRole if col > 0:
                return QtGui.QGuiApplication.palette().brush(
                    QtGui.QPalette.ColorRole.PlaceholderText
                )
            case _ if role == NODE_ID_ROLE:
                return nid
        return None

    def setData(self, index: Index, value: Any, role: int = 2) -> bool:  # noqa: N802
        nid = self.node_id(index)
        if nid is None or role != QtCore.Qt.ItemDataRole.EditRole or index.column() != 0:
            return False
        name = str(value).strip()
        if not name or name == table_name(self.session, nid):
            return False
        try:
            self.app.commands.rename(nid, name)
        except Exception as e:  # noqa: BLE001 - shown as a message
            self.app.notify(str(_("Rename failed: {error}")).format(error=e), "error", nid)
            return False
        return True


class TablesWidget(QtWidgets.QWidget):
    """List view over `TablesModel`, synced with `app.state.current`."""

    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.model = TablesModel(app, self)
        self.view = QtWidgets.QTreeView(self)
        self.view.setObjectName("table-list")
        self.view.setModel(self.model)
        self.view.setItemDelegate(RenameDelegate(self.view))
        self.view.setRootIsDecorated(False)
        self.view.setUniformRowHeights(True)
        self.view.setAlternatingRowColors(True)
        self.view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.SelectedClicked)
        header = self.view.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        # F2 from any column (only the name cell is editable); also the context menu
        self.rename_action = QtGui.QAction(str(_("Rename")), self)
        self.rename_action.setShortcut("F2")
        self.rename_action.setShortcutContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.rename_action.triggered.connect(self.edit_name)
        self.view.addAction(self.rename_action)
        self.view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.ActionsContextMenu)
        self._selecting = False
        self.view.selectionModel().currentRowChanged.connect(self._on_row_changed)
        app.state.current_changed.connect(self.select_current)
        app.state.language_changed.connect(self.retranslate)
        self.model.synced.connect(self.select_current)
        self.select_current()

    def retranslate(self, _language: object = None) -> None:
        self.rename_action.setText(str(_("Rename")))

    def edit_name(self) -> None:
        """Open the name editor of the selected table (none selected: nothing)."""
        index = self.model.index_of(self.model.node_id(self.view.currentIndex()))
        if index.isValid():
            self.view.edit(index)

    def _on_row_changed(self, current: QtCore.QModelIndex, _previous: object) -> None:
        if self._selecting or self.model.syncing:
            return
        if (nid := self.model.node_id(current)) is not None and nid in self.app.session:
            self.app.state.current = nid

    def select_current(self, *_args: object) -> None:
        """Select the row of the current step; no selection if it is no table."""
        index = self.model.index_of(self.app.state.current)
        selection = self.view.selectionModel()
        self._selecting = True
        try:
            if not index.isValid():
                selection.clear()
            elif selection.currentIndex().row() != index.row() or not selection.hasSelection():
                self.view.scrollTo(index)
                selection.setCurrentIndex(
                    index,
                    QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect
                    | QtCore.QItemSelectionModel.SelectionFlag.Rows,
                )
        finally:
            self._selecting = False


def create(app: AppController, _window: MainWindow) -> QtWidgets.QWidget:
    return TablesWidget(app)


DOCKS = (DockSpec("tables", _("Tables"), "left", create),)
