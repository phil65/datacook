"""Data view (central): the current node's frame or the params preview, plus slot states.

Two prettyqt.dataframes `DataFrameViewer`s, each bound once to a view slot's long-lived holder
(`app.nodes.slot.holder`, `app.preview.slot.holder`); `app.state.display` picks which one
is shown. The view never calls `set_df`: the controllers own the frames. Slot states other
than "ready" show an overlay (prettyqt `MessageOverlay`: "computing…", "recomputing…",
"Not in memory — Recompute", errors with "Go to step"; a step whose code from a file did not
run yet: "Code not run yet" with "Check code…" = `app.code_review_requested`).

Two bars (prettyqt `InfoBar`) above the table: while a preview is open, "Preview — not
applied yet" with Apply / Discard (`app.preview.commit()` / `cancel()`); Enter / Esc do the
same while the preview table has the focus. A display sort shows "Sorted by …" with "Add as
sort step" / "Clear".

Header click = display-only sort (design §12.1): the viewer only emits `sort_requested`
(`sortable=False`), the request becomes `app.state.sort`, and the row permutation (8 bytes
per row, no frame copy) is computed on the view pool (`app.jobs.submit_view`) and applied
on the GUI thread. Selecting another node resets it (AppState). The header context menu
offers "Add as sort step" (a real `sort_rows` node via `app.commands`) and, on the current
step's table, "Transform '<column>'" (`OpActions.column_menu`: the ops that take this
column, by its dtype, started with the column filled in). Scrolling prefetches the next
chunks on the view pool.

While the project has no steps, the node page gives way to the start screen
(`widgets/startscreen.py`: open a data file / project / sample, recent files, drop hint).
The colour scale of numeric cells (`AppSettings.color_scale`, default off) is toggled in
View > "Colour numbers by value" and in the column header menu.
"""

import csv
import io
from typing import TYPE_CHECKING, Any, cast

from prettyqt import iconprovider
from prettyqt.custom_widgets import InfoBar, MessageOverlay
from prettyqt.dataframes.pandaswidgets import DataFrameViewer
from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.app import cellactions
from datacook.app.docks.nodetree import node_label
from datacook.app.docks.params import edit_key
from datacook.app.slots import SlotState
from datacook.app.state import SortSpec
from datacook.app.uimodules import DockSpec
from datacook.app.widgets.startscreen import StartScreen
from datacook.engine import frames
from datacook.engine.ops import rows
from datacook.engine.trust import CodeBlocked
from datacook.i18n import _


if TYPE_CHECKING:
    import concurrent.futures

    from prettyqt.dataframes.pandasmodels import DataFrameModel
    from prettyqt.dataframes.pandasmodels.dataframemodel import SortPermutation

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.app.slots import ViewSlot
    from datacook.app.state import Display


ASCENDING = QtCore.Qt.SortOrder.AscendingOrder
DESCENDING = QtCore.Qt.SortOrder.DescendingOrder
SORT_JOB = "sort"
PREFETCH_PAGE = 512
"""Rows prefetched beyond the visible ones."""
PREFETCH_COLS = 2
"""Extra columns prefetched beyond the visible ones."""
MAX_SELECTED = 1000
"""Selected cells of one column the cell menu reads (more: only the clicked cell counts)."""


class SlotPage(QtWidgets.QWidget):
    """One viewer bound to a slot's holder, with the slot-state overlay."""

    def __init__(self, view: DataView, key: Display, slot: ViewSlot):
        super().__init__(view)
        self.data_view = view
        self.key = key
        self.slot = slot
        self.viewer = DataFrameViewer(slot.holder, sortable=False, sort_mode="permutation")
        self.viewer.setObjectName(f"viewer-{key}")
        model = self.model
        model.set_read_only(True)  # the frame is the cached one: never edit it in place
        model.set_color_values(view.app.state.settings.color_scale)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.viewer)
        self.overlay = MessageOverlay(self)
        self.overlay.setObjectName(f"overlay-{key}")
        self._prefetch_timer = QtCore.QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.setInterval(30)
        self._prefetch_timer.timeout.connect(self.prefetch)
        table = self.viewer.table_data
        table.copy = lambda: _copy_selection(table)
        table.verticalScrollBar().valueChanged.connect(self._schedule_prefetch)
        table.horizontalScrollBar().valueChanged.connect(self._schedule_prefetch)
        slot.holder.changed.connect(self._schedule_prefetch)
        slot.holder.row_marks_changed.connect(self._on_marks_changed)
        slot.state_changed.connect(self._on_state_changed)
        self.viewer.sort_requested.connect(self._on_sort_requested)
        table.selectionModel().currentChanged.connect(self._on_current_cell)
        header = self.viewer.table_columns
        header.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._on_header_menu)
        table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(self._on_cell_menu)

    @property
    def model(self) -> DataFrameModel:
        return cast("DataFrameModel", self.viewer.table_data.get_model(skip_proxies=True))

    def column_name(self, position: int) -> str | None:
        columns = self.model.column_info
        if not 0 <= position < len(columns):
            return None
        return str(columns[position].name)

    def column_position(self, name: str) -> int | None:
        return next((i for i, c in enumerate(self.model.column_info) if str(c.name) == name), None)

    # --- prefetch ----------------------------------------------------------------------
    def prefetch(self) -> None:
        """Convert the visible rows plus one page ahead on the view pool."""
        if self is not self.data_view.page:
            return
        model = self.model
        n_rows = model.rowCount()
        n_cols = model.columnCount()
        if self.slot.holder.df is None or n_rows == 0 or n_cols == 0:
            return
        table = self.viewer.table_data
        first = max(table.rowAt(0), 0)
        last = table.rowAt(table.viewport().height())
        last = n_rows - 1 if last < 0 else last
        first_col = max(table.columnAt(0), 0)
        last_col = table.columnAt(max(table.viewport().width() - 1, 0))
        last_col = n_cols - 1 if last_col < 0 else min(last_col + PREFETCH_COLS, n_cols - 1)
        columns = range(first_col, max(last_col, first_col) + 1)
        self.data_view.app.jobs.submit_view(
            f"prefetch-{self.key}",
            model.prefetch,
            first,
            min(last + PREFETCH_PAGE, n_rows - 1),
            columns,
            on_done=lambda _f: None,
        )

    # --- signals (bound methods: disconnected when the page is destroyed) ---------------
    def _schedule_prefetch(self, *_args: object) -> None:
        self._prefetch_timer.start()

    def _on_marks_changed(self, _origin: object = None) -> None:
        """New marks (e.g. the Groups dock's selection): scroll to one unless one shows."""
        model = self.model
        if model.row_marks is None or self.slot.holder.df is None:
            return
        table = self.viewer.table_data
        first = max(table.rowAt(0), 0)
        last = table.rowAt(table.viewport().height() - 1)
        last = model.rowCount() - 1 if last < 0 else last
        shown = model.next_marked_row(first - 1)
        if shown is not None and shown <= last:
            return
        row = shown if shown is not None else model.next_marked_row()
        if row is not None:
            column = max(table.columnAt(0), 0)
            hint = QtWidgets.QAbstractItemView.ScrollHint.PositionAtTop
            table.scrollTo(model.index(row, column), hint)

    def _on_state_changed(self, _state: str) -> None:
        self.data_view._on_slot_changed(self)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        """Preview page: Enter applies, Esc discards (keys the table does not use)."""
        preview = self.data_view.app.preview
        match edit_key(event) if self.key == "preview" and preview.spec is not None else None:
            case "apply":
                preview.commit()
                event.accept()
            case "discard":
                preview.cancel()
                event.accept()
            case _:
                super().keyPressEvent(event)

    def _on_sort_requested(self, position: int, order: Any) -> None:
        if (name := self.column_name(position)) is not None:
            self.data_view.app.state.sort = SortSpec(name, order == DESCENDING)

    def _on_current_cell(self, current: QtCore.QModelIndex, _previous: object) -> None:
        if current.isValid() and (name := self.column_name(current.column())) is not None:
            self.data_view.app.state.column = name

    def _on_cell_menu(self, pos: QtCore.QPoint) -> None:
        table = self.viewer.table_data
        index = table.indexAt(pos)
        if not index.isValid() or self is not self.data_view.page:
            return
        menu = self.data_view.cell_menu(index.row(), index.column())
        if menu is not None:
            menu.exec(table.viewport().mapToGlobal(pos))
            menu.deleteLater()

    def selected_rows(self, row: int, column: int) -> list[int] | None:
        """Model rows of the selected cells in `column` if the cell (row, column) is one.

        None: more than `MAX_SELECTED` of them (read from the selection ranges, not one
        index per cell: a selected column of a large table stays cheap).
        """
        selection = self.viewer.table_data.selectionModel()
        if selection is None or not selection.isSelected(self.model.index(row, column)):
            return [row]
        rows: list[int] = []
        for part in _ranges(selection):
            if part.left() <= column <= part.right():
                if len(rows) + part.height() > MAX_SELECTED:
                    return None
                rows.extend(range(part.top(), part.bottom() + 1))
        return sorted(set(rows))

    def selected_cell_count(self) -> int:
        selection = self.viewer.table_data.selectionModel()
        if selection is None:
            return 0
        return sum(part.width() * part.height() for part in _ranges(selection))

    def _on_header_menu(self, pos: QtCore.QPoint) -> None:
        header = self.viewer.table_columns
        name = self.column_name(header.indexAt(pos).column())
        if name is None:
            return
        menu = self.data_view.header_menu(name, self.key)
        menu.exec(header.viewport().mapToGlobal(pos))


class DataView(QtWidgets.QWidget):
    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.setObjectName("dataview")
        self.preview_bar = InfoBar(kind="warning", icon=True, parent=self)
        self.preview_bar.setObjectName("preview-bar")
        self.preview_bar.hide()
        self.apply_button = self.preview_bar.add_action("", self._apply)
        self.apply_button.setObjectName("preview-apply")
        self.discard_button = self.preview_bar.add_action("", app.preview.cancel)
        self.discard_button.setObjectName("preview-discard")
        self.sort_bar = InfoBar(kind="info", icon="mdi.sort", parent=self)
        self.sort_bar.setObjectName("sort-bar")
        self.sort_bar.hide()
        self.sort_step_button = self.sort_bar.add_action("", self._add_sort_step_from_bar)
        self.sort_step_button.setObjectName("sort-add-step")
        self.clear_sort_button = self.sort_bar.add_action("", self._clear_sort)
        self.clear_sort_button.setObjectName("sort-clear")
        bars = QtWidgets.QVBoxLayout()
        bars.setContentsMargins(6, 4, 6, 0)
        bars.setSpacing(4)
        bars.addWidget(self.preview_bar)
        bars.addWidget(self.sort_bar)
        self.stack = QtWidgets.QStackedWidget(self)
        self.pages: dict[Display, SlotPage] = {
            "node": SlotPage(self, "node", app.nodes.slot),
            "preview": SlotPage(self, "preview", app.preview.slot),
        }
        for page in self.pages.values():
            self.stack.addWidget(page)
        self.start = StartScreen(app, self)
        self.stack.addWidget(self.start)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bars)
        layout.addWidget(self.stack)
        self._sorting = False
        app.state.display_changed.connect(self._on_display_changed)
        app.state.sort_changed.connect(self._on_sort_changed)
        app.state.preview_changed.connect(self._update_bars)
        app.state.current_changed.connect(self._update_bars)
        app.state.settings_changed.connect(self._on_settings_changed)
        app.state.language_changed.connect(self.retranslate)
        for signal in (app.bridge.nodes_added, app.bridge.nodes_removed):
            signal.connect(self._update_start)
        app.bridge.structure_reset.connect(self._update_start)
        self.retranslate()
        self._on_display_changed(app.state.display)

    # --- public ------------------------------------------------------------------------
    @property
    def page(self) -> SlotPage:
        """The displayed page (node or preview)."""
        return self.pages[self.app.state.display]

    @property
    def viewer(self) -> DataFrameViewer:
        return self.page.viewer

    def is_sorting(self) -> bool:
        return self._sorting

    def is_start_shown(self) -> bool:
        """The start screen is up (no steps in the project, no preview shown)."""
        return self.stack.currentWidget() is self.start

    def set_color_scale(self, on: bool) -> None:
        """Colour numeric cells by value (stored in the settings)."""
        if self.app.state.settings.color_scale != on:
            self.app.state.update_settings(color_scale=on)

    def add_sort_step(self, column: str, descending: bool = False) -> str | None:
        """Add a real `sort_rows` step on the current node (undoable); selects it."""
        current = self.app.state.current
        if current is None or current not in self.app.session:
            return None
        record = rows.SortRows.record(by=[column], ascending=not descending)
        try:
            nid = self.app.commands.add_node(record, [current])
        except Exception as e:  # noqa: BLE001 - shown as a message
            self.app.notify(str(_("Could not add the sort step: {error}")).format(error=e), "error")
            return None
        self.app.state.current = nid
        return nid

    def header_menu(self, column: str, key: Display) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self)
        state = self.app.state
        asc = menu.addAction(str(_("Sort ascending (display only)")))
        asc.triggered.connect(lambda: setattr(state, "sort", SortSpec(column, False)))
        desc = menu.addAction(str(_("Sort descending (display only)")))
        desc.triggered.connect(lambda: setattr(state, "sort", SortSpec(column, True)))
        clear = menu.addAction(str(_("Clear display sort")))
        clear.setEnabled(state.sort is not None)
        clear.triggered.connect(lambda: setattr(state, "sort", None))
        menu.addSeparator()
        descending = (
            state.sort is not None and state.sort.column == column and (state.sort.descending)
        )
        step = menu.addAction(str(_("Add as sort step")))
        step.setObjectName("add-sort-step")
        step.setEnabled(key == "node" and state.current is not None)
        step.triggered.connect(lambda: self.add_sort_step(column, descending))
        menu.addSeparator()
        color = menu.addAction(str(_("Colour numbers by value")))
        color.setObjectName("color-scale")
        color.setCheckable(True)
        color.setChecked(state.settings.color_scale)
        color.toggled.connect(self.set_color_scale)
        actions = getattr(self.window(), "op_actions", None)
        if key == "node" and actions is not None:
            menu.addSeparator()
            menu.addMenu(actions.column_menu(column, menu))
        return menu

    # --- cell menu ---------------------------------------------------------------------
    def steps_allowed(self) -> bool:
        """Cell actions may add steps: the current step's computed table is shown."""
        page = self.page
        current = self.app.state.current
        return (
            page.key == "node"
            and current is not None
            and current in self.app.session
            and page.slot.node_id == current
            and page.slot.state == SlotState.READY
        )

    def cell_info(self, row: int, column: int) -> cellactions.CellInfo | None:
        """The clicked cell (model row / column of the shown page) for the step actions.

        None if no step can be added (preview, no table) or the column cannot be named in a
        step (not a string, or a duplicate name). Reads only the clicked / selected cells and
        Arrow's null count (no column scan).
        """
        page = self.page
        frame = page.slot.frame
        if frame is None or not self.steps_allowed():
            return None
        if not (0 <= row < page.model.rowCount() and 0 <= column < frame.shape[1]):
            return None
        name = frames.column_label(frame, column)
        if name is None:
            return None
        value = frames.cell(frame, page.model.source_row(row), column)
        selected_rows = page.selected_rows(row, column)
        selected: list[object] = []
        if selected_rows is not None and len(selected_rows) > 1:
            positions = [page.model.source_row(r) for r in selected_rows]
            selected = frames.cells(frame, positions, column)
        return cellactions.CellInfo(
            column=name,
            kind=frames.kind_of_dtype(frames.dtype_name(frame, column)),
            value=value,
            selected=selected,
            missing_count=frames.known_null_count(frame, column),
            missing=frames.cell_missing(frame, column, value),
        )

    def cell_menu(self, row: int, column: int) -> QtWidgets.QMenu | None:
        """Context menu of a cell of the shown table (model row / column).

        Current step: quick filters and edits from the cell's value (`app.cellactions`), then
        Copy and "Transform '<column>'". Preview: Copy only.
        """
        page = self.page
        frame = page.slot.frame
        if frame is None or not (0 <= row < page.model.rowCount() and 0 <= column < frame.shape[1]):
            return None
        menu = QtWidgets.QMenu(self)
        menu.setObjectName("cell-menu")
        menu.setToolTipsVisible(True)
        info = self.cell_info(row, column)
        op_actions = getattr(self.window(), "op_actions", None)
        if info is not None:
            for entry in cellactions.cell_actions(info):
                if entry is None:
                    menu.addSeparator()
                elif entry.record is not None or op_actions is not None:
                    text = entry.text.replace("&", "&&")  # not a mnemonic: "R&D"
                    action = menu.addAction(_icon(entry.icon), text)
                    action.setObjectName(f"cell-{entry.key}")
                    action.triggered.connect(
                        lambda _checked=False, e=entry, n=page.slot.node_id: self.run_cell_action(
                            e, n
                        )
                    )
            if menu.actions():
                menu.addSeparator()
        value = frames.cell(frame, page.model.source_row(row), column)
        copy = menu.addAction(_icon("mdi.content-copy"), str(_("Copy value")))
        copy.setObjectName("cell-copy")
        copy.setEnabled(not frames.cell_missing(frame, column, value))
        copy.triggered.connect(lambda: _set_clipboard(str(value)))
        if page.selected_cell_count() > 1:
            copy_all = menu.addAction(str(_("Copy selection")))
            copy_all.setObjectName("cell-copy-selection")
            copy_all.setShortcut(QtGui.QKeySequence.StandardKey.Copy)
            copy_all.triggered.connect(page.viewer.table_data.copy)
        label = frame.columns[column]
        if info is not None and op_actions is not None:
            menu.addSeparator()
            menu.addMenu(op_actions.column_menu(str(label), menu))
        return menu

    def run_cell_action(
        self, entry: cellactions.CellAction, node_id: str | None = None
    ) -> str | None:
        """Add the entry's step after the current one (selected), or start its op form.

        `node_id`: the step the menu was built for; nothing happens if another one is
        current by now (e.g. an agent changed the selection while the menu was open).
        Returns the new step's id (None: a form was opened, or nothing was added).
        """
        current = self.app.state.current
        if current is None or current not in self.app.session:
            return None
        if node_id is not None and node_id != current:
            return None
        if entry.record is None:
            op_actions = getattr(self.window(), "op_actions", None)
            if op_actions is not None and entry.op_id is not None:
                op_actions.start(entry.op_id, dict(entry.prefill))
            return None
        try:
            nid = self.app.commands.add_node(entry.record, [current], name=entry.name)
        except Exception as e:  # noqa: BLE001 - shown as a message
            self.app.notify(str(_("Could not add the step: {error}")).format(error=e), "error")
            return None
        self.app.state.current = nid
        return nid

    # --- display / overlay -------------------------------------------------------------
    def _on_display_changed(self, display: Display) -> None:
        self._update_start()
        self.app.state.sort = None  # the sort belonged to the other frame
        self._update_overlay(self.pages[display])
        self.pages[display]._schedule_prefetch()

    def _update_start(self, *_args: object) -> None:
        """Start screen while the project is empty and no preview is shown."""
        display = self.app.state.display
        empty = display == "node" and not self.app.session.roots()
        self.stack.setCurrentWidget(self.start if empty else self.pages[display])

    def _on_slot_changed(self, page: SlotPage) -> None:
        sort = self.app.state.sort
        if (
            page is self.page
            and sort is not None
            and page.slot.state == SlotState.READY
            and page.model.row_order is None
            and not self._sorting
        ):
            self._start_sort(sort)  # a new frame for the same node: sort it again
        self._update_overlay(page)
        if page is not self.page:
            self._update_bars()  # the preview bar shows the preview slot's message

    def _update_overlay(self, page: SlotPage) -> None:
        if page is not self.page:
            return
        slot = page.slot
        overlay = page.overlay
        self._update_bars()
        match slot.state:
            case SlotState.READY:
                overlay.hide_message()
            case SlotState.EMPTY:
                if page.key == "node":
                    overlay.show_message(
                        str(_("No step selected")),
                        str(_("Open a data file or select a step in the tree.")),
                    )
                else:
                    overlay.show_message(str(_("No preview")))
            case SlotState.LOADING:
                overlay.show_message(str(_("Computing…")), self._shape_text(slot), busy=True)
            case SlotState.STALE:
                overlay.show_message(str(_("Recomputing…")), self._shape_text(slot), busy=True)
            case SlotState.EVICTED:
                overlay.show_message(
                    str(_("Not in memory")),
                    self._shape_text(slot),
                    [(str(_("Recompute")), self.app.nodes.recompute)],
                )
            case SlotState.ERROR:
                self._show_error(page)

    def _show_error(self, page: SlotPage) -> None:
        slot = page.slot
        failing = slot.error_node or slot.node_id
        if isinstance(slot.error, CodeBlocked):
            self._show_blocked(page, failing)
            return
        name = node_label(self.app.session, failing) if failing else ""
        title = str(_("Step {name} failed")).format(name=name) if name else str(_("Failed"))
        buttons: list[tuple[str, Any]] = []
        if page.key == "node":
            if failing is not None and failing != slot.node_id:
                buttons.append((str(_("Go to step")), lambda: self._go_to(failing)))
            buttons.append((str(_("Retry")), self.app.nodes.recompute))
        page.overlay.show_message(title, str(slot.error or ""), buttons, kind="error")

    def _show_blocked(self, page: SlotPage, failing: str | None) -> None:
        slot = page.slot
        if failing is None or failing == slot.node_id:
            text = _("This step runs code from the file. Check the code before it runs.")
        else:
            name = node_label(self.app.session, failing)
            text = _("Step {name} runs code from the file. Check the code before it runs.")
            text = str(text).format(name=name)
        buttons: list[tuple[str, Any]] = [
            (str(_("Check code…")), self.app.code_review_requested.emit)
        ]
        if page.key == "node" and failing is not None and failing != slot.node_id:
            buttons.append((str(_("Go to step")), lambda: self._go_to(failing)))
        page.overlay.show_message(str(_("Code not run yet")), str(text), buttons, kind="warning")

    def _go_to(self, nid: str) -> None:
        if nid in self.app.session:
            self.app.state.current = nid

    def _shape_text(self, slot: ViewSlot) -> str:
        parts = []
        if slot.summary is not None:
            parts.append(
                str(_("Last known shape: {rows:,} rows × {columns} columns")).format(  # noqa: RUF001
                    rows=slot.summary.n_rows, columns=slot.summary.n_columns
                )
            )
        if slot.message:
            parts.append(slot.message)
        return "\n".join(parts)

    # --- bars ------------------------------------------------------------------------
    def _apply(self) -> None:
        self.app.preview.commit()

    def _add_sort_step_from_bar(self) -> None:
        if (sort := self.app.state.sort) is not None:
            self.add_sort_step(sort.column, sort.descending)

    def _clear_sort(self) -> None:
        self.app.state.sort = None

    def _update_bars(self, *_args: object) -> None:
        self._update_preview_bar()
        self._update_sort_bar()

    def _update_preview_bar(self) -> None:
        spec = self.app.state.preview
        if spec is None:
            self.preview_bar.hide()
            return
        preview = self.app.preview
        texts = [str(_("Preview — not applied yet"))]
        slot = preview.slot
        if slot.message:
            texts.append(slot.message)
        elif self.app.state.display == "preview" and slot.frame is not None:
            texts.append(str(_("first {rows} rows")).format(rows=len(slot.frame)))
        self.preview_bar.set_text(" · ".join(texts))
        committing = preview.committing
        self.apply_button.setEnabled(spec.params is not None and not committing)
        self.discard_button.setEnabled(not committing)
        if self.preview_bar.isHidden():
            self.preview_bar.show()

    def _update_sort_bar(self) -> None:
        sort = self.app.state.sort
        if self._sorting:
            self.sort_bar.set_text(str(_("Sorting…")))
        elif sort is not None and self.page.model.row_order is not None:
            arrow = "↓" if sort.descending else "↑"
            self.sort_bar.set_text(
                str(_("Sorted by {column} {arrow} (display only)")).format(
                    column=sort.column, arrow=arrow
                )
            )
        else:
            self.sort_bar.hide()
            return
        state = self.app.state
        self.sort_step_button.setEnabled(
            not self._sorting and self.page.key == "node" and state.current in self.app.session
        )
        if self.sort_bar.isHidden():
            self.sort_bar.show()

    # --- display sort ------------------------------------------------------------------
    def _on_sort_changed(self, spec: SortSpec | None) -> None:
        self.app.jobs.cancel(SORT_JOB)
        self._sorting = False
        if spec is None:
            for page in self.pages.values():
                page.viewer.clear_sort()
            self._update_bars()
            return
        self._start_sort(spec)

    def _start_sort(self, spec: SortSpec) -> None:
        page = self.page
        position = page.column_position(spec.column)
        if position is None or page.slot.holder.df is None:
            self._update_bars()
            return
        order = DESCENDING if spec.descending else ASCENDING
        self._sorting = True
        self._update_bars()
        self.app.jobs.submit_view(
            SORT_JOB,
            page.model.compute_sort_permutation,
            position,
            order,
            on_done=lambda future: self._on_sorted(future, page, spec),
        )

    def _on_sorted(
        self,
        future: concurrent.futures.Future[SortPermutation | None],
        page: SlotPage,
        spec: SortSpec,
    ) -> None:
        self._sorting = False
        if self.app.state.sort != spec or page is not self.page:
            self._update_bars()
            return
        try:
            permutation = future.result()
        except Exception as e:  # noqa: BLE001 - shown as a message
            self.app.notify(str(_("Sorting failed: {error}")).format(error=e), "error")
            self.app.state.sort = None  # don't retry on every slot change
            return
        if permutation is not None:
            if page.model.apply_sort_permutation(permutation):
                order = DESCENDING if permutation.descending else ASCENDING
                page.viewer.set_sort_state(permutation.column, order)
            elif page.slot.state == SlotState.READY:
                self._start_sort(spec)  # a new frame arrived meanwhile: sort that one
                return
        self._update_bars()

    # --- settings / language -----------------------------------------------------------
    def _on_settings_changed(self, settings: Any) -> None:
        for page in self.pages.values():
            if page.model.get_color_values() != settings.color_scale:
                page.model.set_color_values(settings.color_scale)

    def retranslate(self, _language: object = None) -> None:
        self.apply_button.setText(str(_("Apply")))
        self.apply_button.setToolTip(str(_("Apply the step (Enter)")))
        self.discard_button.setText(str(_("Discard")))
        self.discard_button.setToolTip(str(_("Discard the changes (Esc)")))
        self.sort_step_button.setText(str(_("Add as sort step")))
        self.clear_sort_button.setText(str(_("Clear")))
        for page in self.pages.values():
            self._update_overlay(page)
        self._update_bars()


def _ranges(selection: QtCore.QItemSelectionModel) -> list[QtCore.QItemSelectionRange]:
    """The rectangles of a selection (not one index per cell)."""
    ranges = selection.selection()
    return [ranges.at(i) for i in range(ranges.count())]


def _icon(name: str) -> QtGui.QIcon:
    try:
        return iconprovider.get_icon(name)
    except Exception:  # noqa: BLE001 - an unknown icon name must not break a menu
        return QtGui.QIcon()


def _set_clipboard(text: str) -> None:
    if (clipboard := QtGui.QGuiApplication.clipboard()) is not None:
        clipboard.setText(text)


def _copy_selection(table: Any) -> None:
    """Copy only the selected rows and columns as Excel-tab CSV (quoting tabs / newlines).

    A single cell is copied as it is, like "Copy value": it goes into text fields, too.
    """
    indexes = table.selectionModel().selection().indexes()
    model = table.frame_model()
    if not indexes or model.source is None:
        return
    selected = {(ix.row(), ix.column()) for ix in indexes}
    rows = sorted({r for r, _c in selected})
    cols = sorted({c for _r, c in selected})
    runs: list[tuple[int, int]] = []
    for r in rows:
        if runs and r == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], r)
        else:
            runs.append((r, r))
    buf = io.StringIO()
    writer = csv.writer(buf, dialect="excel-tab", lineterminator="\n")
    for start, end in runs:
        chunks = model.fetch_window(start, end + 1, cols)
        for r in range(start, end + 1):
            offset = r - start
            row = [
                ""
                if (r, c) not in selected or chunk.values[offset] is None
                else str(chunk.values[offset])
                for c, chunk in zip(cols, chunks, strict=True)
            ]
            if len(selected) == 1:
                _set_clipboard(row[0])
                return
            if row == [""]:  # csv writes `""` for it
                buf.write("\n")
            else:
                writer.writerow(row)
    _set_clipboard(buf.getvalue().removesuffix("\n"))


def create(app: AppController, _window: MainWindow) -> QtWidgets.QWidget:
    return DataView(app)


class ColorScaleAction(QtGui.QAction):
    """View > "Colour numbers by value" (checkable, follows `AppSettings.color_scale`)."""

    def __init__(self, app: AppController, parent: QtCore.QObject):
        super().__init__(parent)
        self.app = app
        self.setObjectName("action-color-scale")
        self.setCheckable(True)
        self.setChecked(app.state.settings.color_scale)
        self.toggled.connect(self._on_toggled)
        app.state.settings_changed.connect(self._on_settings_changed)
        app.state.language_changed.connect(self.retranslate)
        self.retranslate()

    def _on_toggled(self, on: bool) -> None:
        if self.app.state.settings.color_scale != on:
            self.app.state.update_settings(color_scale=on)

    def _on_settings_changed(self, settings: Any) -> None:
        if self.isChecked() != settings.color_scale:
            self.setChecked(settings.color_scale)

    def retranslate(self, _language: object = None) -> None:
        self.setText(str(_("Colour numbers by value")))


def install(app: AppController, window: MainWindow) -> None:
    view = window.menu("view")
    view.addSeparator()
    view.addAction(ColorScaleAction(app, window))


DOCKS = (DockSpec("dataview", _("Data"), "central", create),)
