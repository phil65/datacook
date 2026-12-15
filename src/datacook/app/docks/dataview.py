"""Data view (central): the current node's frame or the params preview, plus slot states.

Two cutepandas `DataFrameViewer`s, each bound once to a view slot's long-lived holder
(`app.nodes.slot.holder`, `app.preview.slot.holder`); `app.state.display` picks which one
is shown. The view never calls `set_df`: the controllers own the frames. Slot states other
than "ready" show an overlay (prettyqt `MessageOverlay`: "computing…", "recomputing…",
"Not in memory — Recompute", errors with "Go to step"; a step whose code from a file did not
run yet: "Code not run yet" with "Check code…", which emits `code_review_requested`).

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

from typing import TYPE_CHECKING, Any, cast

from cutepandas.pandaswidgets import DataFrameViewer
from prettyqt.custom_widgets import InfoBar, MessageOverlay
from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.app.docks.nodetree import node_label
from datacook.app.docks.params import edit_key
from datacook.app.slots import SlotState
from datacook.app.state import SortSpec
from datacook.app.uimodules import DockSpec
from datacook.app.widgets.startscreen import StartScreen
from datacook.engine.ops import rows
from datacook.engine.trust import CodeBlocked
from datacook.i18n import _


if TYPE_CHECKING:
    import concurrent.futures

    from cutepandas.pandasmodels import DataFrameModel
    from cutepandas.pandasmodels.dataframemodel import SortPermutation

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
        table.verticalScrollBar().valueChanged.connect(self._schedule_prefetch)
        table.horizontalScrollBar().valueChanged.connect(self._schedule_prefetch)
        slot.holder.changed.connect(self._schedule_prefetch)
        slot.state_changed.connect(self._on_state_changed)
        self.viewer.sort_requested.connect(self._on_sort_requested)
        table.selectionModel().currentChanged.connect(self._on_current_cell)
        header = self.viewer.table_columns
        header.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._on_header_menu)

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

    def _on_header_menu(self, pos: QtCore.QPoint) -> None:
        header = self.viewer.table_columns
        name = self.column_name(header.indexAt(pos).column())
        if name is None:
            return
        menu = self.data_view.header_menu(name, self.key)
        menu.exec(header.viewport().mapToGlobal(pos))


class DataView(QtWidgets.QWidget):
    code_review_requested = QtCore.Signal()
    """"Check code…" on a step whose code from a file did not run yet (project controller)."""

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
        buttons: list[tuple[str, Any]] = []
        if page.key == "node":
            buttons.append((str(_("Check code…")), self.code_review_requested.emit))
            if failing is not None and failing != slot.node_id:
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
