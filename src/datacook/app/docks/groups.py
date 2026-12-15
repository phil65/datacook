"""Groups dock (O4): the groups of the current step, and steps from them.

- Keys: key columns ("Group by", a checkable menu) and / or a time column with a time
  window ("Window": 1min, 1h, 1D, ... like Resample). A time column without a window only
  adds start / end / duration of each group (default: the step's time column,
  `engine.timecol.time_column`).
- The table (`engine.ops.groups.summarize` on the view pool, slot "groups"): keys, rows,
  start / end / duration, statistics of a chosen column (count, mean, min, max, ...) and,
  for a numeric one, its correlation with another column ("Correlation with"). One
  `groupby` over the current step's frame (vectorised, fine on 10M rows); at most
  `groups.MAX_GROUPS` groups are listed (key order), the status line says how many there are.
  Sorting by a header click is display-only.
- Selected groups become `get_groups` steps (`app.groupsteps`; exactly the rows of those
  groups, also for time windows): "Keep" / "Drop" (one step, selected afterwards), "Extract
  each" (one step per group, the current step stays selected), "Apply recipe per group"
  (code approval and columns checked first, then extract each and the recipe on every new
  step: `RecipeController.apply`). "Filter groups…" / "Calculate per group…" open the
  Operations form of `filter_groups` / `group_transform` with the keys filled in
  (`OpActions.start`); a double click previews one group the same way. "Keep groups where"
  takes a condition on the groups' aggregates (`size > 10 and x_mean < 3`): checked here
  (names, columns), then the `filter_groups_expr` form opens with it filled in. Actions only on a
  table of the current step and keys (`is_current()`): while a new one computes the
  selection is cleared and the actions are disabled.
- "Window" lists readable names (`groupsteps.WINDOWS`) and takes a typed pandas frequency,
  used after a pause (`TYPING_DELAY_MS`).
- Selected groups are marked in the data view (display only: no step): their rows
  (`groups.group_rows`, the rows "Keep selected" keeps) are computed on the view pool (slot
  "group-marks", after a short pause in the selection) and set as row marks of the current
  slot's holder (cutepandas >= 0.8: `DataFrameHolder.set_row_marks`; older: no marks). An
  empty selection, a new table or another step clear them (a new frame drops them too).
- Only the current step's computed frame is used (the "current" view slot); the dock keeps
  no frame of its own (the job holds it while it runs). Hidden (a tab behind Code): no work
  until shown (`install()` follows the dock's `visibilityChanged`).
"""

import functools
import logging
from typing import TYPE_CHECKING, Any

from cutepandas.pandasmodels import DataFrameHolder, DataFrameModel
from prettyqt.qt import QtCore, QtGui, QtWidgets
import pydantic

from datacook.app import groupsteps
from datacook.app.docks.nodetree import node_label
from datacook.app.slots import SlotState
from datacook.app.uimodules import DockSpec
from datacook.engine import recipes, timecol
from datacook.engine.frames import kind_of_dtype
from datacook.engine.ops import groups
from datacook.i18n import N_, _, translate


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    import concurrent.futures

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.engine.recipes import Recipe


logger = logging.getLogger(__name__)

GROUPS_SLOT = "groups"
"""`JobRunner` slot of the group table job."""
MARKS_SLOT = "group-marks"
"""`JobRunner` slot of the job finding the selected groups' rows (data view marks)."""
MARK_DELAY_MS = 120
"""The rows of selected groups are found after this pause in the selection."""
WINDOWS = groupsteps.WINDOWS
TYPING_DELAY_MS = 500
"""A typed time window is used after this pause (no grouping per keystroke)."""
MANY_STEPS = 20
"""Extracting more groups than this asks first."""

COLUMN_LABELS = {
    "size": N_("Rows"),
    "start": N_("Start"),
    "end": N_("End"),
    "duration": N_("Duration"),
    "count": N_("count"),
    "mean": N_("mean"),
    "std": N_("std"),
    "min": N_("min"),
    "max": N_("max"),
    "sum": N_("sum"),
    "nunique": N_("distinct"),
}
"""Headers of the table's computed columns (statistics: `<column>: <label>`)."""


class GroupsDock(QtWidgets.QWidget):
    def __init__(
        self,
        app: AppController,
        window: MainWindow | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("groups-dock")
        self.app = app
        self.main_window = window
        self.by: list[str] = []
        self.table: groups.GroupTable | None = None
        """The shown group table."""
        self.table_keys: groups.GroupKeys | None = None
        """The keys `table` was computed for."""
        self._key: tuple[Any, ...] | None = None
        """What the table is (being) computed for: frame, keys, columns."""
        self._table_key: tuple[Any, ...] | None = None
        """What the shown `table` was computed for (actions only while it equals `_key`)."""
        self._alive = [True]
        self._shown = True
        self._dirty = False
        self._columns: list[tuple[str, str]] = []
        self.confirm: Callable[[str], bool] = self._confirm
        """Dialog hook (tests replace it)."""
        self._marks_key: tuple[Any, ...] | None = None
        """What the marks are (being) computed for: frame, keys, groups."""
        self._marking = QtCore.QTimer(self)
        self._marking.setSingleShot(True)
        self._marking.setInterval(MARK_DELAY_MS)
        self._marking.timeout.connect(self.update_marks)

        self.by_label = QtWidgets.QLabel()
        self.by_button = QtWidgets.QToolButton()
        self.by_button.setObjectName("groups-by")
        self.by_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.by_menu = QtWidgets.QMenu(self.by_button)
        self.by_menu.setObjectName("groups-by-menu")
        self.by_menu.triggered.connect(self._on_by_toggled)
        self.by_button.setMenu(self.by_menu)
        self.time_label = QtWidgets.QLabel()
        self.time_combo = QtWidgets.QComboBox()
        self.time_combo.setObjectName("groups-time")
        self.window_label = QtWidgets.QLabel()
        self.window_combo = QtWidgets.QComboBox()
        self.window_combo.setObjectName("groups-window")
        self.window_combo.setEditable(True)
        self.window_combo.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        self.window_combo.addItem("", None)
        for freq, _label in WINDOWS:
            self.window_combo.addItem(freq, freq)
        self.window_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.window_combo.setMinimumContentsLength(10)
        self._typing = QtCore.QTimer(self)
        self._typing.setSingleShot(True)
        self._typing.setInterval(TYPING_DELAY_MS)
        self._typing.timeout.connect(self.refresh)
        self.stats_label = QtWidgets.QLabel()
        self.stats_combo = QtWidgets.QComboBox()
        self.stats_combo.setObjectName("groups-stats")
        self.stats_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.stats_combo.setMinimumContentsLength(8)
        self.corr_label = QtWidgets.QLabel()
        self.corr_combo = QtWidgets.QComboBox()
        self.corr_combo.setObjectName("groups-corr")
        self.corr_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.corr_combo.setMinimumContentsLength(8)
        self.time_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.time_combo.setMinimumContentsLength(8)
        keys_row = QtWidgets.QHBoxLayout()
        keys_row.setSpacing(6)
        for label, field in (
            (self.by_label, self.by_button),
            (self.time_label, self.time_combo),
            (self.window_label, self.window_combo),
            (self.stats_label, self.stats_combo),
            (self.corr_label, self.corr_combo),
        ):
            keys_row.addWidget(label)
            keys_row.addWidget(field)
            keys_row.addSpacing(8)
        keys_row.addStretch(1)

        self.holder = DataFrameHolder(parent=self)
        self.model = DataFrameModel(
            self.holder, sort_mode="permutation", read_only=True, parent=self
        )
        self.view = QtWidgets.QTableView()
        self.view.setObjectName("groups-table")
        self.view.setModel(self.model)
        self.view.setSortingEnabled(True)
        self.view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.view.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.view.setAlternatingRowColors(True)
        self.view.setShowGrid(False)
        self.view.verticalHeader().hide()
        self.view.verticalHeader().setDefaultSectionSize(22)
        self.view.horizontalHeader().setSortIndicatorShown(False)
        self.view.doubleClicked.connect(self._on_double_clicked)
        self.status = QtWidgets.QLabel()
        self.status.setObjectName("groups-status")
        self.status.setWordWrap(True)
        self.status.setEnabled(False)  # greyed out

        self.keep_button = QtWidgets.QPushButton()
        self.keep_button.setObjectName("groups-keep")
        self.keep_button.clicked.connect(lambda: self.keep())
        self.drop_button = QtWidgets.QPushButton()
        self.drop_button.setObjectName("groups-drop")
        self.drop_button.clicked.connect(lambda: self.keep(invert=True))
        self.extract_button = QtWidgets.QPushButton()
        self.extract_button.setObjectName("groups-extract")
        self.extract_button.clicked.connect(lambda: self.extract())
        self.extract_bare_button = QtWidgets.QPushButton()
        self.extract_bare_button.setObjectName("groups-extract-without-keys")
        self.extract_bare_button.clicked.connect(lambda: self.extract(drop_keys=True))
        self.extract_bare_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Shift+E"), self)
        self.extract_bare_shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.extract_bare_shortcut.activated.connect(self._extract_bare_by_key)
        self.recipe_button = QtWidgets.QToolButton()
        self.recipe_button.setObjectName("groups-recipe")
        self.recipe_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.recipe_menu = QtWidgets.QMenu(self.recipe_button)
        self.recipe_menu.aboutToShow.connect(self._fill_recipe_menu)
        self.recipe_button.setMenu(self.recipe_menu)
        for button in (self.by_button, self.recipe_button):  # room for the menu arrow
            button.setStyleSheet("QToolButton { padding: 3px 18px 3px 6px; }")
        self.filter_button = QtWidgets.QPushButton()
        self.filter_button.setObjectName("groups-filter")
        self.filter_button.clicked.connect(lambda: self.start_op(groups.FilterGroups.id))
        self.transform_button = QtWidgets.QPushButton()
        self.transform_button.setObjectName("groups-transform")
        self.transform_button.clicked.connect(lambda: self.start_op(groups.GroupTransform.id))
        self.condition_label = QtWidgets.QLabel()
        self.condition_edit = QtWidgets.QLineEdit()
        self.condition_edit.setObjectName("groups-condition")
        self.condition_edit.setClearButtonEnabled(True)
        self.condition_edit.returnPressed.connect(lambda: self.filter_by_condition())
        self.condition_button = QtWidgets.QPushButton()
        self.condition_button.setObjectName("groups-condition-filter")
        self.condition_button.clicked.connect(lambda: self.filter_by_condition())
        condition_row = QtWidgets.QHBoxLayout()
        condition_row.setSpacing(6)
        condition_row.addWidget(self.condition_label)
        condition_row.addWidget(self.condition_edit, 1)
        condition_row.addWidget(self.condition_button)
        actions_row = QtWidgets.QHBoxLayout()
        actions_row.setSpacing(6)
        for button in (
            self.keep_button,
            self.drop_button,
            self.extract_button,
            self.extract_bare_button,
        ):
            actions_row.addWidget(button)
        actions_row.addWidget(self.recipe_button)
        actions_row.addStretch(1)
        actions_row.addWidget(self.filter_button)
        actions_row.addWidget(self.transform_button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        layout.addLayout(keys_row)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.status)
        layout.addLayout(condition_row)
        layout.addLayout(actions_row)

        self.time_combo.currentIndexChanged.connect(self._on_option_changed)
        self.stats_combo.currentIndexChanged.connect(self._on_option_changed)
        self.corr_combo.currentIndexChanged.connect(self._on_option_changed)
        self.window_combo.currentIndexChanged.connect(self._on_option_changed)
        if (edit := self.window_combo.lineEdit()) is not None:
            edit.textEdited.connect(lambda _text: self._typing.start())
            edit.returnPressed.connect(self._on_option_changed)
        self.view.selectionModel().selectionChanged.connect(self._update_buttons)
        self.view.selectionModel().selectionChanged.connect(self._on_selection_changed)
        # a new table (or none) resets the model: its selection goes without selectionChanged
        self.model.modelReset.connect(self._clear_marks)
        app.nodes.slot.holder.changed.connect(self._on_frame_changed)
        app.nodes.slot.state_changed.connect(self._on_frame_changed)
        app.state.language_changed.connect(self.retranslate)
        alive, jobs = self._alive, app.jobs

        def _on_destroyed(_obj: object = None) -> None:
            alive[0] = False
            jobs.cancel(GROUPS_SLOT)
            jobs.cancel(MARKS_SLOT)

        self.destroyed.connect(_on_destroyed)
        app.closing.connect(lambda: jobs.cancel(GROUPS_SLOT))
        app.closing.connect(lambda: jobs.cancel(MARKS_SLOT))
        self.retranslate()
        self._on_frame_changed()

    # --- the current step's frame ------------------------------------------------------
    def _frame(self) -> Any:
        """The current step's computed frame, or None."""
        slot = self.app.nodes.slot
        if slot.state != SlotState.READY or slot.node_id != self.app.state.current:
            return None
        return slot.holder.df

    def _on_frame_changed(self, *_args: object) -> None:
        frame = self._frame()
        columns = (
            [(str(name), str(dtype)) for name, dtype in frame.dtypes.items()]
            if frame is not None
            else []
        )
        if columns != self._columns and frame is not None:
            self._set_columns(columns)
        self.refresh()

    def _set_columns(self, columns: list[tuple[str, str]]) -> None:
        """Offer the frame's columns; keep the choices that still exist."""
        first = not self._columns
        self._columns = columns
        names = [name for name, _dtype in columns]
        self.by = [c for c in self.by if c in names]
        times = [name for name, dtype in columns if kind_of_dtype(dtype) == "datetime"]
        time = self.time_column() if not first else None
        if first or time not in times:
            current = self.app.state.current
            found = timecol.time_column(self.app.session, current) if current else None
            time = found if found in times else None
        self._fill_combo(self.time_combo, times, time)
        self._fill_combo(self.stats_combo, names, self.stats_column())
        numbers = [name for name, dtype in columns if groups.can_correlate(dtype)]
        self._fill_combo(self.corr_combo, numbers, self.corr_combo.currentData())
        self._fill_by_menu()
        self._update_corr_enabled()

    def _fill_combo(
        self, combo: QtWidgets.QComboBox, names: Sequence[str], value: str | None
    ) -> None:
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem("—", None)
            for name in names:
                combo.addItem(name, name)
            index = combo.findData(value) if value is not None else 0
            combo.setCurrentIndex(max(index, 0))
        finally:
            combo.blockSignals(False)

    def _fill_by_menu(self) -> None:
        self.by_menu.clear()
        for name, dtype in self._columns:
            act = self.by_menu.addAction(name)
            act.setCheckable(True)
            act.setChecked(name in self.by)
            act.setData(name)
            act.setToolTip(dtype)
        self._update_by_text()

    def _update_by_text(self) -> None:
        text = ", ".join(self.by) if self.by else str(_("Choose columns"))
        self.by_button.setText(text if len(text) <= 40 else text[:39] + "…")  # noqa: PLR2004
        self.by_button.setToolTip(", ".join(self.by))

    def _on_by_toggled(self, act: QtGui.QAction) -> None:
        name = act.data()
        if act.isChecked() and name not in self.by:
            self.by.append(name)
        elif not act.isChecked() and name in self.by:
            self.by.remove(name)
        self._update_by_text()
        self.refresh()

    def _on_option_changed(self, *_args: object) -> None:
        self._typing.stop()
        self._update_corr_enabled()
        self.refresh()

    def _update_corr_enabled(self) -> None:
        """A correlation only for a numeric statistics column."""
        dtypes = dict(self._columns)
        stats = self.stats_column()
        dtype = dtypes.get(stats) if stats is not None else None
        self.corr_combo.setEnabled(dtype is not None and groups.can_correlate(dtype))

    # --- options -------------------------------------------------------------------------
    def time_column(self) -> str | None:
        return self.time_combo.currentData()

    def freq(self) -> str | None:
        """The time window: a listed one (by its label) or a typed pandas frequency."""
        text = self.window_combo.currentText().strip()
        index = self.window_combo.findText(text)
        if index >= 0:
            return self.window_combo.itemData(index)
        return text or None

    def stats_column(self) -> str | None:
        return self.stats_combo.currentData()

    def corr_column(self) -> str | None:
        """The column the statistics column is correlated with (if that is numeric)."""
        return self.corr_combo.currentData() if self.corr_combo.isEnabled() else None

    def set_options(
        self,
        *,
        by: Sequence[str] | None = None,
        time_column: str | None = None,
        window: str | None = None,
        stats_column: str | None = None,
        corr_column: str | None = None,
    ) -> None:
        """Set the keys, the statistics column and its correlation (tests, other docks)."""
        if by is not None:
            self.by = list(by)
            self._fill_by_menu()
        for combo, value in (
            (self.time_combo, time_column),
            (self.stats_combo, stats_column),
            (self.corr_combo, corr_column),
        ):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(combo.findData(value), 0) if value is not None else 0)
            combo.blockSignals(False)
        self._update_corr_enabled()
        self.window_combo.blockSignals(True)
        index = self.window_combo.findData(window) if window else 0
        if index >= 0:
            self.window_combo.setCurrentIndex(index)
        else:
            self.window_combo.setEditText(window or "")
        self.window_combo.blockSignals(False)
        self._typing.stop()
        self.refresh()

    def keys(self) -> groups.GroupKeys:
        """The chosen keys; `pydantic.ValidationError` if they are incomplete."""
        freq = self.freq()
        return groups.GroupKeys(
            by=self.by or None,
            time_column=self.time_column() if freq else None,
            freq=freq,
        )

    # --- computing the table -------------------------------------------------------------
    def set_shown(self, shown: bool) -> None:
        self._shown = shown
        if shown and self._dirty:
            self.refresh()

    def refresh(self) -> None:
        """(Re)compute the group table for the current step and the chosen keys."""
        if not self._shown or (self.window().isVisible() and not self.isVisible()):
            self._dirty = True
            self._cancel()
            self._update_buttons()
            return
        self._dirty = False
        frame = self._frame()
        if frame is None:
            self._cancel()
            self._show(None, None)
            self._set_status(str(_("Select a step that has been computed.")))
            return
        if not self.by and not self.freq():
            self._cancel()
            self._show(None, None)
            self._set_status(
                str(_("Choose key columns (Group by) or a time column with a window."))
            )
            return
        try:
            keys = self.keys()
        except pydantic.ValidationError as e:
            self._cancel()
            self._show(None, None)
            self._set_status(_error_text(e), error=True)
            return
        span, stats, corr = self.time_column(), self.stats_column(), self.corr_column()
        key = (id(frame), self.app.nodes.slot.generation, keys, span, stats, corr)
        if key == self._key:
            return
        self._key = key
        self.view.clearSelection()  # the shown groups are not those of the new keys / step
        self._update_buttons()
        self.app.jobs.submit_view(
            GROUPS_SLOT,
            functools.partial(
                groups.summarize, span_column=span, stats_column=stats, corr_column=corr
            ),
            frame,
            keys,
            on_done=functools.partial(self._on_done, key, keys),
        )
        self._set_status(str(_("Grouping…")))

    def _cancel(self) -> None:
        if self._key is not None:
            self.app.jobs.cancel(GROUPS_SLOT)
        self._key = None
        self._clear_marks()

    def _on_done(
        self,
        key: tuple[Any, ...],
        keys: groups.GroupKeys,
        future: concurrent.futures.Future[groups.GroupTable],
    ) -> None:
        if not self._alive[0] or key != self._key:
            return
        try:
            table = future.result()
        except Exception as e:  # noqa: BLE001 - shown in the status line
            self._key = None
            self._show(None, None)
            self._set_status(str(_("Cannot group: {error}")).format(error=e), error=True)
            return
        self._table_key = key
        self._show(table, keys)
        text = str(_("{groups:,} groups · {rows:,} rows")).format(
            groups=table.groups, rows=table.rows
        )
        if table.truncated:
            more = _("showing the first {shown:,} (in key order)")
            text += " · " + str(more).format(shown=len(table.frame))
        self._set_status(text)

    def _show(self, table: groups.GroupTable | None, keys: groups.GroupKeys | None) -> None:
        if table is None:
            self._table_key = None
        self.table = table
        self.table_keys = keys
        self.holder.set_df(None if table is None else self._display_frame(table))
        if table is not None:
            self.view.resizeColumnsToContents()
        self._update_buttons()

    def _display_frame(self, table: groups.GroupTable) -> Any:
        """The table with translated, unique headers."""
        frame = table.frame
        first_stat = frame.shape[1] - len(table.stats)
        labels: list[str] = []
        for position, name in enumerate(frame.columns):
            text = str(name)
            if position >= table.n_keys:
                text = translate(COLUMN_LABELS.get(text, text))
            if position >= first_stat and text == "corr" and table.corr_column is not None:
                label = str(_("correlation with {column}")).format(column=table.corr_column)
                text = f"{table.stats_column}: {label}"
            elif position >= first_stat:
                text = f"{table.stats_column}: {text}"
            unique, n = text, 1
            while unique in labels:
                n += 1
                unique = f"{text} ({n})"
            labels.append(unique)
        return frame.set_axis(labels, axis="columns")

    def _set_status(self, text: str, *, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setEnabled(error)
        self.status.setStyleSheet("color: #b00020;" if error else "")

    # --- selected groups -----------------------------------------------------------------
    def is_current(self) -> bool:
        """Whether the shown table is that of the current step and the chosen keys."""
        return (
            self.table is not None
            and self._key is not None
            and self._key == self._table_key
            and self.app.state.current is not None
        )

    def selected(self) -> list[groupsteps.Group]:
        """Key tuples of the selected groups, in table order (none while recomputing)."""
        if self.table is None or not self.is_current():
            return []
        rows = sorted({
            self.model.source_row(index.row())
            for index in self.view.selectionModel().selectedRows()
        })
        keys = self.table.frame.iloc[:, : self.table.n_keys]
        return [tuple(keys.iloc[row]) for row in rows]

    def select_rows(self, rows: Sequence[int]) -> None:
        """Select table rows (model positions; tests)."""
        selection = self.view.selectionModel()
        selection.clearSelection()
        flags = (
            QtCore.QItemSelectionModel.SelectionFlag.Select
            | QtCore.QItemSelectionModel.SelectionFlag.Rows
        )
        for row in rows:
            selection.select(self.model.index(row, 0), flags)

    # --- marks in the data view ----------------------------------------------------------
    def _holder(self) -> Any:
        """The current slot's holder if cutepandas can mark rows (>= 0.8), else None."""
        holder = self.app.nodes.slot.holder
        return holder if hasattr(holder, "set_row_marks") else None

    def _on_selection_changed(self, *_args: object) -> None:
        if not self.view.selectionModel().hasSelection():
            self.update_marks()  # at once: nothing to compute
        else:
            self._marking.start()

    def _clear_marks(self) -> None:
        self._marking.stop()
        if self._marks_key is not None:
            self.app.jobs.cancel(MARKS_SLOT)
            self._marks_key = None
        holder = self._holder()
        if holder is not None and holder.row_marks is not None:
            holder.set_row_marks(None, origin=self)

    def update_marks(self) -> None:
        """Mark the rows of the selected groups in the data view (computed on the view pool)."""
        self._marking.stop()
        holder = self._holder()
        frame = self._frame()
        chosen = self.selected()
        if holder is None or frame is None or not chosen or self.table_keys is None:
            self._clear_marks()
            return
        try:
            params = groupsteps.keep(self.table_keys, chosen).record.params
        except groupsteps.SelectionError:
            self._clear_marks()
            return
        key = (id(frame), self.app.nodes.slot.generation, params)
        if key == self._marks_key:
            return
        self._marks_key = key
        self.app.jobs.submit_view(  # on_done holds no frame (freed on the release thread)
            MARKS_SLOT,
            groups.group_rows,
            params,
            frame,
            on_done=functools.partial(self._on_marks, key),
        )

    def _on_marks(self, key: tuple[Any, ...], future: concurrent.futures.Future[Any]) -> None:
        if not self._alive[0] or key != self._marks_key:
            return
        holder = self._holder()
        try:
            marks = future.result()
        except Exception:
            logger.debug("cannot mark the selected groups", exc_info=True)
            return
        frame = None if holder is None else holder.df
        if frame is not None and (id(frame), self.app.nodes.slot.generation) == key[:2]:
            holder.set_row_marks(marks, origin=self)  # still the frame they are rows of

    def marks(self) -> Any:
        """The data view's marked rows (boolean mask) or None (tests)."""
        holder = self._holder()
        return None if holder is None else holder.row_marks

    def _update_buttons(self, *_args: object) -> None:
        has_table = self.is_current()
        chosen = has_table and self.view.selectionModel().hasSelection()
        self.keep_button.setEnabled(chosen)
        self.drop_button.setEnabled(chosen)
        self.extract_button.setEnabled(chosen)
        self.extract_bare_button.setEnabled(chosen and self._has_key_columns())
        self.recipe_button.setEnabled(chosen)
        self.filter_button.setEnabled(has_table)
        self.condition_edit.setEnabled(has_table)
        self.condition_button.setEnabled(has_table)
        self.transform_button.setEnabled(has_table)

    def _add(self, parent: str, step: groupsteps.Step) -> str:
        return self.app.commands.add_node(step.record, (parent,), name=step.name)

    def keep(self, *, invert: bool = False) -> str | None:
        """One step keeping (or dropping) the selected groups; it becomes the current step."""
        current = self.app.state.current
        if current is None or self.table_keys is None or not self.is_current():
            return None
        try:
            step = groupsteps.keep(self.table_keys, self.selected(), invert=invert)
        except groupsteps.SelectionError as e:
            self.app.notify(str(e), "warning")
            return None
        new = self._add(current, step)
        self.app.state.current = new
        return new

    def _has_key_columns(self) -> bool:
        return self.table_keys is not None and bool(self.table_keys.by)

    def _extract_bare_by_key(self) -> None:
        if self.extract_bare_button.isEnabled():
            self.extract(drop_keys=True)

    def extract(self, *, drop_keys: bool = False) -> list[str]:
        """One step (chain) per selected group; the current step stays selected.

        `drop_keys`: the new tables are without the key columns (a time column stays).
        """
        current = self.app.state.current
        if current is None or self.table_keys is None or not self.is_current():
            return []
        if drop_keys and not self._has_key_columns():
            return []
        chosen = self.selected()
        try:
            steps = groupsteps.extract(self.table_keys, chosen, drop_keys=drop_keys)
        except groupsteps.SelectionError as e:
            self.app.notify(str(e), "warning")
            return []
        if len(steps) > MANY_STEPS:
            question = _("Add {n} steps, one per group?")
            if not self.confirm(str(question).format(n=len(steps))):
                return []
        with self.app.commands.macro(_("Extract groups")):
            ends = [self._add(current, step) for step in steps]
        message = _("Added {n} steps, one per group.")
        self.app.notify(str(message).format(n=len(ends)))
        return ends

    def apply_recipe(self, recipe: Recipe) -> list[str] | None:
        """Extract each selected group, then apply `recipe` to every new step.

        Its code (approval) and required columns are checked first, against the current
        step's columns (a group has the same ones): nothing is added if they fail, and no
        extracted group is computed just for the check.
        """
        controller = getattr(self.main_window, "recipes", None)
        current = self.app.state.current
        if controller is None or current is None or not self.is_current():
            return None
        if not self.selected() or not controller.allow_code(recipe):
            return None
        columns = [name for name, _dtype in self._columns]
        try:
            recipes.check_target(recipe, columns, repr(node_label(self.app.session, current)))
        except recipes.RecipeError as e:
            self.app.notify(str(e), "error", current)
            return None
        ends = self.extract()
        if not ends:
            return None
        return controller.apply(recipe, ends, columns=columns)

    def _fill_recipe_menu(self) -> None:
        self.recipe_menu.clear()
        controller = getattr(self.main_window, "recipes", None)
        entries = controller.entries() if controller is not None else []
        usable = [e for e in entries if e.recipe is not None and not e.recipe.is_import]
        if not usable:
            act = self.recipe_menu.addAction(str(_("No recipes in the library")))
            act.setEnabled(False)
            return
        for entry in usable:
            act = self.recipe_menu.addAction(entry.name)
            recipe = entry.recipe
            act.triggered.connect(lambda _checked=False, r=recipe: self.apply_recipe(r))

    def _prefill(self) -> dict[str, Any]:
        keys = self.table_keys
        if keys is None:
            return {}
        return {"by": keys.by, "time_column": keys.time_column, "freq": keys.freq}

    def start_op(self, op_id: str) -> bool:
        """Open the Operations form of a group op with the keys (and column) filled in."""
        ops = getattr(self.main_window, "op_actions", None)
        if ops is None or self.table_keys is None:
            return False
        if not self.is_current():
            return False
        prefill = self._prefill()
        stats = self.stats_column()
        if stats is not None:
            if op_id == groups.GroupTransform.id:
                prefill["columns"] = [stats]
            else:
                prefill |= {"func": "mean", "column": stats}
        return ops.start(op_id, prefill=prefill)

    def filter_by_condition(self, text: str | None = None) -> bool:
        """Open the `filter_groups_expr` form with the keys and the condition filled in.

        The condition is checked first (safe expression, known names, existing columns);
        a problem is shown in the status line and nothing opens.
        """
        ops = getattr(self.main_window, "op_actions", None)
        if text is not None:
            self.condition_edit.setText(text)
        expr = self.condition_edit.text().strip()
        if ops is None or self.table_keys is None or not self.is_current() or not expr:
            return False
        op = groups.FilterGroupsByExpression
        try:
            params = op.Params(**self._prefill(), expr=expr)
        except pydantic.ValidationError as e:
            self._set_status(_error_text(e), error=True)
            return False
        columns = {name for name, _dtype in self._columns}
        unknown = [
            name
            for name, (column, _f) in op.aggregates(params).items()
            if column is not None and column not in columns
        ]
        if unknown:
            message = _("No such column for {names} (names are <column>_<aggregate>).")
            self._set_status(str(message).format(names=", ".join(unknown)), error=True)
            return False
        return ops.start(op.id, prefill=params.model_dump(mode="json"))

    def _on_double_clicked(self, index: QtCore.QModelIndex) -> None:
        """Preview the group as a new step (the normal Apply / Discard flow)."""
        ops = getattr(self.main_window, "op_actions", None)
        if ops is None or self.table_keys is None or not index.isValid():
            return
        row = self.model.source_row(index.row())
        if self.table is None or not self.is_current():
            return
        group = tuple(self.table.frame.iloc[row, : self.table.n_keys])
        try:
            step = groupsteps.keep(self.table_keys, [group])
        except groupsteps.SelectionError as e:
            self.app.notify(str(e), "warning")
            return
        ops.start(step.record.op_id, prefill=step.record.params.model_dump(mode="json"))

    def _confirm(self, text: str) -> bool:
        answer = QtWidgets.QMessageBox.question(self, str(_("Groups")), text)
        return answer == QtWidgets.QMessageBox.StandardButton.Yes

    # --- i18n ------------------------------------------------------------------------------
    def retranslate(self, _language: object = None) -> None:
        self.by_label.setText(str(_("Group by:")))
        self.time_label.setText(str(_("Time column:")))
        self.window_label.setText(str(_("Window:")))
        if (edit := self.window_combo.lineEdit()) is not None:
            edit.setPlaceholderText(str(_("none")))
        for position, (_freq, label) in enumerate(WINDOWS, start=1):
            self.window_combo.setItemText(position, translate(label))
        self.window_combo.setToolTip(
            str(
                _(
                    "Groups per time window of the time column: pick one or type a pandas "
                    "frequency, e.g. 15min, 2h, 1D, 1W-MON, 1ME."
                )
            )
        )
        self.time_combo.setToolTip(
            str(_("Start, end and duration of each group; with a window also a group key."))
        )
        self.stats_label.setText(str(_("Statistics of:")))
        self.corr_label.setText(str(_("Correlation with:")))
        self.corr_combo.setToolTip(
            str(
                _(
                    "Pearson correlation of the statistics column with this column in "
                    "each group (pairs with a missing value are skipped)."
                )
            )
        )
        self.keep_button.setText(str(_("Keep selected")))
        self.keep_button.setToolTip(str(_("A new step with only the rows of the selected groups.")))
        self.drop_button.setText(str(_("Drop selected")))
        self.drop_button.setToolTip(str(_("A new step without the rows of the selected groups.")))
        self.extract_button.setText(str(_("Extract each")))
        self.extract_button.setToolTip(str(_("One new step per selected group (separate tables).")))
        self.extract_bare_button.setText(str(_("Extract each without keys")))
        self.extract_bare_button.setToolTip(
            str(
                _(
                    "One new step per selected group, without the key columns (a time "
                    "column stays). Shift+E"
                )
            )
        )
        self.recipe_button.setText(str(_("Apply recipe per group")))
        self.recipe_button.setToolTip(
            str(_("Extract each selected group, then apply a recipe to every new step."))
        )
        self.filter_button.setText(str(_("Filter groups…")))
        self.filter_button.setToolTip(
            str(_("Keep whole groups by a condition (size, mean of a column, duration, …)."))
        )
        self.condition_label.setText(str(_("Keep groups where:")))
        self.condition_edit.setPlaceholderText(str(_("e.g. size > 10 and x_mean < 3")))
        self.condition_edit.setToolTip(
            str(
                _(
                    "A condition on each group's aggregates: size (rows) and "
                    "<column>_<aggregate> with count, nunique, sum, mean, median, min, max, "
                    "std, first, last or range. Enter opens it as a step (preview first)."
                )
            )
        )
        self.condition_button.setText(str(_("Filter…")))
        self.condition_button.setToolTip(
            str(_("Keep the groups that meet the condition (a new step, previewed first)."))
        )
        self.transform_button.setText(str(_("Calculate per group…")))
        self.transform_button.setToolTip(
            str(_("New columns with a value per group or within each group (mean, rank, …)."))
        )
        self._update_by_text()
        if self.table is not None:
            self.holder.set_df(self._display_frame(self.table))


def _error_text(error: pydantic.ValidationError) -> str:
    """The first error's message without pydantic's prefix."""
    message = str(error.errors()[0].get("msg", error))
    return message.removeprefix("Value error, ")


def create(app: AppController, window: MainWindow) -> QtWidgets.QWidget:
    return GroupsDock(app, window)


DOCKS = (DockSpec("groups", _("Groups"), "bottom", create, tabify_with="code"),)


def install(app: AppController, window: MainWindow) -> None:
    widget = window.widgets.get("groups")
    dock = window.docks.get("groups")
    if isinstance(widget, GroupsDock) and dock is not None:
        dock.visibilityChanged.connect(widget.set_shown)
        widget.set_shown(dock.isVisible())
