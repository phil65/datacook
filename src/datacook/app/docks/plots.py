"""Plot dock: one plot of the displayed frame, as a declarative record + generated code.

- Shows the frame of the *displayed* slot (`app.state.display`: current node or preview),
  like the Columns dock; a new frame re-prepares the plot (and fits the view). A preview
  is only the head of the result: the status line says so.
- The plot is a `PlotRecord` (engine `plots`): a kind from the registry (entry points
  `datacook.plots`) and its params, edited in a `ParamsForm` with the same column choosers
  as step params. "Follow selected column" puts `app.state.column` into the kind's
  primary field (histogram column, bar categories, line / scatter values).
- `PlotKind.prepare` runs on the view pool (`app.jobs.submit_view`, slot "plot"); a newer
  request replaces the old one, a result for an outdated frame / record / view is dropped.
  The renderer gets reduced data only (min / max per pixel, density, bins); zooming in a
  zoomable kind (line, scatter) re-prepares for the visible ranges.
- Saved plots: a plot can be saved with the current node (`Node.plots`, undoable through
  `app.commands.add_plot / edit_plot / remove_plot`); they go into the project file and the
  exported script. The "saved" combo lists the node's plots; selecting a node with saved
  plots shows its first one. While a saved plot is shown, form edits change it (consecutive
  edits are one undo step) and "follow selected column" is off; the "Unsaved plot" entry is
  the scratch plot that follows the column.
- "Copy code" puts a runnable script on the clipboard: the steps up to the node plus the
  plot's pandas / matplotlib code (`plots.plot_script`).
- Drawing needs a renderer (`widgets/plotbackends.py`): pyqtgraph (extra `plots`) or
  fastplotlib on the GPU (extra `gpuplots`), chosen in the "Renderer" combo and kept in
  `AppSettings.plot_backend`. fastplotlib is only offered once `probe_gpu` (view pool,
  at its first use) found an adapter; its name is the item's tooltip. The GPU renderer
  gets every row of a line / scatter up to `AppSettings.gpu_plot_points` points
  (`View.raw_points`), so its zoom needs no new prepare (`PlotData.exact`); its arrays
  (float32 positions, meshes, images: `widgets/gpuarrays.py`) are built in the prepare
  job too, so the GUI thread only creates the graphics and uploads them. Data it
  cannot draw, and any error of it, go to pyqtgraph with a note in the status line.
  Without any renderer the dock still edits the plot and copies its code, and says how
  to install the extra.
- Hidden (a tab behind Code): no work until shown. Qt keeps the widgets of a tab that is
  not current `isVisible()`, so `install()` follows the dock's `visibilityChanged`.
"""

import dataclasses
import functools
import logging
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook import i18n
from datacook.app.uimodules import DockSpec
from datacook.app.widgets import gpuarrays, plotbackends
from datacook.app.widgets.columnchooser import form_factories
from datacook.app.widgets.paramsform import ParamsForm
from datacook.engine.ops.base import column_refs
from datacook.engine.plots import (
    PlotRecord,
    PlotSource,
    View,
    default_plots,
    plot_code,
    plot_script,
)
from datacook.i18n import _


if TYPE_CHECKING:
    import concurrent.futures

    from prettyqt.dataframes.pandasmodels import DataFrameHolder

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.app.widgets.gpuarrays import GpuArrays
    from datacook.app.widgets.gpuplotview import GpuPlotView
    from datacook.app.widgets.plotbackends import Backend, GpuAdapter, PlotCanvas
    from datacook.engine.plots import PlotData, PlotKind, PlotParams
    from datacook.engine.registry import Registry


logger = logging.getLogger(__name__)

PLOT_SLOT = "plot"
"""`JobRunner` slot of the plot preparation job."""
PROBE_SLOT = "plot-gpu"
"""`JobRunner` slot of the GPU check (`plotbackends.probe_gpu`)."""


def plot_view_class(backend: Backend = plotbackends.FALLBACK) -> type[PlotCanvas] | None:
    """The renderer widget class of `backend`, None if its extra is not installed."""
    if not backend.installed():
        return None
    try:
        return backend.canvas_class()
    except ImportError as e:
        if e.name is None or e.name.split(".")[0] not in {backend.module, "pyqtgraph"}:
            raise
        return None


class PlotDock(QtWidgets.QWidget):
    """Plot kind + params form (left), plot (right), status line."""

    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.app = app
        self.registry = default_plots()
        self.kind: type[PlotKind] = self.registry["histogram"]
        self.form: ParamsForm | None = None
        self.record: PlotRecord | None = None
        self.saved_index: int | None = None
        """Index of the shown plot in the current node's `plots`; None: unsaved plot."""
        self._node: str | None = None
        """The node whose saved plots the combo lists (`app.state.current`)."""
        self.source: PlotSource | None = None
        """The displayed frame with its memoized plot columns (dropped on a frame change)."""
        self.last_code = ""
        self._column_editors: list[QtWidgets.QWidget] = []
        self._display = ""
        self._epoch = 0
        self._key: tuple[Any, ...] | None = None
        self._dirty = False
        self._shown = True
        """False while the dock is closed or a tab behind another dock (`set_shown`)."""
        self._alive = [True]

        self.saved_combo = QtWidgets.QComboBox()
        self.saved_combo.setObjectName("plot-saved")
        self.saved_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.saved_combo.setMinimumContentsLength(8)
        self.save_button = QtWidgets.QPushButton()
        self.save_button.setObjectName("plot-save")
        self.remove_button = QtWidgets.QPushButton()
        self.remove_button.setObjectName("plot-remove")
        self.kind_combo = QtWidgets.QComboBox()
        self.kind_combo.setObjectName("plot-kind")
        for kind in self.registry:
            self.kind_combo.addItem(str(kind.title), kind.id)
        self.kind_combo.setCurrentIndex(self.kind_combo.findData(self.kind.id))
        self.follow = QtWidgets.QCheckBox()
        self.follow.setObjectName("plot-follow")
        self.follow.setChecked(True)
        self.copy_button = QtWidgets.QPushButton()
        self.copy_button.setObjectName("plot-copy-code")
        self.fit_button = QtWidgets.QPushButton()
        self.fit_button.setObjectName("plot-fit")
        self.backend_label = QtWidgets.QLabel()
        self.backend_combo = QtWidgets.QComboBox()
        self.backend_combo.setObjectName("plot-backend")
        for backend in plotbackends.BACKENDS.values():
            self.backend_combo.addItem(str(backend.title), backend.id)
        self.backend_label.setBuddy(self.backend_combo)
        wanted = app.state.settings.plot_backend
        self.backend_id = wanted if wanted in plotbackends.BACKENDS else plotbackends.FALLBACK.id
        """The chosen renderer (`plotbackends.BACKENDS` key)."""
        self.gpu: GpuAdapter | None = None
        """The adapter, once `probe_gpu` succeeded."""
        self.gpu_error: str | None = None
        """Why GPU plots are not available (no adapter, the stack failed); None: unknown / ok."""
        self._probing = False
        self._fallback_note = ""
        self._failed_record: PlotRecord | None = None
        """The plot the GPU renderer failed to draw: pyqtgraph draws it (others: the GPU)."""
        self.status = QtWidgets.QLabel()
        self.status.setObjectName("plot-status")
        self.status.setWordWrap(True)
        self.form_area = QtWidgets.QScrollArea()
        self.form_area.setWidgetResizable(True)
        self.form_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.form_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view: PlotCanvas | None = None
        """The shown renderer, created when the first plot is drawn (importing pyqtgraph
        costs ~0.15 s, fastplotlib ~2 s: not worth paying at start-up while the dock is a
        hidden tab)."""
        self.views: dict[str, PlotCanvas] = {}
        """Renderers created so far, by backend id (a switch back reuses them)."""
        self.can_draw = any(b.installed() for b in plotbackends.BACKENDS.values())
        self.placeholder = QtWidgets.QLabel()
        self.placeholder.setObjectName("plot-placeholder")
        self.placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.placeholder.setEnabled(False)

        left = QtWidgets.QWidget()
        left_box = QtWidgets.QVBoxLayout(left)
        left_box.setContentsMargins(8, 6, 4, 6)
        left_box.setSpacing(6)
        saved_row = QtWidgets.QHBoxLayout()
        saved_row.setSpacing(4)
        saved_row.addWidget(self.saved_combo, 1)
        saved_row.addWidget(self.save_button)
        saved_row.addWidget(self.remove_button)
        left_box.addLayout(saved_row)
        left_box.addWidget(self.kind_combo)
        left_box.addWidget(self.form_area, 1)
        left_box.addWidget(self.follow)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.fit_button)
        buttons.addWidget(self.copy_button)
        left_box.addLayout(buttons)
        backend_row = QtWidgets.QHBoxLayout()
        backend_row.addWidget(self.backend_label)
        backend_row.addWidget(self.backend_combo, 1)
        left_box.addLayout(backend_row)
        right = QtWidgets.QWidget()
        self._right_box = QtWidgets.QVBoxLayout(right)
        self._right_box.setContentsMargins(0, 0, 0, 2)
        self._right_box.setSpacing(2)
        self._right_box.addWidget(self.placeholder, 1)
        self._right_box.addWidget(self.status)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 740])
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

        alive, jobs = self._alive, app.jobs

        def _on_destroyed(_obj: object = None) -> None:
            alive[0] = False
            jobs.cancel(PLOT_SLOT)
            jobs.cancel(PROBE_SLOT)

        self.destroyed.connect(_on_destroyed)
        self.kind_combo.currentIndexChanged.connect(self._on_kind_chosen)
        self.saved_combo.currentIndexChanged.connect(self._on_saved_chosen)
        self.saved_combo.activated.connect(self._on_saved_activated)
        self.save_button.clicked.connect(self.save)
        self.remove_button.clicked.connect(self.remove_saved)
        app.state.current_changed.connect(self._on_current_changed)
        app.bridge.nodes_changed.connect(self._on_nodes_changed)
        app.bridge.nodes_removed.connect(self._on_nodes_changed)
        app.bridge.nodes_added.connect(self._on_nodes_changed)
        app.bridge.structure_reset.connect(self._on_structure_reset)
        self.copy_button.clicked.connect(self.copy_code)
        self.fit_button.clicked.connect(self.fit)
        self.backend_combo.currentIndexChanged.connect(self._on_backend_chosen)
        app.nodes.slot.holder.changed.connect(self._on_node_holder_changed)
        app.preview.slot.holder.changed.connect(self._on_preview_holder_changed)
        app.state.display_changed.connect(self._on_display_changed)
        app.state.column_changed.connect(self._on_column_changed)
        app.state.language_changed.connect(self.retranslate)
        self._fill_backends()
        self._build_form()
        self._on_display_changed(app.state.display)
        self._on_current_changed(None, app.state.current)
        self.retranslate()

    # --- what is shown -----------------------------------------------------------------
    @property
    def holder(self) -> DataFrameHolder:
        slot = self.app.preview.slot if self._display == "preview" else self.app.nodes.slot
        return slot.holder

    def columns(self, _index: int = 0) -> list[str]:
        return self.source.column_names() if self.source is not None else []

    def column_dtypes(self) -> list[tuple[str, str]]:
        if self.source is None:
            return []
        return [(str(n), str(t)) for n, t in self.source.frame.dtypes.items()]

    def _on_display_changed(self, display: str) -> None:
        if display != self._display:
            self._display = display
            self._on_frame_changed()
            self._sync_saved()

    def _on_node_holder_changed(self, _origin: object = None) -> None:
        if self._display == "node":
            self._on_frame_changed()

    def _on_preview_holder_changed(self, _origin: object = None) -> None:
        if self._display == "preview":
            self._on_frame_changed()

    def _on_frame_changed(self) -> None:
        self._epoch += 1
        frame = self.holder.df
        self.source = PlotSource(frame) if frame is not None else None
        for editor in self._column_editors:
            editor.set_columns(self.columns())  # ty: ignore[missing-attribute]
        if (
            self.source is not None
            and (self.saved_index is None or self._display != "node")
            and not self._record_fits_frame()
        ):
            self._load_defaults()  # a saved plot is kept: a missing column is an error
        self.refresh(fit=True)

    def _record_fits_frame(self) -> bool:
        """The form is valid and every column the plot uses is in the shown frame."""
        if self.form is None or not self.form.is_valid() or self.record is None:
            return False
        names = set(self.columns())
        return all(c in names for c in column_refs(self.record.params).get(0, []))

    # --- plot record -------------------------------------------------------------------
    def set_kind(self, kind_id: str) -> None:
        self.kind_combo.setCurrentIndex(self.kind_combo.findData(kind_id))

    def _on_kind_chosen(self, index: int) -> None:
        kind_id = self.kind_combo.itemData(index)
        if kind_id and kind_id != self.kind.id:
            self._flush_saved_edit()
            self.kind = self.registry[kind_id]
            self._build_form()
            self._commit()
            self.refresh(fit=True)

    def _build_form(self, *, defaults: bool = True) -> None:
        self.record = None
        self._column_editors = []
        if self.form is not None:  # its debounce may still fire before deleteLater
            self.form.value_changed.disconnect(self._on_params)
            self.form.errors_changed.disconnect(self._on_form_errors)
        if (old := self.form_area.takeWidget()) is not None:
            old.deleteLater()
        factories = form_factories(self.columns, (), self._column_editors)
        form = ParamsForm(
            self.kind.Params,
            debounce_ms=self.app.state.settings.preview_debounce_ms,
            widget_factories=factories,
            translate=i18n.translate,
        )
        form.setObjectName("plot-form")
        form.configure_layout(margins=(0, 2, 2, 2), vertical_spacing=6, horizontal_spacing=8)
        self.form = form
        container = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(form)
        box.addStretch(1)
        self.form_area.setWidget(container)
        if defaults:
            self._load_defaults()
        form.value_changed.connect(self._on_params)
        form.errors_changed.connect(self._on_form_errors)

    def _load_defaults(self) -> None:
        if self.form is None:
            return
        defaults = self.kind.defaults(self.column_dtypes(), self.app.state.column)
        if defaults:
            self.form.set_raw_value(defaults)
        self._take_form_value()

    def _take_form_value(self) -> None:
        if self.form is not None:
            params = self.form.get_value()
            self.record = self.kind.record(params) if params is not None else None

    def set_params(self, **values: Any) -> None:
        """Change fields of the plot (tests, other docks); validated, then redrawn."""
        if self.form is not None:
            self.form.set_raw_value(values)
            self._take_form_value()
            self._commit()
            self.refresh(fit=True)

    def _on_params(self, params: PlotParams) -> None:
        record = self.kind.record(params)
        if record != self.record:
            self.record = record
            self._commit()
            self.refresh(fit=True)

    def _on_form_errors(self, errors: dict[str, str]) -> None:
        if errors:
            self.record = None
            self.refresh(fit=True)

    def _on_column_changed(self, column: object) -> None:
        if not self.follow.isChecked() or self.form is None or column is None:
            return
        if self.saved_index is not None and self._display == "node":
            return  # clicking through columns must not edit a saved plot
        field = self.kind.primary
        kinds = dict(self.column_dtypes())
        if not field or column not in kinds:
            return
        if not self.kind.accepts(kinds[str(column)]):
            return  # e.g. text for a histogram: keep the plot
        annotation = self.kind.Params.model_fields[field].annotation
        value: Any = [column] if getattr(annotation, "__origin__", None) is list else column
        self.set_params(**{field: value})

    # --- saved plots (`Node.plots`) ------------------------------------------------------
    def node_plots(self) -> tuple[PlotRecord, ...]:
        """The saved plots of the current node."""
        node = self.app.session.get(self._node) if self._node is not None else None
        return node.plots if node is not None else ()

    def _flush_saved_edit(self) -> None:
        """Commit a pending debounced edit to the shown saved plot before switching away."""
        if self._display != "node" or self.saved_index is None or self.form is None:
            return
        if (params := self.form.get_value()) is not None:
            record = self.kind.record(params)
            if record != self.record:
                self.record = record
                self._commit()

    def _on_current_changed(self, _old: object, new: object) -> None:
        self._flush_saved_edit()
        self.saved_index = None
        self._node = new if isinstance(new, str) else None
        plots = self.node_plots()
        self.select_saved(0 if plots else None)

    def _on_nodes_changed(self, ids: tuple[str, ...]) -> None:
        if self._node in ids:
            self._sync_saved()

    def _on_structure_reset(self) -> None:
        self._sync_saved()

    def _sync_saved(self) -> None:
        """The node's plots changed (undo / redo, removed node): follow them."""
        plots = self.node_plots()
        index = self.saved_index
        if index is not None and index >= len(plots):
            self.saved_index = None  # deleted (undo of a save): the plot stays as unsaved
        elif self._display == "node" and index is not None and plots[index] != self.record:
            self._load_record(plots[index])
        self._fill_saved()

    def select_saved(self, index: int | None) -> None:
        """Show saved plot `index` of the current node (None: the unsaved plot)."""
        if index != self.saved_index:
            self._flush_saved_edit()
        plots = self.node_plots()
        self.saved_index = index if index is not None and 0 <= index < len(plots) else None
        if self.saved_index is not None:
            self._load_record(plots[self.saved_index])
        elif self.source is not None and not self._record_fits_frame():
            # e.g. the previous node's saved plot, when this node's frame was cached and
            # arrived (`_on_frame_changed`) while that plot was still the shown one
            self._load_defaults()
            self.refresh(fit=True)
        self._fill_saved()

    def _load_record(self, record: PlotRecord) -> None:
        kind = self.registry[record.plot_id]
        if kind.id != self.kind.id:
            self.kind = kind
            self.kind_combo.blockSignals(True)
            self.kind_combo.setCurrentIndex(self.kind_combo.findData(kind.id))
            self.kind_combo.blockSignals(False)
            self._build_form(defaults=False)
        if self.form is not None:
            self.form.set_raw_value(record.params.model_dump())
        self.record = record
        self.refresh(fit=True)

    def _fill_saved(self) -> None:
        combo = self.saved_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem(str(_("Unsaved plot")), -1)
            for i, record in enumerate(self.node_plots()):
                label = _saved_label(i, record, self.registry)
                combo.addItem(label, i)
                combo.setItemData(combo.count() - 1, label, QtCore.Qt.ItemDataRole.ToolTipRole)
            index = -1 if self.saved_index is None else self.saved_index
            combo.setCurrentIndex(combo.findData(index))
        finally:
            combo.blockSignals(False)
        on_node = self._node is not None and self._display == "node"
        combo.setEnabled(on_node)
        self.save_button.setEnabled(
            on_node and self.saved_index is None and self.record is not None
        )
        self.remove_button.setEnabled(on_node and self.saved_index is not None)

    def _on_saved_chosen(self, index: int) -> None:
        data = self.saved_combo.itemData(index)
        if data is not None:
            self.select_saved(None if data < 0 else int(data))

    def _on_saved_activated(self, index: int) -> None:
        """The shown saved plot chosen again: back to it, dropping an unfinished edit.

        (An edit that is not a valid plot yet, e.g. another kind without defaults for
        this frame, is not saved; `currentIndexChanged` does not fire for the same item.)
        """
        data = self.saved_combo.itemData(index)
        plots = self.node_plots()
        if data is None or data != self.saved_index or not 0 <= data < len(plots):
            return
        if plots[data] != self.record:
            self._load_record(plots[data])
            self._fill_saved()

    def _commit(self) -> None:
        """A shown saved plot follows the form (one undo step per run of edits)."""
        if (
            self._display != "node"
            or self.saved_index is None
            or self._node is None
            or self.record is None
        ):
            self._fill_saved()
            return
        plots = self.node_plots()
        if self.saved_index < len(plots) and plots[self.saved_index] != self.record:
            self.app.commands.edit_plot(self._node, self.saved_index, self.record)
            self._fill_saved()

    def save(self) -> None:
        """Save the shown (unsaved) plot with the current node."""
        if (
            self._display != "node"
            or self._node is None
            or self.record is None
            or self.saved_index is not None
        ):
            return
        self.saved_index = self.app.commands.add_plot(self._node, self.record)
        self._fill_saved()

    def remove_saved(self) -> None:
        """Delete the shown saved plot; it stays in the dock as the unsaved plot."""
        if self._display != "node" or self._node is None or self.saved_index is None:
            return
        index, self.saved_index = self.saved_index, None
        self.app.commands.remove_plot(self._node, index)
        self._fill_saved()

    # --- preparing and drawing ---------------------------------------------------------
    def set_shown(self, shown: bool) -> None:
        """The dock became visible / hidden (`QDockWidget.visibilityChanged`)."""
        self._shown = shown
        if shown and self._dirty:
            self.refresh(fit=True)

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        if self._dirty:
            self.refresh(fit=True)

    def refresh(self, *, fit: bool = False, view: View | None = None) -> None:
        """(Re)prepare the plot; `fit`: whole data range, else the given / current view."""
        if not self._shown or (self.window().isVisible() and not self.isVisible()):
            self._dirty = True
            self._cancel()  # a running job is for what was shown before
            return
        self._dirty = False
        if self.record is not None and self.source is not None:
            if self._waiting_for_gpu():
                self._cancel()
                if self.view is not None:
                    self.view.setVisible(False)
                self.placeholder.setVisible(True)
                self._set_status(str(_("Loading GPU plots…")))
                return
            shown = self.view
            self._ensure_view()
            if self.view is not shown:  # another renderer: its ranges are not the plot's yet
                fit, view = True, None
        self.placeholder.setVisible(self.view is None or self.record is None)
        if self.view is not None:
            self.view.setVisible(self.record is not None)
        if self.source is None or self.record is None:
            self._cancel()
            if self.view is not None:
                self.view.clear()
            self._set_status()
            return
        if view is None:
            view = self.view.view(ranges=not fit) if self.view is not None else View()
        backend = self.active_backend()
        view = dataclasses.replace(view, raw_points=self._raw_points(backend))
        key = (self._epoch, self.record, view, backend.id)
        if key == self._key:
            return
        self._key = key
        self.app.jobs.submit_view(
            PLOT_SLOT,
            _prepare,
            self.kind,
            self.record.params,
            self.source,
            view,
            backend.gpu,
            on_done=functools.partial(self._on_prepared, key, fit),
        )
        self._set_status(str(_("Preparing plot…")))

    def fit(self) -> None:
        """Back to the whole data range (the Fit button), also for kinds without zoom."""
        if self.view is not None:
            self.view.fit()
        self.refresh(fit=True)

    # --- renderers ---------------------------------------------------------------------
    def active_backend(self) -> Backend:
        """The renderer that draws now: the chosen one if it can, else pyqtgraph."""
        backend = plotbackends.BACKENDS[self.backend_id]
        if not backend.installed() or (backend.gpu and self.gpu is None):
            return plotbackends.FALLBACK
        if backend.gpu and self.record is not None and self.record == self._failed_record:
            return plotbackends.FALLBACK
        return backend

    def _raw_points(self, backend: Backend) -> int:
        """Points the renderer takes unreduced (`View.raw_points`): 0 for the CPU."""
        if not backend.gpu:
            return 0
        limit = self.app.state.settings.gpu_plot_points
        if self.gpu is not None and self.gpu.software:
            limit = min(limit, plotbackends.SOFTWARE_RAW_POINTS)
        return limit

    def set_backend(self, backend_id: str) -> None:
        """Choose the renderer (the combo; tests); kept in the settings."""
        self.backend_combo.setCurrentIndex(self.backend_combo.findData(backend_id))

    def _on_backend_chosen(self, index: int) -> None:
        backend_id = self.backend_combo.itemData(index)
        if backend_id is None or backend_id == self.backend_id:
            return
        self.backend_id = backend_id
        self._fallback_note = ""
        self.app.state.update_settings(plot_backend=backend_id)
        self.refresh(fit=True)

    def _waiting_for_gpu(self) -> bool:
        """The GPU renderer is chosen but not checked yet: start / wait for the check."""
        backend = plotbackends.BACKENDS[self.backend_id]
        if not backend.gpu or not backend.installed() or self.gpu is not None:
            return False
        if self.gpu_error is not None:
            return False
        if not self._probing:
            self._probing = True
            self.app.jobs.submit_view(PROBE_SLOT, plotbackends.probe_gpu, on_done=self._on_probed)
        return True

    def _on_probed(self, future: concurrent.futures.Future[GpuAdapter]) -> None:
        """GUI thread: the GPU check is done (adapter found, or why not)."""
        if not self._alive[0]:
            return
        self._probing = False
        try:
            self.gpu = future.result()
        except Exception as e:  # noqa: BLE001
            self._gpu_failed(str(e), refresh=self._gpu_chosen())
            return
        self._fill_backends()
        if self._gpu_chosen():  # else pyqtgraph draws already: keep its zoom
            self.refresh(fit=True)

    def _gpu_chosen(self) -> bool:
        return plotbackends.BACKENDS[self.backend_id].gpu

    def _gpu_failed(self, error: str, *, refresh: bool = True) -> None:
        """No GPU plots this session: pyqtgraph draws, the status line says why."""
        logger.warning("GPU plots unavailable: %s", error)
        self.gpu_error = error
        self.gpu = None
        if (canvas := self.views.pop(plotbackends.FASTPLOTLIB.id, None)) is not None:
            if self.view is canvas:
                self.view = None
            self._drop_canvas(canvas)
        self._fill_backends()
        self._key = None
        if refresh:
            self.refresh(fit=True)

    def _fill_backends(self) -> None:
        """Combo items: enabled if usable; tooltip: the adapter, or how to get it."""
        combo = self.backend_combo
        model = combo.model()
        for i in range(combo.count()):
            backend = plotbackends.BACKENDS[combo.itemData(i)]
            combo.setItemText(i, str(backend.title))
            enabled = backend.installed()
            if not enabled:
                tip = str(_('Install the "{extra}" extra (pip install "datacook-app[{extra}]").'))
                tip = tip.format(extra=backend.extra)
            elif backend.gpu and self.gpu_error is not None:
                enabled = False
                tip = str(_("No GPU plots: {error}")).format(error=self.gpu_error)
            elif backend.gpu and self.gpu is not None:
                tip = str(_("GPU: {adapter}")).format(adapter=self.gpu.label())
            elif backend.gpu:
                tip = str(_("Draws on the GPU (the adapter is checked when chosen)."))
            else:
                tip = str(_("Draws on the CPU; large data is reduced to the pixels."))
            item = model.item(i)  # ty: ignore[missing-attribute]
            item.setEnabled(enabled)
            combo.setItemData(i, tip, QtCore.Qt.ItemDataRole.ToolTipRole)
        chosen = plotbackends.BACKENDS[self.backend_id]
        if not chosen.installed() or (chosen.gpu and self.gpu_error is not None):
            chosen = plotbackends.FALLBACK  # the setting stays: the next start tries again
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(combo.findData(chosen.id))
        finally:
            combo.blockSignals(False)
        combo.setToolTip(combo.itemData(combo.currentIndex(), QtCore.Qt.ItemDataRole.ToolTipRole))

    def _canvas(self, backend: Backend) -> PlotCanvas | None:
        """The renderer of `backend` (created on first use); None if it cannot be made."""
        if (canvas := self.views.get(backend.id)) is not None:
            return canvas
        view_class = plot_view_class(backend)
        if view_class is None:
            return None
        canvas = view_class()
        canvas.view_changed.connect(functools.partial(self._on_view_changed, canvas))
        canvas.setVisible(False)
        self._right_box.insertWidget(0, cast("QtWidgets.QWidget", canvas), 1)
        self.views[backend.id] = canvas
        return canvas

    def _drop_canvas(self, canvas: PlotCanvas) -> None:
        widget = cast("QtWidgets.QWidget", canvas)
        self._right_box.removeWidget(widget)
        widget.close()  # GpuPlotView: frees its buffers, closes the rendercanvas canvas
        widget.deleteLater()

    def _show_canvas(self, canvas: PlotCanvas) -> None:
        """Make `canvas` the shown renderer; the others are cleared (GPU memory) and hidden."""
        if canvas is self.view:
            return
        for other in self.views.values():
            if other is not canvas:
                other.clear()
                other.setVisible(False)
        self.view = canvas

    def _ensure_view(self) -> None:
        """Show the active backend's renderer; a GPU one that cannot be made: pyqtgraph."""
        backend = self.active_backend()
        if backend.gpu:
            try:
                canvas = self._canvas(backend)
                if canvas is None:  # an ImportError inside fastplotlib
                    msg = str(_("fastplotlib cannot be imported"))
                    raise RuntimeError(msg)  # noqa: TRY301
            except Exception as e:
                logger.exception("cannot create the GPU plot view")
                self._gpu_failed(str(e) or type(e).__name__, refresh=False)
                backend = self.active_backend()  # pyqtgraph now
            else:
                self._show_canvas(canvas)
                return
        canvas = self._canvas(backend)
        if canvas is None:
            self.can_draw = False
            return
        self._show_canvas(canvas)

    def _on_view_changed(self, canvas: PlotCanvas, view: View) -> None:
        if canvas is not self.view or self.record is None or not self.kind.zoomable:
            return
        if canvas.data is not None and canvas.data.exact:
            return  # every row is drawn: the renderer zooms by itself
        self.refresh(view=view)

    def _cancel(self) -> None:
        if self._key is not None:
            self.app.jobs.cancel(PLOT_SLOT)
        self._key = None

    def _on_prepared(
        self, key: tuple[Any, ...], fit: bool, future: concurrent.futures.Future[Prepared]
    ) -> None:
        """GUI thread: draw the result if it still belongs to what is shown."""
        if not self._alive[0] or key != self._key:
            return
        try:
            data, arrays = future.result()
        except Exception as e:  # noqa: BLE001
            self._key = None
            if self.view is not None:
                self.view.clear()
            self._set_status(str(_("Cannot plot: {error}")).format(error=e), error=True)
            return
        note = self._fallback_note
        self._fallback_note = ""
        on_gpu = self.view is not None and self.views.get(plotbackends.FASTPLOTLIB.id) is self.view
        if on_gpu and not plotbackends.can_draw(self.view, data):
            # a layer type the GPU renderer does not know (another kind's plugin)
            note = str(_("drawn with pyqtgraph (the GPU renderer cannot draw this plot)"))
            self._draw_with_fallback(note)
            return
        if self.view is not None:
            self.view.setVisible(True)
            try:
                if on_gpu and arrays is not None:
                    cast("GpuPlotView", self.view).show_data(data, fit=fit, arrays=arrays)
                else:
                    self.view.show_data(data, fit=fit)
            except Exception as e:
                if not on_gpu:
                    raise
                logger.exception("the GPU renderer failed")
                self.view.clear()
                text = _("the GPU renderer failed ({error}): drawn with pyqtgraph")
                self._draw_with_fallback(str(text).format(error=str(e) or type(e).__name__))
                return
        rows = (
            _("preview: first {rows:,} rows") if self._display == "preview" else _("{rows:,} rows")
        )
        parts = [
            str(rows).format(rows=data.rows),
            str(_("{points:,} drawn")).format(points=data.points),
        ]
        if data.note:
            parts.append(data.note)
        if note:
            parts.append(note)
        if plotbackends.BACKENDS[self.backend_id].gpu and self.gpu_error is not None:
            text = _("GPU plots unavailable ({error}): drawn with pyqtgraph.")
            parts.append(str(text).format(error=self.gpu_error))
        self._set_status(" · ".join(parts))

    def _draw_with_fallback(self, note: str) -> None:
        """This plot goes to pyqtgraph, re-prepared (never every row for the CPU).

        The next plot tries the GPU again.
        """
        self._failed_record = self.record
        self._fallback_note = note
        self._key = None
        self.refresh(fit=True)

    def _set_status(self, text: str = "", *, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setProperty("error", error)
        if not self.can_draw:
            text = str(
                _('Install the "plots" extra (pip install "datacook-app[plots]") to draw plots.')
            )
        elif self._probing and self._gpu_chosen():
            text = str(_("Loading GPU plots…"))
        elif self.source is None:
            text = str(_("Select a step to plot its data."))
        else:
            text = str(_("Choose the columns to plot."))
        self.placeholder.setText(text)

    # --- code ----------------------------------------------------------------------------
    def code(self) -> str:
        """Script drawing the plot: the steps up to the shown node, then the plot code."""
        if self.record is None:
            return ""
        node_id = self.app.state.current
        if self._display == "node" and node_id is not None:
            script = self.app.session.render_code([node_id])
            if node_id in script.variables:
                return plot_script(script, node_id, self.record, self.registry)
        return plot_code(self.record, "df", self.registry) + "\n"

    def copy_code(self) -> None:
        self.last_code = self.code()
        if self.last_code:
            QtWidgets.QApplication.clipboard().setText(self.last_code)
            self._set_status(str(_("Plot code copied to the clipboard.")))

    # --- i18n --------------------------------------------------------------------------
    def retranslate(self, _language: object = None) -> None:
        for i in range(self.kind_combo.count()):
            self.kind_combo.setItemText(i, str(self.registry[self.kind_combo.itemData(i)].title))
        self.follow.setText(str(_("Follow selected column")))
        self.copy_button.setText(str(_("Copy code")))
        self.save_button.setText(str(_("Save")))
        self.save_button.setToolTip(
            str(_("Save the plot with the step (project file and exported script)."))
        )
        self.remove_button.setText(str(_("Delete")))
        self.remove_button.setToolTip(str(_("Delete this saved plot.")))
        self._fill_saved()
        self.fit_button.setText(str(_("Fit")))
        self.backend_label.setText(str(_("Renderer:")))
        self._fill_backends()
        if self.form is not None:
            self.form.retranslate()
        self._set_status(self.status.text())


def _saved_label(index: int, record: PlotRecord, registry: Registry[type[PlotKind]]) -> str:
    """`2. Histogram: price` (kind and the columns it uses)."""
    columns = ", ".join(column_refs(record.params).get(0, []))
    title = str(registry[record.plot_id].title)
    return f"{index + 1}. {title}: {columns}" if columns else f"{index + 1}. {title}"


class Prepared(NamedTuple):
    """Result of the prepare job."""

    data: PlotData
    arrays: GpuArrays | None
    """The GPU renderer's arrays of `data` (None: for pyqtgraph, or building them failed)."""


def _prepare(
    kind: type[PlotKind], params: PlotParams, source: PlotSource, view: View, gpu: bool = False
) -> Prepared:
    """View pool: reduce the frame to what the view shows; `gpu`: also the GPU arrays."""
    source.sweep()  # columns the previous plot did not use (follow column: no pile-up)
    data = kind.prepare(params, source, view)
    arrays = None
    if gpu:
        try:
            arrays = gpuarrays.build(data)
        except Exception:
            # the view builds them again and fails there: its fallback to pyqtgraph
            logger.exception("cannot build the GPU arrays")
    return Prepared(data, arrays)


def create(app: AppController, window: MainWindow) -> QtWidgets.QWidget:
    return PlotDock(app)


DOCKS = (DockSpec("plots", _("Plot"), "bottom", create, tabify_with="code"),)


def install(app: AppController, window: MainWindow) -> None:
    widget = window.widgets["plots"]
    dock = window.docks["plots"]
    if isinstance(widget, PlotDock):
        dock.visibilityChanged.connect(widget.set_shown)
