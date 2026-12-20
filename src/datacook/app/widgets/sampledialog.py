"""Sample dataset picker dialog (`vega_datasets`) with search, offline filter, and live preview."""

from typing import TYPE_CHECKING

from prettyqt.dataframes.pandaswidgets import DataFrameViewer
from prettyqt.qt import QtCore, QtWidgets

from datacook.app import style
from datacook.engine import Cancelled, OpRecord
from datacook.engine.ops.sources import ReadVegaDataset, VegaDatasetInfo, vega_catalog
from datacook.i18n import _


if TYPE_CHECKING:
    from datacook.app.controllers import AppController
    from datacook.app.protocols import RequestLike


SLOT = "reader-preview"


class SampleDatasetDialog(QtWidgets.QDialog):
    """Searchable browser for Vega sample datasets with asynchronous table preview."""

    def __init__(
        self,
        app: AppController,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.app = app
        self._catalog: tuple[VegaDatasetInfo, ...] = vega_catalog()
        self._visible: list[VegaDatasetInfo] = []
        self._previewed: tuple[str, str] | None = None
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._trigger_preview)
        self.setObjectName("sample-dataset-dialog")
        self.setWindowTitle(str(_("Open sample dataset")))
        self.resize(980, 620)

        # --- left pane: search, filter, dataset table, description, backend ------------
        left_panel = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)

        filter_row = QtWidgets.QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(8)
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setObjectName("sample-search-edit")
        self.search_edit.setPlaceholderText(str(_("Filter datasets…")))
        self.search_edit.setClearButtonEnabled(True)
        self.offline_only = QtWidgets.QCheckBox(str(_("Offline only")))
        self.offline_only.setObjectName("sample-offline-only")
        self.offline_only.setToolTip(
            str(_("Show only datasets bundled locally (no internet required)"))
        )
        filter_row.addWidget(self.search_edit, 1)
        filter_row.addWidget(self.offline_only)
        left_layout.addLayout(filter_row)

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setObjectName("sample-dataset-table")
        self.table.setHorizontalHeaderLabels([
            str(_("Dataset")),
            str(_("Source")),
            str(_("Format")),
        ])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        left_layout.addWidget(self.table, 1)

        self.description_label = QtWidgets.QLabel()
        self.description_label.setObjectName("sample-description")
        self.description_label.setWordWrap(True)
        self.description_label.setMinimumHeight(36)
        left_layout.addWidget(self.description_label)

        backend_row = QtWidgets.QHBoxLayout()
        backend_row.setContentsMargins(0, 2, 0, 0)
        backend_row.setSpacing(8)
        backend_row.addWidget(QtWidgets.QLabel(str(_("Data types"))))
        self.backend_combo = QtWidgets.QComboBox()
        self.backend_combo.setObjectName("sample-backend-combo")
        self.backend_combo.addItem(str(_("PyArrow (recommended)")), "pyarrow")
        self.backend_combo.addItem(str(_("NumPy (nullable)")), "numpy_nullable")
        backend_row.addWidget(self.backend_combo, 1)
        left_layout.addLayout(backend_row)

        # --- right pane: live table preview --------------------------------------------
        self.viewer = DataFrameViewer(sortable=False)

        # --- footer: status + buttons --------------------------------------------------
        self.status = QtWidgets.QLabel()
        self.status.setObjectName("sample-status")
        self.status.setWordWrap(True)
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        ok_button = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setText(str(_("Import")))
            ok_button.setProperty("primary", True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left_panel)
        splitter.addWidget(self.viewer)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([380, 580])

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.buttons)

        # --- wiring --------------------------------------------------------------------
        self.search_edit.textChanged.connect(self._populate)
        self.offline_only.toggled.connect(self._populate)
        self.table.currentCellChanged.connect(self._on_selection_changed)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self.accept())
        self.backend_combo.currentIndexChanged.connect(self._schedule_preview)
        self.finished.connect(self.stop)

        self._populate()

    def _populate(self) -> None:
        query = self.search_edit.text().strip().lower()
        offline = self.offline_only.isChecked()
        prev = self.selected_dataset()

        self._visible = [
            item
            for item in self._catalog
            if (not offline or item.is_local)
            and (not query or query in item.name.lower() or query in item.description.lower())
        ]
        local_text = str(_("Local"))
        online_text = str(_("Online"))

        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(self._visible))
            select_row = 0 if self._visible else -1
            for row, item in enumerate(self._visible):
                name_cell = QtWidgets.QTableWidgetItem(item.name)
                source_cell = QtWidgets.QTableWidgetItem(
                    local_text if item.is_local else online_text
                )
                fmt_cell = QtWidgets.QTableWidgetItem(item.file_format.upper())
                if item.description:
                    name_cell.setToolTip(item.description)
                self.table.setItem(row, 0, name_cell)
                self.table.setItem(row, 1, source_cell)
                self.table.setItem(row, 2, fmt_cell)
                if item.name == prev:
                    select_row = row
            if select_row >= 0:
                self.table.selectRow(select_row)
            else:
                self.table.clearSelection()
        finally:
            self.table.blockSignals(False)
        self._on_selection_changed()

    def selected_info(self) -> VegaDatasetInfo | None:
        row = self.table.currentRow()
        if 0 <= row < len(self._visible):
            return self._visible[row]
        return None

    def selected_dataset(self) -> str | None:
        info = self.selected_info()
        return info.name if info is not None else None

    def record(self) -> OpRecord | None:
        name = self.selected_dataset()
        if name is None:
            return None
        backend = self.backend_combo.currentData() or "pyarrow"
        return ReadVegaDataset.record(dataset=name, dtype_backend=backend)

    def _on_selection_changed(self, *_args: object) -> None:
        info = self.selected_info()
        ok_button = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setEnabled(info is not None)
        if info is None:
            self._preview_timer.stop()
            self.description_label.clear()
            self.viewer.holder.set_df(None)
            self.status.clear()
            self._previewed = None
            self.app.jobs.cancel(SLOT)
            return
        if info.description:
            self.description_label.setText(info.description)
        elif info.is_local:
            self.description_label.setText(str(_("Bundled local sample dataset.")))
        else:
            self.description_label.setText(str(_("Online sample dataset (fetched on demand).")))
        self._schedule_preview()

    def _schedule_preview(self) -> None:
        info = self.selected_info()
        if info is None:
            return
        delay = self.app.state.settings.preview_debounce_ms
        if not info.is_local:
            delay = max(delay, 250)
        if delay <= 0:
            self._preview_timer.stop()
            self._trigger_preview()
        else:
            self._preview_timer.start(delay)

    def _trigger_preview(self) -> None:
        rec = self.record()
        if rec is None:
            return
        params = rec.params
        assert isinstance(params, ReadVegaDataset.Params)
        key = (params.dataset, params.dtype_backend)
        if key == self._previewed:
            return
        self._previewed = key
        self.status.setProperty("error", False)
        style.repolish(self.status)
        self.status.setText(str(_("Reading preview…")))
        rows = self.app.state.settings.preview_rows
        self.app.jobs.request_evaluate(SLOT, rec, (), self._on_done, head=rows)

    def _on_done(self, req: RequestLike) -> None:
        try:
            head = req.result()
        except Cancelled:
            return
        except Exception as e:  # noqa: BLE001 - shown in the dialog
            self.viewer.holder.set_df(None)
            self.status.setProperty("error", True)
            style.repolish(self.status)
            self.status.setText(str(_("Cannot read: {error}")).format(error=e))
            return
        self.viewer.holder.set_df(head)
        self.status.setProperty("error", False)
        style.repolish(self.status)
        self.status.setText(
            str(_("Preview: first {rows} rows, {cols} columns")).format(
                rows=len(head), cols=len(head.columns)
            )
        )

    def stop(self, _result: int = 0) -> None:
        """Cancel a running preview and drop the shown head."""
        self._preview_timer.stop()
        self.app.jobs.cancel(SLOT)
        self.viewer.holder.set_df(None)

    def accept(self) -> None:
        if self.record() is not None:
            super().accept()
