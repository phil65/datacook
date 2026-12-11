"""Reader dialog: a reader op's `ParamsForm` plus a live preview of the first rows.

The preview runs in the app's "reader-preview" job slot (`request_evaluate` of the reader
record without parents, `head=preview_rows` and `nrows` capped when supported so large
files preview immediately). Text readers (CSV, JSON) also offer a "Raw file" preview tab
with 0-based line numbers (transparently decompressing gzip/bzip2/xz/zstd/zip). Files are
auto-probed on open for CSV (encoding, separator, decimal, thousands, quotes, comments,
preamble, header, trailing delimiter), JSON (layout, JSON lines, encoding, compression),
Excel (sheet list, preamble, header, engine), Parquet/Feather (schema columns, row count),
and SQLite (tables/views, default query). On OK, `record()` is the reader `OpRecord` (with
the user's unmodified params) to add as a root.
"""

import pathlib
from typing import TYPE_CHECKING, Any

from cutepandas.pandaswidgets import DataFrameViewer
from prettyqt.qt import QtCore, QtWidgets

from datacook import i18n
from datacook.app import style
from datacook.app.widgets.columnchooser import form_factories
from datacook.app.widgets.paramsform import FileColumnsEditor, ParamsForm, PresetChoiceEditor
from datacook.engine import Cancelled, OpRecord, probe
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from datacook.app.controllers import AppController
    from datacook.app.protocols import RequestLike
    from datacook.engine import Op, Params


SLOT = "reader-preview"
TEXT_READERS = frozenset({"read_csv", "read_json"})
DETECT_READERS = frozenset({"read_csv", "read_json", "read_excel"})
PROBE_READERS = frozenset({
    "read_csv",
    "read_json",
    "read_excel",
    "read_parquet",
    "read_feather",
    "read_sqlite",
})
RAW_PREVIEW_BYTES = 65_536
RAW_PREVIEW_LINES = 100


def _format_size(nbytes: int) -> str:
    units = ("B", "KB", "MB", "GB")
    size = float(nbytes)
    for unit in units[:-1]:
        if size < 1024:  # noqa: PLR2004
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} {units[-1]}"


def _read_raw_preview(path: str, encoding: str | None) -> tuple[str, bool, int | None]:
    """Return `(numbered_lines, had_decode_error, file_size_bytes)` for `path`."""
    file_path = pathlib.Path(path)
    try:
        size = file_path.stat().st_size
        raw, _comp = probe.read_binary_sample(file_path, RAW_PREVIEW_BYTES)
    except OSError as exc:
        return str(_("Cannot read file: {error}")).format(error=exc), False, None
    enc = encoding or "utf-8"
    had_error = False
    try:
        text = raw.decode(enc)
    except UnicodeDecodeError as exc:
        if exc.reason == "unexpected end of data" and exc.end == len(raw) and exc.start > 0:
            try:
                text = raw[: exc.start].decode(enc)
            except UnicodeDecodeError:
                had_error = True
                text = raw.decode(enc, errors="replace")
        else:
            had_error = True
            text = raw.decode(enc, errors="replace")
    except LookupError:
        had_error = True
        text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()[:RAW_PREVIEW_LINES]
    width = max(2, len(str(max(0, len(lines) - 1))))
    numbered = "\n".join(f"{i:>{width}} | {line}" for i, line in enumerate(lines))
    return numbered, had_error, size


def _detect_tooltip(op_id: str) -> str:
    if op_id == "read_json":
        return str(
            _("Detect JSON layout (records, columns, split, table, JSON lines) and encoding")
        )
    if op_id == "read_excel":
        return str(_("Detect sheet list, leading rows, header and engine from the workbook"))
    return str(_("Detect encoding, separator, decimal sign and header from the file"))


class ReaderDialog(QtWidgets.QDialog):
    def __init__(
        self,
        app: AppController,
        op: type[Op],
        path: str | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.app = app
        self.op = op
        self._can_detect = op.id in DETECT_READERS
        self._can_probe = op.id in PROBE_READERS
        self._is_text = op.id in TEXT_READERS
        self._detected_path: str | None = None
        self._last_auto_sqlite_query: str | None = None
        self._raw_key: tuple[str, str | None] | None = None
        self._file_size: int | None = None
        self._probed_total_rows: int | None = None
        self.setObjectName("reader-dialog")
        self.setWindowTitle(str(_("Open data: {title}")).format(title=op.title))
        self.resize(980, 640)

        # --- left pane: form + auto-detect header --------------------------------------
        self.form = ParamsForm(
            op.Params,
            debounce_ms=app.state.settings.preview_debounce_ms,
            widget_factories=form_factories(lambda _i: [], getattr(op, "extensions", ())),
            translate=i18n.translate,
        )
        self.form.setObjectName("reader-form")
        self.form.configure_layout(margins=(0, 4, 8, 4), vertical_spacing=8, horizontal_spacing=10)

        self.detect_button: QtWidgets.QPushButton | None = None
        self.table_selector: QtWidgets.QComboBox | None = None
        self._table_row: QtWidgets.QWidget | None = None

        left_panel = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)

        header_row = QtWidgets.QHBoxLayout()
        header_row.setContentsMargins(0, 0, 4, 0)
        header_row.setSpacing(8)
        section_title = QtWidgets.QLabel(str(_("Import settings")))
        section_title.setObjectName("reader-section-title")
        header_row.addWidget(section_title)
        header_row.addStretch(1)
        if self._can_detect:
            btn = QtWidgets.QPushButton(str(_("Auto-detect")))
            btn.setObjectName("reader-detect-button")
            btn.setToolTip(_detect_tooltip(op.id))
            btn.clicked.connect(lambda _checked=False: self.auto_detect(trigger_preview=True))
            header_row.addWidget(btn)
            self.detect_button = btn
        left_layout.addLayout(header_row)

        if op.id == "read_sqlite":
            table_row = QtWidgets.QWidget()
            table_layout = QtWidgets.QHBoxLayout(table_row)
            table_layout.setContentsMargins(0, 0, 8, 0)
            table_layout.setSpacing(8)
            table_label = QtWidgets.QLabel(str(_("Table")))
            table_combo = QtWidgets.QComboBox()
            table_combo.setObjectName("reader-sqlite-table")
            table_combo.currentTextChanged.connect(self._on_sqlite_table_selected)
            table_layout.addWidget(table_label)
            table_layout.addWidget(table_combo, 1)
            table_row.hide()
            left_layout.addWidget(table_row)
            self.table_selector = table_combo
            self._table_row = table_row

        form_scroll = QtWidgets.QScrollArea()
        form_scroll.setWidgetResizable(True)
        form_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        form_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        form_container = QtWidgets.QWidget()
        form_box = QtWidgets.QVBoxLayout(form_container)
        form_box.setContentsMargins(0, 0, 0, 0)
        form_box.addWidget(self.form)
        form_box.addStretch(1)
        form_scroll.setWidget(form_container)
        left_layout.addWidget(form_scroll, 1)

        # --- right pane: table preview (+ raw file preview for text readers) -----------
        self.viewer = DataFrameViewer(sortable=False)
        self.preview_tabs: QtWidgets.QTabWidget | None = None
        self.raw_preview: QtWidgets.QPlainTextEdit | None = None
        self.raw_warning: QtWidgets.QLabel | None = None
        if self._is_text:
            tabs = QtWidgets.QTabWidget()
            tabs.setObjectName("reader-preview-tabs")
            tabs.setDocumentMode(True)
            tabs.addTab(self.viewer, str(_("Table preview")))

            raw_tab = QtWidgets.QWidget()
            raw_layout = QtWidgets.QVBoxLayout(raw_tab)
            raw_layout.setContentsMargins(0, 4, 0, 0)
            raw_layout.setSpacing(4)
            raw_warn = QtWidgets.QLabel()
            raw_warn.setObjectName("reader-raw-warning")
            raw_warn.setWordWrap(True)
            raw_warn.hide()
            raw_edit = QtWidgets.QPlainTextEdit()
            raw_edit.setObjectName("reader-raw-preview")
            raw_edit.setReadOnly(True)
            raw_edit.setFont(style.mono_font(9))
            raw_edit.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
            raw_layout.addWidget(raw_warn)
            raw_layout.addWidget(raw_edit, 1)
            tabs.addTab(raw_tab, str(_("Raw file")))

            self.preview_tabs = tabs
            self.raw_preview = raw_edit
            self.raw_warning = raw_warn
            right_widget: QtWidgets.QWidget = tabs
        else:
            right_widget = self.viewer

        # --- footer: status + buttons --------------------------------------------------
        self.status = QtWidgets.QLabel()
        self.status.setObjectName("reader-status")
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
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([355, 600])

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.buttons)

        # --- initial path + auto-detect + preview --------------------------------------
        if path is not None and "path" in op.Params.model_fields:
            self.form.set_raw_value({"path": path})
            if self._can_probe:
                self.auto_detect(trigger_preview=False)
            self._update_file_size(path)
            self._refresh_raw_preview(path, self._current_encoding())

        self._params: Params | None = None
        self.form.value_changed.connect(self._on_form_value)
        self.form.errors_changed.connect(self._on_errors)
        self.finished.connect(self.stop)
        if (params := self.form.get_value()) is not None:
            self._preview(params)
        else:
            self._on_errors(self.form.get_errors())

    def params(self) -> Params | None:
        return self.form.get_value()

    def record(self) -> OpRecord | None:
        params = self.params()
        return OpRecord(self.op.id, params) if params is not None else None

    def _current_encoding(self) -> str | None:
        raw = self.form.get_raw_value()
        enc = raw.get("encoding")
        return enc if isinstance(enc, str) and enc else None

    def _update_file_size(self, path: str) -> None:
        try:
            self._file_size = pathlib.Path(path).stat().st_size if path else None
        except OSError:
            self._file_size = None

    def _on_sqlite_table_selected(self, table: str) -> None:
        if not table:
            return
        query = f"SELECT * FROM {probe.quote_sql_ident(table)}"
        self._last_auto_sqlite_query = query
        self.form.set_raw_value({"query": query})
        self._params = None
        if (params := self.form.get_value()) is not None:
            self._preview(params)

    def auto_detect(self, *, trigger_preview: bool = True) -> bool:
        """Probe the selected file and populate detected reader parameters / dynamic choices."""
        if not self._can_probe:
            return False
        raw = self.form.get_raw_value()
        path = raw.get("path")
        if not isinstance(path, str) or not path or not pathlib.Path(path).is_file():
            return False
        path_changed = path != self._detected_path
        self._detected_path = path
        self._probed_total_rows = None
        self._update_file_size(path)

        updates: dict[str, Any] = {}
        if self.op.id == "read_csv":
            detected = probe.detect_csv(path)
            updates = {
                "sep": detected.sep,
                "decimal": detected.decimal,
                "thousands": detected.thousands,
                "encoding": detected.encoding,
                "header": detected.header,
                "comment": detected.comment,
                "skiprows": detected.skiprows,
                "quotechar": detected.quotechar,
                "escapechar": detected.escapechar,
                "doublequote": detected.doublequote,
                "skipinitialspace": detected.skipinitialspace,
                "index_col": detected.index_col,
                "compression": detected.compression,
                # ISO timestamps as dates: the C parser keeps them as text otherwise
                "parse_dates": list(detected.timestamp_columns) or None,
            }
            self.form.set_raw_value(updates)
            self._refresh_raw_preview(path, detected.encoding)
        elif self.op.id == "read_json":
            detected = probe.detect_json(path)
            updates = {
                "orient": detected.orient,
                "lines": detected.lines,
                "encoding": detected.encoding,
                "compression": detected.compression,
            }
            self.form.set_raw_value(updates)
            self._refresh_raw_preview(path, detected.encoding)
        elif self.op.id == "read_excel":
            current_sheet: str | int = 0 if path_changed else raw.get("sheet_name", 0)
            if not isinstance(current_sheet, (str, int)):
                current_sheet = 0
            detected = probe.detect_excel(path, sheet_name=current_sheet)
            sheet_editor = self.form.get_editor("sheet_name")
            if isinstance(sheet_editor, PresetChoiceEditor):
                if detected.sheet_names:
                    presets: list[list[Any]] = [
                        [0, f"{detected.sheet_names[0]} (1)"],
                        *([name, name] for name in detected.sheet_names[1:]),
                    ]
                else:
                    presets = [[0, N_("First sheet (0)")]]
                sheet_editor.set_presets(presets, tr=i18n.translate)
            updates = {
                "sheet_name": detected.sheet_name,
                "header": detected.header,
                "skiprows": detected.skiprows,
                "engine": detected.engine,
            }
            self.form.set_raw_value(updates)
        elif self.op.id in {"read_parquet", "read_feather"}:
            detected = (
                probe.detect_parquet(path)
                if self.op.id == "read_parquet"
                else probe.detect_feather(path)
            )
            self._probed_total_rows = detected.num_rows
            col_editor = self.form.get_editor("columns")
            if isinstance(col_editor, FileColumnsEditor):
                col_editor.set_columns(detected.columns)
        elif self.op.id == "read_sqlite":
            detected = probe.detect_sqlite(path)
            if self.table_selector is not None and self._table_row is not None:
                self.table_selector.blockSignals(True)
                try:
                    self.table_selector.clear()
                    self.table_selector.addItems(list(detected.tables))
                finally:
                    self.table_selector.blockSignals(False)
                self._table_row.setVisible(bool(detected.tables))
            current_query = str(raw.get("query") or "").strip()
            if detected.query and (
                not current_query
                or (path_changed and current_query == self._last_auto_sqlite_query)
            ):
                self._last_auto_sqlite_query = detected.query
                self.form.set_raw_value({"query": detected.query})

        if trigger_preview:
            self._params = None
            if (params := self.form.get_value()) is not None:
                self._preview(params)
        return True

    def _refresh_raw_preview(self, path: str, encoding: str | None) -> None:
        if self.raw_preview is None:
            return
        key = (path, encoding)
        if key == self._raw_key:
            return
        self._raw_key = key
        if not path:
            self._file_size = None
            self.raw_preview.clear()
            if self.raw_warning is not None:
                self.raw_warning.hide()
            return
        text, had_error, size = _read_raw_preview(path, encoding)
        self._file_size = size
        self.raw_preview.setPlainText(text)
        if self.raw_warning is not None:
            if had_error:
                enc_name = encoding or "utf-8"
                self.raw_warning.setText(
                    str(_("Some characters could not be decoded as {encoding}.")).format(
                        encoding=enc_name
                    )
                )
                self.raw_warning.show()
            else:
                self.raw_warning.hide()

    # --- preview -----------------------------------------------------------------------
    def _can_cap_preview_nrows(self, params: Params) -> bool:
        if "nrows" not in self.op.Params.model_fields:
            return False
        if self.op.id == "read_json":
            return (
                bool(getattr(params, "lines", False))
                and getattr(params, "engine", None) != "pyarrow"
            )
        if self.op.id == "read_csv":
            return (
                getattr(params, "skipfooter", 0) == 0
                and getattr(params, "engine", None) != "pyarrow"
            )
        if self.op.id == "read_excel":
            return getattr(params, "skipfooter", 0) == 0
        return True

    def _on_form_value(self, params: Params) -> None:
        path = getattr(params, "path", None)
        if (
            self._can_probe
            and isinstance(path, str)
            and path != self._detected_path
            and pathlib.Path(path).is_file()
        ):
            self.auto_detect(trigger_preview=True)
            return
        self._preview(params)

    def _preview(self, params: Params) -> None:
        if params == self._params:
            return
        self._params = params
        path = getattr(params, "path", None)
        if isinstance(path, str):
            self._update_file_size(path)
            self._refresh_raw_preview(path, getattr(params, "encoding", None))
        self.status.setProperty("error", False)
        style.repolish(self.status)
        self.status.setText(str(_("Reading preview…")))
        self._ok_enabled(True)
        rows = self.app.state.settings.preview_rows
        preview_params = params
        if self._can_cap_preview_nrows(params):
            user_nrows = getattr(params, "nrows", None)
            limit = min(user_nrows, rows) if isinstance(user_nrows, int) else rows
            preview_params = params.model_copy(update={"nrows": limit})
        record = OpRecord(self.op.id, preview_params)
        self.app.jobs.request_evaluate(SLOT, record, (), self._on_done, head=rows)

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
        if self._probed_total_rows is not None and self._probed_total_rows > len(head):
            text = str(_("Preview: first {rows} of {total:,} rows, {cols} columns")).format(
                rows=len(head), total=self._probed_total_rows, cols=len(head.columns)
            )
        else:
            text = str(_("Preview: first {rows} rows, {cols} columns")).format(
                rows=len(head), cols=len(head.columns)
            )
        if self._file_size is not None:
            text = f"{text}  ·  {_format_size(self._file_size)}"
        self.status.setText(text)

    def _on_errors(self, errors: dict[str, str]) -> None:
        self._ok_enabled(not errors)
        if errors:
            self._params = None
            self.app.jobs.cancel(SLOT)

    def _ok_enabled(self, enabled: bool) -> None:
        button = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if button is not None:
            button.setEnabled(enabled)

    def stop(self, _result: int = 0) -> None:
        """Cancel a running preview and drop the shown head."""
        self.app.jobs.cancel(SLOT)
        self.viewer.holder.set_df(None)

    def accept(self) -> None:
        if self.params() is not None:
            super().accept()
