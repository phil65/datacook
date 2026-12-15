"""Editors for the engine's column hints (`json_schema_extra={"widget": ...}`).

`PydanticForm` builds them through `widget_factories` (see `form_factories()`): each
editor offers the column names of one input frame (from `session.summary()`, so no frame is
held) and still accepts names that are not in the list (an input that is not computed yet,
or a column that only exists after an upstream edit). Every editor has `get_value()`,
`set_value()`, a `value_changed` signal and `set_columns(names, kinds)` to refresh the
offered names while keeping the value.

Column kinds: `ColumnChooser` / `ColumnsChooser` take `accepts` (the kinds the field takes,
`engine.ops.base.field_kinds()`; None: any) and `set_columns(names, kinds)` the kind of each
column (`frames.kind_of_dtype`). Columns of other kinds are listed last, disabled, with a
tooltip saying which kinds the field takes (a value naming one stays usable, so it can be
removed). Lists grow with their rows up to `MAX_VISIBLE_ROWS` (no scroll bar for short
lists inside the scrolling form).

- `ColumnChooser` (`"column"`): one name, editable combo box (empty: None, so a required
  column is invalid until one is chosen).
- `ColumnsChooser` (`"columns"`): a list of names; checkable, drag to reorder.
- `ColumnMapEditor` (`"column_map"`): `{column: value}`, one row per column, empty value =
  not included; values are text, or JSON if the field's value type is not `str`.
- `CodeEditor` (`"code"`), `FileEdit` (`"file"`): text editors returning `str`.
"""

import json
from typing import TYPE_CHECKING, Any, get_args, get_origin

from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.i18n import N_, _, translate
lazy from datacook.app.widgets.modellist import ModelListEditor, min_rows, simple_item_model


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from pydantic.fields import FieldInfo


type Kinds = Mapping[str, str]
"""`{column: kind}` (`frames.kind_of_dtype` of its dtype) of an input."""

LIST_MIN_WIDTH = 220
"""Minimum width of list editors: in a narrow form their label goes above them."""
MIN_VISIBLE_ROWS = 3
MAX_VISIBLE_ROWS = 8
"""Row counts a column list shows without scrolling (fewer rows: the list shrinks)."""

KIND_LABELS = {
    "number": N_("number"),
    "bool": N_("true / false"),
    "text": N_("text"),
    "datetime": N_("date / time"),
    "timedelta": N_("duration"),
    "category": N_("category"),
    "other": N_("other"),
}
_KIND_ORDER = tuple(KIND_LABELS)


def kind_label(kind: str) -> str:
    return translate(KIND_LABELS.get(kind, kind))


def accepts_kind(accepts: frozenset[str] | None, kind: str | None) -> bool:
    """Can a column of `kind` go into a field taking `accepts`? Unknown kinds can."""
    return accepts is None or kind is None or kind == "other" or kind in accepts


def kind_tooltip(accepts: frozenset[str], kind: str) -> str:
    """Why a column of `kind` is not offered for a field taking `accepts`."""
    wanted = ", ".join(kind_label(k) for k in sorted(accepts, key=_KIND_ORDER.index))
    text = _("Only {kinds} columns can be used here; this one holds {kind}.")
    return str(text).format(kinds=wanted, kind=kind_label(kind))


def _split(
    columns: Sequence[str], kinds: Kinds | None, accepts: frozenset[str] | None
) -> tuple[list[str], dict[str, str]]:
    """(usable names, {unusable name: tooltip}), each in input order."""
    usable: list[str] = []
    blocked: dict[str, str] = {}
    for name in columns:
        kind = (kinds or {}).get(name)
        if accepts is not None and not accepts_kind(accepts, kind):
            blocked[name] = kind_tooltip(accepts, str(kind))
        else:
            usable.append(name)
    return usable, blocked


def fit_rows(view: QtWidgets.QAbstractItemView, rows: int, extra: int = 0) -> None:
    """Fix `view`'s height to show `rows` rows (between the visible-row limits)."""
    shown = min(max(rows, MIN_VISIBLE_ROWS), MAX_VISIBLE_ROWS)
    row = view.sizeHintForRow(0) if rows else -1
    if row <= 0:
        row = view.fontMetrics().height() + 6
    view.setFixedHeight(row * shown + 2 * view.frameWidth() + extra)


_ITEM_FLAGS = (
    QtCore.Qt.ItemFlag.ItemIsEnabled
    | QtCore.Qt.ItemFlag.ItemIsSelectable
    | QtCore.Qt.ItemFlag.ItemIsUserCheckable
    | QtCore.Qt.ItemFlag.ItemIsDragEnabled
)


class ColumnChooser(QtWidgets.QComboBox):
    """One column name: editable combo box over the input's columns."""

    value_changed = QtCore.Signal(object)

    def __init__(
        self,
        columns: Sequence[str] = (),
        parent: QtWidgets.QWidget | None = None,
        *,
        kinds: Kinds | None = None,
        accepts: frozenset[str] | None = None,
    ):
        super().__init__(parent)
        self.accepts = accepts
        self._names: list[str] = []
        self._kinds: dict[str, str] = {}
        self.setEditable(True)
        self.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        self.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.setMinimumContentsLength(6)
        self.set_columns(columns, kinds)
        self.setCurrentIndex(-1)
        self.editTextChanged.connect(lambda _text: self.value_changed.emit(self.get_value()))

    def columns(self) -> list[str]:
        return [self.itemText(i) for i in range(self.count())]

    def usable_columns(self) -> list[str]:
        """The offered names that can be chosen (not disabled for their kind)."""
        model = self.model()
        return [
            self.itemText(i)
            for i in range(self.count())
            if model.flags(model.index(i, 0)) & QtCore.Qt.ItemFlag.ItemIsEnabled
        ]

    def set_columns(self, columns: Iterable[str], kinds: Kinds | None = None) -> None:
        value = self.currentText()
        names = list(columns)
        self._names = names
        self._kinds = dict(kinds or {})
        usable, blocked = _split(names, kinds, self.accepts)
        self.blockSignals(True)
        try:
            self.clear()
            self.addItems(usable)
            model = self.model()
            for name, tooltip in blocked.items():
                self.addItem(name)
                index = self.count() - 1
                self.setItemData(index, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole)
                if isinstance(model, QtGui.QStandardItemModel) and (item := model.item(index)):
                    item.setEnabled(False)
            self.setEditText(value)
        finally:
            self.blockSignals(False)

    def get_value(self) -> str | None:
        """The name; None when empty (a required column field is then invalid)."""
        return self.currentText() or None

    def set_value(self, value: str | None) -> None:
        self.setEditText("" if value is None else str(value))

    def retranslate(self) -> None:
        """Tooltips of the disabled columns."""
        self.set_columns(self._names, self._kinds)


class ColumnsChooser(QtWidgets.QListWidget):
    """A list of column names: check the wanted ones, drag them into order.

    Checked names come first, in the order of the value; names of the value that the input
    does not have (yet) are kept as checked items.
    """

    value_changed = QtCore.Signal(object)

    def __init__(
        self,
        columns: Sequence[str] = (),
        parent: QtWidgets.QWidget | None = None,
        *,
        kinds: Kinds | None = None,
        accepts: frozenset[str] | None = None,
    ):
        super().__init__(parent)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(QtCore.Qt.DropAction.MoveAction)
        self.setAlternatingRowColors(True)
        self.setMinimumWidth(LIST_MIN_WIDTH)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.accepts = accepts
        self._columns: list[str] = []
        self._kinds: dict[str, str] = {}
        self._loading = False
        self.itemChanged.connect(self._emit)
        self.model().rowsMoved.connect(self._emit)
        self.set_columns(columns, kinds)

    def _emit(self, *_args: object) -> None:
        if not self._loading:
            self.value_changed.emit(self.get_value())

    def columns(self) -> list[str]:
        return list(self._columns)

    def usable_columns(self) -> list[str]:
        """The input's names that can be checked (not disabled for their kind)."""
        return _split(self._columns, self._kinds, self.accepts)[0]

    def set_columns(self, columns: Iterable[str], kinds: Kinds | None = None) -> None:
        self._columns = list(columns)
        self._kinds = dict(kinds or {})
        self._fill(self.get_value())

    def _fill(self, value: Sequence[str]) -> None:
        self._loading = True
        try:
            self.clear()
            usable, blocked = _split(self._columns, self._kinds, self.accepts)
            names = [*value, *(c for c in usable if c not in value)]
            names += [c for c in blocked if c not in value]
            for name in dict.fromkeys(names):
                item = QtWidgets.QListWidgetItem(name)
                checked = name in value
                if name in blocked and not checked:
                    item.setFlags(_ITEM_FLAGS & ~QtCore.Qt.ItemFlag.ItemIsEnabled)
                else:
                    item.setFlags(_ITEM_FLAGS)
                state = QtCore.Qt.CheckState.Checked if checked else QtCore.Qt.CheckState.Unchecked
                item.setCheckState(state)
                if name in blocked:
                    item.setToolTip(blocked[name])
                    if checked:
                        item.setForeground(QtGui.QBrush(QtGui.QColor("#b26a00")))
                elif name not in self._columns:
                    item.setToolTip(str(_("Not a column of the input (yet)")))
                    item.setForeground(QtGui.QBrush(QtGui.QColor("#b26a00")))
                self.addItem(item)
        finally:
            self._loading = False
        fit_rows(self, self.count())

    def get_value(self) -> list[str]:
        items = (self.item(i) for i in range(self.count()))
        return [
            item.text()
            for item in items
            if item is not None and item.checkState() == QtCore.Qt.CheckState.Checked
        ]

    def set_value(self, value: Sequence[str] | None) -> None:
        self._fill(list(value or []))
        self._emit()

    def retranslate(self) -> None:
        self._fill(self.get_value())


class ColumnMapEditor(QtWidgets.QTableWidget):
    """`{column: value}`: one row per input column; a row counts if its value is not empty.

    Names of the value that the input does not have are extra rows; the last row is a blank
    one for typing a new column name.
    """

    value_changed = QtCore.Signal(object)

    def __init__(
        self,
        columns: Sequence[str] = (),
        value_is_text: bool = True,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(0, 2, parent)
        self._columns: list[str] = []
        self._text = value_is_text
        self._loading = False
        self.setHorizontalHeaderLabels([str(_("Column")), str(_("Value"))])
        self.horizontalHeader().setStretchLastSection(True)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(24)
        self.setAlternatingRowColors(True)
        self.setMinimumWidth(LIST_MIN_WIDTH)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.itemChanged.connect(self._on_item_changed)
        self.set_columns(columns)

    def columns(self) -> list[str]:
        return list(self._columns)

    def set_columns(self, columns: Iterable[str], _kinds: Kinds | None = None) -> None:
        """New input columns (kinds do not matter: every column can be a key)."""
        self._columns = list(columns)
        self._fill(self._raw())

    def _raw(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for row in range(self.rowCount()):
            key, val = self.item(row, 0), self.item(row, 1)
            name = key.text() if key is not None else ""  # " a " is a valid column name
            text = val.text() if val is not None else ""
            if name.strip() and text.strip():
                result[name] = text
        return result

    def _fill(self, raw: Mapping[str, str]) -> None:
        self._loading = True
        try:
            names = list(dict.fromkeys([*self._columns, *raw]))
            self.setRowCount(0)
            for name in [*names, ""]:
                self._append_row(name, raw.get(name, ""))
        finally:
            self._loading = False
        self._fit()

    def _fit(self) -> None:
        fit_rows(self, self.rowCount(), self.horizontalHeader().sizeHint().height())

    def _append_row(self, name: str, text: str) -> None:
        row = self.rowCount()
        self.insertRow(row)
        key = QtWidgets.QTableWidgetItem(name)
        if name in self._columns:
            key.setFlags(key.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
        self.setItem(row, 0, key)
        self.setItem(row, 1, QtWidgets.QTableWidgetItem(text))

    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._loading:
            return
        last = self.rowCount() - 1
        key = self.item(last, 0)
        if item.row() == last and key is not None and key.text().strip():
            self._loading = True
            try:
                self._append_row("", "")
            finally:
                self._loading = False
            self._fit()
        self.value_changed.emit(self.get_value())

    def _parse(self, text: str) -> Any:
        if self._text:
            return text
        try:
            return json.loads(text)
        except ValueError:
            return text

    def _format(self, value: Any) -> str:
        if self._text or isinstance(value, str):
            return str(value)
        return json.dumps(value)

    def get_value(self) -> dict[str, Any]:
        return {name: self._parse(text) for name, text in self._raw().items()}

    def set_value(self, value: Mapping[str, Any] | None) -> None:
        self._fill({str(k): self._format(v) for k, v in (value or {}).items()})
        self.value_changed.emit(self.get_value())

    def retranslate(self) -> None:
        self.setHorizontalHeaderLabels([str(_("Column")), str(_("Value"))])


class CodeEditor(QtWidgets.QPlainTextEdit):
    """Python code (monospace)."""

    value_changed = QtCore.Signal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        self.setFont(font)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.setMinimumHeight(140)
        self.textChanged.connect(lambda: self.value_changed.emit(self.get_value()))

    def get_value(self) -> str:
        return self.toPlainText()

    def set_value(self, value: str | None) -> None:
        if (value or "") != self.toPlainText():
            self.setPlainText(value or "")


class FileEdit(QtWidgets.QWidget):
    """A file path as text plus a "…" button (the reader `path` fields are `str`)."""

    value_changed = QtCore.Signal(object)

    def __init__(self, extensions: Sequence[str] = (), parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._extensions = tuple(extensions)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.line_edit = QtWidgets.QLineEdit()
        self.button = QtWidgets.QToolButton()
        self.button.setText("…")
        self.button.setToolTip(str(_("Choose a file")))
        layout.addWidget(self.line_edit, 1)
        layout.addWidget(self.button)
        self.line_edit.textChanged.connect(lambda _t: self.value_changed.emit(self.get_value()))
        self.button.clicked.connect(self._browse)

    def _browse(self) -> None:
        pattern = " ".join(f"*{ext}" for ext in self._extensions)
        filters = f"{pattern} ({pattern});;* (*)" if pattern else ""
        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, str(_("Choose a file")), self.get_value(), filters
        )
        if path:
            self.set_value(path)

    def get_value(self) -> str:
        return self.line_edit.text()

    def set_value(self, value: object) -> None:
        self.line_edit.setText("" if value is None else str(value))

    def retranslate(self) -> None:
        self.button.setToolTip(str(_("Choose a file")))


# --- factories for PydanticForm ----------------------------------------------------------


type ColumnSource = Callable[[int], list[str]]
"""`columns(input_index) -> names` of an input frame (empty if unknown)."""
type KindSource = Callable[[int], Kinds]
"""`kinds(input_index) -> {name: kind}` of an input frame (empty if unknown)."""
type FieldKinds = Callable[[str], frozenset[str] | None]
"""`accepts(field_name) -> kinds` a column param takes (None: any)."""

COLUMN_WIDGETS = ("column", "columns", "column_map")
MODEL_LIST = "model_list"
"""Factory name of the row editor for `list[Model]` fields (`ParamsForm` asks for it)."""


def _value_is_text(info: FieldInfo) -> bool:
    """`dict[str, str]` fields keep values as text; anything else is parsed as JSON."""
    annotation = info.annotation
    if get_origin(annotation) is dict:
        args = get_args(annotation)
        return len(args) == 2 and args[1] is str  # noqa: PLR2004
    return False


def form_factories(
    columns: ColumnSource,
    extensions: Sequence[str] = (),
    created: list[QtWidgets.QWidget] | None = None,
    *,
    kinds: KindSource | None = None,
    accepts: FieldKinds | None = None,
) -> dict[str, Callable[[str, FieldInfo, Mapping[str, Any]], QtWidgets.QWidget]]:
    """`widget_factories` for `PydanticForm`: column choosers, code and file editors, rows.

    Column editors (also the row editor of `list[Model]` fields, `MODEL_LIST`) are
    appended to `created` (to refresh their names later via `set_columns(names, kinds)`);
    each carries its input index as the `column_input` property. `kinds` gives the column
    kinds of an input, `accepts` the kinds a field takes (`engine.ops.base.field_kinds`):
    together they disable the columns a field cannot use.
    """

    def kinds_of(index: int) -> Kinds | None:
        return kinds(index) if kinds is not None else None

    def accepted(name: str) -> frozenset[str] | None:
        return accepts(name) if accepts is not None else None

    def track(widget: QtWidgets.QWidget, index: int) -> QtWidgets.QWidget:
        widget.setProperty("column_input", index)
        if created is not None:
            created.append(widget)
        return widget

    def column(name: str, _info: FieldInfo, hints: Mapping[str, Any]) -> QtWidgets.QWidget:
        index = int(hints.get("input", 0))
        chooser = ColumnChooser(columns(index), kinds=kinds_of(index), accepts=accepted(name))
        return track(chooser, index)

    def column_list(name: str, _info: FieldInfo, hints: Mapping[str, Any]) -> QtWidgets.QWidget:
        index = int(hints.get("input", 0))
        chooser = ColumnsChooser(columns(index), kinds=kinds_of(index), accepts=accepted(name))
        return track(chooser, index)

    def model_list(_name: str, info: FieldInfo, hints: Mapping[str, Any]) -> QtWidgets.QWidget:
        index = int(hints.get("input", 0))
        item = simple_item_model(info.annotation)
        if item is None:
            raise TypeError(f"not a list of simple models: {info.annotation!r}")
        editor = ModelListEditor(item, columns(index), kinds=kinds_of(index), rows=min_rows(info))
        return track(editor, index)

    def column_map(_name: str, info: FieldInfo, hints: Mapping[str, Any]) -> QtWidgets.QWidget:
        index = int(hints.get("input", 0))
        return track(ColumnMapEditor(columns(index), _value_is_text(info)), index)

    def code(_name: str, _info: FieldInfo, _hints: Mapping[str, Any]) -> QtWidgets.QWidget:
        return CodeEditor()

    def file(_name: str, _info: FieldInfo, hints: Mapping[str, Any]) -> QtWidgets.QWidget:
        return FileEdit(hints.get("extensions") or extensions)

    return {
        "column": column,
        "columns": column_list,
        "column_map": column_map,
        "code": code,
        "file": file,
        MODEL_LIST: model_list,
    }
