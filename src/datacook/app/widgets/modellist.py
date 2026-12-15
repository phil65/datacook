"""Row editor for a list of small pydantic models (e.g. `Aggregation`: column, func, name).

`ModelListEditor` shows one row per item with an editor per field, a remove button per row
and "Add row" below; `get_value()` is the list of the rows' raw values (dicts), which the
form validates. `ParamsForm` uses it for `list[Model]` fields whose model has only simple
fields (`simple_item_model()`): `str`, `int`, `float`, `bool`, `Literal`, and `str | None`
(an empty text cell).

Cell editors per field:

- `"widget": "column"` hint: `ColumnChooser` over the input's columns (refreshed with
  `set_columns(names, kinds)` like the other column editors);
- `Literal`: combo box; `str` with `examples`: editable combo box offering them;
- `bool`: check box; `int` / `float`: spin box;
- other `str`: line edit (empty: None for `str | None`, the only optional cell type); hint
  `"placeholder_format"` (`"{column}_{func}"`) shows what an empty one stands for, from
  the row's other cells.

A new list (no value loaded) starts with as many empty rows as the field's `min_length`, so
a required list shows its first row ready to fill in. Such rows, and rows added with "Add
row", are *fresh* until one of their cells is changed (`fresh_rows()`): the form keeps
their errors quiet until Apply.
"""

from functools import partial
import string
import types
import typing
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin

import annotated_types
from prettyqt import widgets
from prettyqt.custom_widgets.pydanticform import ChoiceEditor, PydanticForm, resolve_field
from prettyqt.qt import QtCore, QtWidgets
import pydantic

from datacook.app.widgets.columnchooser import ColumnChooser
from datacook.i18n import _, translate


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from prettyqt.custom_widgets.pydanticform import FieldSpec
    from pydantic.fields import FieldInfo

    from datacook.app.widgets.columnchooser import Kinds


SIMPLE_TYPES = (str, int, float, bool)


def _strip(annotation: Any) -> Any:
    """`annotation` without `Annotated`, aliases and `| None`."""
    while True:
        if isinstance(annotation, typing.TypeAliasType):
            annotation = annotation.__value__
        elif get_origin(annotation) is typing.Annotated:
            annotation = get_args(annotation)[0]
        elif get_origin(annotation) in (Union, types.UnionType):
            args = [a for a in get_args(annotation) if a is not types.NoneType]
            if len(args) != 1:
                return annotation
            annotation = args[0]
        else:
            return annotation


def _is_simple(spec: FieldSpec) -> bool:
    """A field a row cell can edit; only plain text cells can be empty (`str | None`)."""
    annotation = _strip(spec.annotation)
    if spec.optional:
        return annotation is str and not spec.info.examples
    return annotation in SIMPLE_TYPES or get_origin(annotation) is Literal


def simple_item_model(annotation: Any) -> type[pydantic.BaseModel] | None:
    """The item model of a `list[Model]` annotation whose fields are all simple, else None.

    Not for `list[Model] | None` (no "unset" state in the row editor).
    """
    while True:
        if isinstance(annotation, typing.TypeAliasType):
            annotation = annotation.__value__
        elif get_origin(annotation) is typing.Annotated:
            annotation = get_args(annotation)[0]
        else:
            break
    if get_origin(annotation) is not list or not (args := get_args(annotation)):
        return None
    item = _strip(args[0])
    if not (isinstance(item, type) and issubclass(item, pydantic.BaseModel)):
        return None
    specs = [resolve_field(name, info) for name, info in item.model_fields.items()]
    return item if specs and all(_is_simple(spec) for spec in specs) else None


def min_rows(info: FieldInfo) -> int:
    """The field's `min_length` (rows a new list starts with)."""
    return next(
        (int(m.min_length) for m in info.metadata if isinstance(m, annotated_types.MinLen)), 0
    )


class _TextCell(QtWidgets.QLineEdit):
    """Line edit; empty is None for an optional field."""

    value_changed = QtCore.Signal(object)

    def __init__(self, optional: bool):
        super().__init__()
        self._optional = optional
        self.textChanged.connect(lambda _text: self.value_changed.emit(self.get_value()))

    def get_value(self) -> str | None:
        text = self.text()
        return None if self._optional and not text.strip() else text

    def set_value(self, value: object) -> None:
        self.setText("" if value is None else str(value))


class ModelListEditor(QtWidgets.QWidget):
    """One row of cell editors per list item, remove buttons, "Add row"."""

    value_changed = QtCore.Signal(object)

    def __init__(
        self,
        model: type[pydantic.BaseModel],
        columns: Sequence[str] = (),
        parent: QtWidgets.QWidget | None = None,
        *,
        kinds: Kinds | None = None,
        rows: int = 1,
    ):
        super().__init__(parent)
        self.model = model
        self._specs = [resolve_field(name, info) for name, info in model.model_fields.items()]
        self._columns = list(columns)
        self._kinds: dict[str, str] = dict(kinds or {})
        self._min_rows = rows
        self._rows: list[dict[str, QtWidgets.QWidget]] = []
        self._fresh: list[bool] = []
        self._removers: list[QtWidgets.QToolButton] = []
        self._loading = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self._grid_host = QtWidgets.QWidget()
        self._grid = QtWidgets.QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(4)
        self._grid.setVerticalSpacing(4)
        self._headers: list[QtWidgets.QLabel] = []
        for col, _spec in enumerate(self._specs):
            label = QtWidgets.QLabel()
            label.setObjectName("model-list-header")
            label.setEnabled(False)  # muted, like a table header
            self._grid.addWidget(label, 0, col)
            self._grid.setColumnStretch(col, 1)
            self._headers.append(label)
        layout.addWidget(self._grid_host)
        self.add_button = QtWidgets.QToolButton()
        self.add_button.setObjectName("model-list-add")
        self.add_button.setAutoRaise(True)
        self.add_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.add_button.clicked.connect(self.add_row)
        layout.addWidget(self.add_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.retranslate()
        self._load([{} for _ in range(rows)], fresh=[True] * rows)

    # --- value -------------------------------------------------------------------------
    def get_value(self) -> list[dict[str, Any]]:
        return [self._row_value(row) for row in self._rows]

    def set_value(self, value: Iterable[pydantic.BaseModel | Mapping[str, Any]] | None) -> None:
        items = [
            v.model_dump() if isinstance(v, pydantic.BaseModel) else dict(v) for v in value or []
        ]
        self._load(items)
        self.value_changed.emit(self.get_value())

    def row_count(self) -> int:
        return len(self._rows)

    def fresh_rows(self) -> set[int]:
        """Rows (from 0) that were added empty and not edited since."""
        return {i for i, fresh in enumerate(self._fresh) if fresh}

    def cell(self, row: int, field: str) -> QtWidgets.QWidget:
        """The editor of `field` in `row` (tests)."""
        return self._rows[row][field]

    # --- columns -----------------------------------------------------------------------
    def columns(self) -> list[str]:
        return list(self._columns)

    def set_columns(self, columns: Iterable[str], kinds: Kinds | None = None) -> None:
        self._columns = list(columns)
        self._kinds = dict(kinds or {})
        for row in self._rows:
            for editor in row.values():
                if isinstance(editor, ColumnChooser):
                    editor.set_columns(self._columns, self._kinds)

    # --- rows --------------------------------------------------------------------------
    def add_row(self) -> None:
        """Append an empty row (defaults) and focus its first cell."""
        row = self._append({}, fresh=True)
        self._update_removers()
        self.value_changed.emit(self.get_value())
        first = next(iter(row.values()), None)
        if first is not None:
            first.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    def remove_row(self, index: int) -> None:
        items = self.get_value()
        fresh = list(self._fresh)
        del items[index], fresh[index]
        self._load(items, fresh)
        self.value_changed.emit(self.get_value())

    def _load(
        self, items: Sequence[Mapping[str, Any]], fresh: Sequence[bool] | None = None
    ) -> None:
        self._loading = True
        try:
            for widget in [*(e for row in self._rows for e in row.values()), *self._removers]:
                self._grid.removeWidget(widget)
                widget.hide()  # deleted later: must not show at its old place meanwhile
                widget.deleteLater()
            self._rows = []
            self._fresh = []
            self._removers = []
            for i, item in enumerate(items):
                self._append(item, fresh=bool(fresh[i]) if fresh is not None else False)
        finally:
            self._loading = False
        self._update_removers()

    def _append(
        self, item: Mapping[str, Any], *, fresh: bool = False
    ) -> dict[str, QtWidgets.QWidget]:
        grid_row = len(self._rows) + 1
        row: dict[str, QtWidgets.QWidget] = {}
        loading, self._loading = self._loading, True
        try:
            for col, spec in enumerate(self._specs):
                editor = self._make_cell(spec)
                editor.setObjectName(f"{spec.name}-{grid_row - 1}")
                if spec.info.description:
                    editor.setToolTip(translate(spec.info.description))
                default = spec.info.get_default(call_default_factory=True)
                value = item.get(spec.name, None if spec.info.is_required() else default)
                if value is not None:
                    editor.set_value(value)  # ty: ignore[missing-attribute]
                editor.value_changed.connect(partial(self._on_cell_changed, row))  # ty: ignore[missing-attribute]
                self._grid.addWidget(editor, grid_row, col)
                row[spec.name] = editor
            remover = QtWidgets.QToolButton()
            remover.setObjectName("model-list-remove")
            remover.setAutoRaise(True)
            remover.setText("✕")
            remover.setToolTip(str(_("Remove this row")))
            remover.clicked.connect(lambda _checked=False, r=row: self._remove(r))
            self._grid.addWidget(remover, grid_row, len(self._specs))
        finally:
            self._loading = loading
        self._rows.append(row)
        self._fresh.append(fresh)
        self._removers.append(remover)
        self._update_placeholders(row)
        return row

    def _remove(self, row: dict[str, QtWidgets.QWidget]) -> None:
        if row in self._rows:
            self.remove_row(self._rows.index(row))

    def _update_removers(self) -> None:
        """At least `min_rows` rows stay: their remove buttons are disabled."""
        can_remove = len(self._rows) > self._min_rows
        for button in self._removers:
            button.setEnabled(can_remove)

    def _make_cell(self, spec: FieldSpec) -> QtWidgets.QWidget:
        annotation = _strip(spec.annotation)
        if spec.hints.get("widget") == "column":
            return ColumnChooser(self._columns, kinds=self._kinds)
        if get_origin(annotation) is Literal:
            return ChoiceEditor([(str(v), v) for v in get_args(annotation)])
        if annotation is str and spec.info.examples:
            return ChoiceEditor([(str(e), e) for e in spec.info.examples], editable=True)
        if annotation is bool:
            return widgets.CheckBox()
        if annotation in (int, float):
            return PydanticForm._number_editor(spec, is_int=annotation is int)
        return _TextCell(spec.optional)

    def _row_value(self, row: Mapping[str, QtWidgets.QWidget]) -> dict[str, Any]:
        return {name: editor.get_value() for name, editor in row.items()}  # ty: ignore[missing-attribute]

    def _update_placeholders(self, row: Mapping[str, QtWidgets.QWidget]) -> None:
        values = self._row_value(row)
        for spec in self._specs:
            editor = row[spec.name]
            if not isinstance(editor, _TextCell):
                continue
            fmt = spec.hints.get("placeholder_format")
            placeholder = translate(str(spec.hints.get("placeholder", "")))
            if fmt and all(values.get(k) not in (None, "") for k in _format_keys(str(fmt))):
                placeholder = str(fmt).format(**values)
            editor.setPlaceholderText(placeholder)

    def _on_cell_changed(self, changed: dict[str, QtWidgets.QWidget], *_args: object) -> None:
        if self._loading:
            return
        if changed in self._rows:
            self._fresh[self._rows.index(changed)] = False
        for row in self._rows:
            self._update_placeholders(row)
        self.value_changed.emit(self.get_value())

    # --- texts -------------------------------------------------------------------------
    def retranslate(self) -> None:
        for label, spec in zip(self._headers, self._specs, strict=True):
            title = spec.info.title or spec.name.replace("_", " ").capitalize()
            label.setText(translate(title))
            label.setToolTip(translate(spec.info.description) if spec.info.description else "")
        self.add_button.setText(f"+ {_('Add row')}")
        self.add_button.setToolTip(str(_("Add a row")))
        for button in self._removers:
            button.setToolTip(str(_("Remove this row")))


def _format_keys(fmt: str) -> list[str]:
    return [name for _text, name, _spec, _conv in string.Formatter().parse(fmt) if name]
