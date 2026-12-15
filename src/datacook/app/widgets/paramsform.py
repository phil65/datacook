"""Enhanced `PydanticForm` subclass and editors shared by `ReaderDialog` and `ParamsPanel`.

Adds DataCook-specific capabilities on top of `prettyqt.custom_widgets.PydanticForm`:

- `"presets"` hint (`[[value, label], ...]`, optionally `"editable": True`): dropdown with
  translated labels; when `None` is one of the preset values, no separate checkbox wrapper
  is added. Choices can be updated dynamically via `set_presets(...)`.
- `"widget": "optional_count"`: single spin box whose zero value represents `None` (with
  translated `specialValueText`, e.g. "None" / "No limit"), avoiding a checkbox wrapper.
- `"widget": "csv_header"` / `"excel_header"`: combo box ("First row" / "No header" /
  "Row number") with an inline row-index spin box when "Row number" is chosen.
- `"widget": "nullable_json"`: line edit returning `None` when empty, else JSON-decoded
  value (or plain string fallback); also for required values where empty must not count
  as `""` (fill missing values: `""` is typed as JSON).
- `"widget": "file_columns"`: comma-separated text input that upgrades to a checkable
  column list once a binary file's schema has been probed (empty selection -> `None`).
- `"nullable_empty": True`: string-list editor returning `None` when empty (no checkbox).
- `"section": "advanced"`: fields grouped inside a collapsible "More options" drawer with
  a live count badge of non-default settings; auto-expands when editing a step with active
  advanced options.

From prettyqt's `PydanticForm` (>= 1.75): the `"when"` hint (a field shows only while
other fields hold given values), rows for `list[Model]` fields (`ModelListEditor`; its
`"column"` cells come from the `"column"` factory of `form_factories`), plain error texts
(here `error_text()` adds DataCook's wordings for its editors from `app/errortext.py`:
"Choose at least one column."), and `defer_errors=True` (a new step: a field shows its
error only after the user changed it, or after `reveal_errors()`, Apply pressed;
`get_errors()` always has all of them, Apply stays disabled, `visible_errors()` the shown
ones).
"""

import typing
from typing import TYPE_CHECKING, Any
lazy import json

from prettyqt.custom_widgets.pydanticform import (
    FieldSpec,
    OptionalEditor,
    PydanticForm,
    StringListEditor,
)
from prettyqt.qt import QtCore, QtWidgets

from datacook.app import errortext
from datacook.app.widgets.columnchooser import (
    ColumnChooser,
    ColumnMapEditor,
    ColumnsChooser,
    FileEdit,
)
from datacook.i18n import N_
lazy from datacook.engine.ops.sources import vega_catalog


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    import pydantic
    from pydantic_core import ErrorDetails


# prettyqt's PydanticForm passes its own texts (`pydanticform.MESSAGES`) through
# `translate`; listed here so that the gettext scan (`_`, `N_`) keeps them in our catalog
# (`tests/app/test_param_forms.py` checks the list is complete).
PRETTYQT_LABELS = (
    N_("Set a value"),
    N_("Enter a value."),
    N_("Choose a value."),
    N_("Row {row}: {message}"),
    N_("{field}: {message}"),
    N_("Add row"),
    N_("Add a row"),
    N_("Remove this row"),
    N_("Enter a whole number."),
    N_("Enter a number."),
    N_("Choose yes or no."),
    N_("Enter text."),
    N_("Choose one of the offered values."),
    N_("Enter valid JSON."),
    N_("Enter a date."),
    N_("Enter a date and time."),
    N_("Enter a time."),
    N_("Enter a value greater than {limit}."),
    N_("Enter {limit} or more."),
    N_("Enter a value less than {limit}."),
    N_("Enter {limit} or less."),
    N_("Enter a multiple of {limit}."),
    N_("Enter at least {count} characters."),
    N_("Enter at most {count} characters."),
    N_("Enter at least {count} values."),
    N_("Enter at most {count} values."),
    N_("Add at least one row."),
    N_("Add at least {count} rows."),
    N_("Add at most {count} rows."),
    N_("Choose at least one value."),
    N_("Choose at least {count} values."),
    N_("Choose at most {count} values."),
    N_("Enter at least one value."),
)


class PresetChoiceEditor(QtWidgets.QComboBox):
    """Combo box over `[(value, label), ...]`, optionally editable and nullable."""

    value_changed = QtCore.Signal(object)

    def __init__(
        self,
        presets: Sequence[Sequence[Any]],
        *,
        editable: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self._values: list[Any] = [item[0] for item in presets]
        self._raw_labels: list[str] = [str(item[1]) for item in presets]
        self._has_none = any(v is None for v in self._values)
        for label in self._raw_labels:
            self.addItem(label)
        if editable:
            self.setEditable(True)
            self.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
            self.editTextChanged.connect(self._emit)
        self.currentIndexChanged.connect(self._emit)

    def _emit(self, *_args: object) -> None:
        self.value_changed.emit(self.get_value())

    @property
    def raw_labels(self) -> list[str]:
        return list(self._raw_labels)

    def set_presets(
        self,
        presets: Sequence[Sequence[Any]],
        *,
        tr: Callable[[str], str] | None = None,
    ) -> None:
        """Replace preset entries dynamically while preserving the current value."""
        current = self.get_value()
        self.blockSignals(True)
        try:
            self.clear()
            self._values = [item[0] for item in presets]
            self._raw_labels = [str(item[1]) for item in presets]
            self._has_none = any(v is None for v in self._values)
            for label in self._raw_labels:
                self.addItem(tr(label) if tr is not None else label)
            self._apply_value(current)
        finally:
            self.blockSignals(False)

    def set_labels(self, labels: Sequence[str]) -> None:
        current = self.get_value()
        self.blockSignals(True)
        try:
            for i, label in enumerate(labels):
                if i < self.count():
                    self.setItemText(i, label)
            self._apply_value(current)
        finally:
            self.blockSignals(False)

    def get_value(self) -> Any:
        idx = self.currentIndex()
        if self.isEditable():
            text = self.currentText()
            if 0 <= idx < len(self._values) and text == self.itemText(idx):
                return self._values[idx]
            for i, val in enumerate(self._values):
                if text == self.itemText(i):
                    return val
            if text == "" and self._has_none:
                return None
            return text
        return self._values[idx] if 0 <= idx < len(self._values) else None

    def _apply_value(self, value: Any) -> None:
        for i, v in enumerate(self._values):
            if v == value and type(v) is type(value):
                self.setCurrentIndex(i)
                if self.isEditable():
                    self.setEditText(self.itemText(i))
                return
        if self.isEditable() and value is not None:
            self.setCurrentIndex(-1)
            self.setEditText(str(value))
        else:
            self.setCurrentIndex(-1)

    def set_value(self, value: Any) -> None:
        self.blockSignals(True)
        try:
            self._apply_value(value)
        finally:
            self.blockSignals(False)


class OptionalCountEditor(QtWidgets.QSpinBox):
    """Spin box where `0` displays `none_label` and returns `None`; `>= 1` returns `int`."""

    value_changed = QtCore.Signal(object)

    def __init__(
        self,
        none_label: str = N_("None"),
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self._raw_none_label = none_label
        self.setRange(0, 1_000_000_000)
        self.setSpecialValueText(none_label)
        self.setValue(0)
        self.valueChanged.connect(lambda _v: self.value_changed.emit(self.get_value()))

    @property
    def raw_none_label(self) -> str:
        return self._raw_none_label

    def set_none_label(self, label: str) -> None:
        self.setSpecialValueText(label)

    def get_value(self) -> int | None:
        val = self.value()
        return None if val <= 0 else val

    def set_value(self, value: int | None) -> None:
        self.blockSignals(True)
        try:
            self.setValue(0 if value is None or value <= 0 else int(value))
        finally:
            self.blockSignals(False)


class HeaderRowEditor(QtWidgets.QWidget):
    """Editor for pandas `header`: first row (`infer_value`), `None`, or custom row `int`."""

    value_changed = QtCore.Signal(object)

    _LABELS = (N_("First row"), N_("No header"), N_("Row number"))

    def __init__(
        self,
        *,
        infer_value: int | str = "infer",
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self._infer_value = infer_value
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.combo = QtWidgets.QComboBox()
        self.combo.addItems(list(self._LABELS))
        self.spin = QtWidgets.QSpinBox()
        self.spin.setRange(0, 100_000)
        self.spin.setValue(0)
        self.spin.setFixedWidth(78)
        self.spin.hide()
        layout.addWidget(self.combo, 1)
        layout.addWidget(self.spin)
        self.combo.currentIndexChanged.connect(self._on_mode_changed)
        self.spin.valueChanged.connect(lambda _v: self.value_changed.emit(self.get_value()))

    def _on_mode_changed(self, index: int) -> None:
        self.spin.setVisible(index == 2)  # noqa: PLR2004
        self.value_changed.emit(self.get_value())

    def retranslate(self, tr: Callable[[str], str]) -> None:
        self.combo.blockSignals(True)
        try:
            for i, label in enumerate(self._LABELS):
                self.combo.setItemText(i, tr(label))
        finally:
            self.combo.blockSignals(False)

    def get_value(self) -> int | str | None:
        idx = self.combo.currentIndex()
        if idx == 0:
            return self._infer_value
        if idx == 1:
            return None
        return self.spin.value()

    def set_value(self, value: int | str | None) -> None:
        self.combo.blockSignals(True)
        self.spin.blockSignals(True)
        try:
            if value == self._infer_value and type(value) is type(self._infer_value):
                self.combo.setCurrentIndex(0)
                self.spin.hide()
            elif value is None:
                self.combo.setCurrentIndex(1)
                self.spin.hide()
            else:
                self.combo.setCurrentIndex(2)
                self.spin.setValue(max(0, int(value)))
                self.spin.show()
        finally:
            self.combo.blockSignals(False)
            self.spin.blockSignals(False)


class NullableStringListEditor(StringListEditor):
    """`StringListEditor` that returns `None` when empty (no `OptionalEditor` checkbox)."""

    def get_value(self) -> list[str] | None:
        items = super().get_value()
        return items or None


class NullableJsonEditor(QtWidgets.QLineEdit):
    """Line edit returning `None` when empty, else parsed JSON or plain text."""

    value_changed = QtCore.Signal(object)

    def __init__(self, placeholder: str = "", parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        if placeholder:
            self.setPlaceholderText(placeholder)
        self.textChanged.connect(lambda _t: self.value_changed.emit(self.get_value()))

    def get_value(self) -> Any:
        return self._read(self.text())

    @staticmethod
    def _read(text: str) -> Any:
        text = text.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError:
            return text

    def _reads_back(self, value: str) -> bool:
        return self._read(value) == value and type(self._read(value)) is str

    def set_value(self, value: Any) -> None:
        self.blockSignals(True)
        try:
            if value is None:
                self.setText("")
            elif isinstance(value, str) and self._reads_back(value):
                self.setText(value)
            else:  # also text that would read back as something else ("", " a", "1")
                self.setText(json.dumps(value))
        finally:
            self.blockSignals(False)


class FileColumnsEditor(QtWidgets.QStackedWidget):
    """Column subset selector for file readers (Parquet / Feather).

    Starts as a comma-separated text input; once `set_columns(names)` provides schema
    columns from probing the file, switches to a checkable `ColumnsChooser` (leaving
    everything unchecked returns `None` = read all columns).
    """

    value_changed = QtCore.Signal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._text = NullableStringListEditor(False, "col_a, col_b")
        self._chooser = ColumnsChooser()
        self._chooser.setFixedHeight(120)
        self.addWidget(self._text)
        self.addWidget(self._chooser)
        self.setCurrentIndex(0)
        self._text.value_changed.connect(self._emit)
        self._chooser.value_changed.connect(self._emit)

    def _emit(self, *_args: object) -> None:
        self.value_changed.emit(self.get_value())

    def set_columns(self, columns: Iterable[str]) -> None:
        names = list(columns)
        current = self.get_value()
        self.blockSignals(True)
        try:
            if names:
                self._chooser.set_columns(names)
                self._chooser.set_value(current or [])
                self.setCurrentIndex(1)
            else:
                self._text.set_value(current)
                self.setCurrentIndex(0)
        finally:
            self.blockSignals(False)
        self.updateGeometry()

    def columns(self) -> list[str]:
        return self._chooser.columns() if self.currentIndex() == 1 else []

    def get_value(self) -> list[str] | None:
        if self.currentIndex() == 1:
            return self._chooser.get_value() or None
        return self._text.get_value()

    def set_value(self, value: Sequence[str] | None) -> None:
        self.blockSignals(True)
        try:
            items = list(value) if value else None
            self._text.set_value(items)
            self._chooser.set_value(items or [])
        finally:
            self.blockSignals(False)

    @typing.override
    def sizeHint(self) -> QtCore.QSize:
        current = self.currentWidget()
        return current.sizeHint() if current is not None else super().sizeHint()

    @typing.override
    def minimumSizeHint(self) -> QtCore.QSize:
        current = self.currentWidget()
        return current.minimumSizeHint() if current is not None else super().minimumSizeHint()


class ParamsForm(PydanticForm):
    """DataCook parameter form with alias unwrapping, preset dropdowns, and advanced drawer."""

    def __init__(
        self,
        model: type[pydantic.BaseModel] | pydantic.BaseModel,
        *,
        debounce_ms: int = 200,
        widget_factories: Mapping[str, Any] | None = None,
        translate: Callable[[str], str] | None = None,
        parent: QtWidgets.QWidget | None = None,
        defer_errors: bool = False,
        **kwargs: Any,
    ):
        self._advanced_fields: list[str] = []
        self._advanced_toggle: QtWidgets.QToolButton | None = None
        self._advanced_container: QtWidgets.QWidget | None = None
        self._advanced_layout: QtWidgets.QFormLayout | None = None
        self._user_toggled_advanced = False
        super().__init__(
            model,
            debounce_ms=debounce_ms,
            widget_factories=widget_factories,
            translate=translate,
            defer_errors=defer_errors,
            parent=parent,
            **kwargs,
        )
        if self._advanced_toggle is not None:
            self.edited.connect(self._update_advanced_toggle)
            self._update_advanced_toggle()
            if self._advanced_modified_count() > 0:
                self.set_advanced_expanded(True, user=False)

    def configure_layout(
        self,
        *,
        margins: tuple[int, int, int, int] = (0, 4, 8, 4),
        vertical_spacing: int = 8,
        horizontal_spacing: int = 10,
        wrap_long_rows: bool = False,
    ) -> None:
        """Apply consistent form spacing and growth policy to main and advanced sections."""
        for layout in (self._layout, self._advanced_layout):
            if not isinstance(layout, QtWidgets.QFormLayout):
                continue
            if layout is self._layout:
                layout.setContentsMargins(*margins)
            else:
                layout.setContentsMargins(0, 2, 0, 2)
            layout.setVerticalSpacing(vertical_spacing)
            layout.setHorizontalSpacing(horizontal_spacing)
            layout.setFieldGrowthPolicy(
                QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
            )
            if wrap_long_rows:
                layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)

    @property
    def has_advanced(self) -> bool:
        return bool(self._advanced_fields)

    def is_advanced_expanded(self) -> bool:
        return self._advanced_toggle is not None and self._advanced_toggle.isChecked()

    def set_advanced_expanded(self, expanded: bool, *, user: bool = True) -> None:
        if self._advanced_toggle is None or self._advanced_container is None:
            return
        if user:
            self._user_toggled_advanced = True
        self._advanced_toggle.blockSignals(True)
        try:
            self._advanced_toggle.setChecked(expanded)
        finally:
            self._advanced_toggle.blockSignals(False)
        self._advanced_toggle.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow
        )
        self._advanced_container.setVisible(expanded)

    def _ensure_advanced_section(self) -> QtWidgets.QFormLayout:
        if self._advanced_layout is not None:
            return self._advanced_layout
        toggle = QtWidgets.QToolButton()
        toggle.setObjectName("params-advanced-toggle")
        toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(QtCore.Qt.ArrowType.RightArrow)
        toggle.setCheckable(True)
        toggle.setChecked(False)
        toggle.setAutoRaise(True)
        toggle.toggled.connect(lambda checked: self.set_advanced_expanded(checked, user=True))
        container = QtWidgets.QWidget()
        container.setObjectName("params-advanced-container")
        adv_layout = QtWidgets.QFormLayout(container)
        adv_layout.setContentsMargins(0, 6, 0, 2)
        adv_layout.setVerticalSpacing(8)
        adv_layout.setHorizontalSpacing(10)
        adv_layout.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        container.hide()
        self._layout.addRow(toggle)
        self._layout.addRow(container)
        self._advanced_toggle = toggle
        self._advanced_container = container
        self._advanced_layout = adv_layout
        return adv_layout

    def _add_field(self, spec: FieldSpec) -> None:
        if spec.hints.get("section") != "advanced":
            super()._add_field(spec)
        else:
            adv_layout = self._ensure_advanced_section()
            main_layout = self._layout
            self._layout = adv_layout
            try:
                super()._add_field(spec)
            finally:
                self._layout = main_layout
            self._advanced_fields.append(spec.name)

    def create_editor(self, spec: FieldSpec) -> QtWidgets.QWidget:  # noqa: PLR0911
        hints = spec.hints
        widget_name = hints.get("widget")
        if widget_name == "csv_header":
            return HeaderRowEditor(infer_value="infer")
        if widget_name == "excel_header":
            return HeaderRowEditor(infer_value=0)
        if widget_name == "optional_count":
            return OptionalCountEditor(str(hints.get("none_label", N_("None"))))
        if widget_name == "nullable_json":
            return NullableJsonEditor(str(hints.get("placeholder", "")))
        if widget_name == "file_columns":
            return FileColumnsEditor()
        if widget_name == "vega_dataset":
            presets = [[item.name, item.name] for item in vega_catalog()]
            return PresetChoiceEditor(presets, editable=True)
        if "presets" in hints:
            presets = hints["presets"]
            editor = PresetChoiceEditor(presets, editable=bool(hints.get("editable", False)))
            if spec.optional and not any(item[0] is None for item in presets):
                return OptionalEditor(editor)
            return editor
        if hints.get("nullable_empty"):
            return NullableStringListEditor(
                bool(hints.get("multiline", False)), str(hints.get("placeholder", ""))
            )
        return super().create_editor(spec)

    def _apply_texts(self, spec: FieldSpec) -> None:
        super()._apply_texts(spec)
        editor = self._editors[spec.name]
        inner = editor.editor if isinstance(editor, OptionalEditor) else editor
        if isinstance(inner, PresetChoiceEditor):
            inner.set_labels([self._tr(label) for label in inner.raw_labels])
        elif isinstance(inner, OptionalCountEditor):
            inner.set_none_label(self._tr(inner.raw_none_label))
        elif isinstance(inner, HeaderRowEditor):
            inner.retranslate(self._tr)
        elif isinstance(inner, (ColumnChooser, ColumnsChooser, ColumnMapEditor, FileEdit)):
            inner.retranslate()

    def retranslate(self) -> None:
        super().retranslate()
        self._update_advanced_toggle()

    def set_raw_value(self, value: pydantic.BaseModel | Mapping[str, Any]) -> None:
        super().set_raw_value(value)
        self._update_advanced_toggle()
        if not self._user_toggled_advanced and self._advanced_modified_count() > 0:
            self.set_advanced_expanded(True, user=False)

    def error_text(
        self,
        error: ErrorDetails,
        spec: FieldSpec | None = None,
        editor: QtWidgets.QWidget | None = None,
    ) -> str:
        """The text of prettyqt, or ours for our editors ("Choose a column.")."""
        # only errors of the field itself (or of a row cell): not of a value inside a
        # column map / list ("columns.a"), which is no empty field
        own = spec is not None and error["loc"][-1:] == (spec.name,)
        widget = spec.hints.get("widget") if own and spec is not None else None
        text = errortext.widget_text(error, str(widget) if widget else None)
        return text if text is not None else super().error_text(error, spec, editor)

    def _advanced_modified_count(self) -> int:
        if not self._advanced_fields:
            return 0
        raw = self.get_raw_value()
        count = 0
        for name in self._advanced_fields:
            info = self._model_cls.model_fields[name]
            default = info.get_default(call_default_factory=True)
            if raw.get(name) != default:
                count += 1
        return count

    def _update_advanced_toggle(self) -> None:
        if self._advanced_toggle is None:
            return
        base = self._tr(N_("More options"))
        modified = self._advanced_modified_count()
        self._advanced_toggle.setText(f"{base} ({modified})" if modified else base)
