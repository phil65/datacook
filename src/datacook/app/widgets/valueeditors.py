"""Form editors for values that must stay exactly what they are: number or text."""

import decimal
import re
import typing
from typing import TYPE_CHECKING, Any
lazy import json

from prettyqt.custom_widgets.pydanticform import JsonEditor, OptionalEditor
from prettyqt.qt import QtGui, QtWidgets
from prettyqt.widgets import DoubleSpinBox
lazy import pydantic_core


if TYPE_CHECKING:
    from collections.abc import Callable


FLOAT_DECIMALS = 323
"""The most a `QDoubleSpinBox` takes: it does not round the value then."""
_FLOAT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?", re.IGNORECASE)
_FLOAT_START = re.compile(r"[+-]?\d*\.?\d*(e[+-]?\d*)?", re.IGNORECASE)


class FloatEditor(DoubleSpinBox):
    """Spin box for decimal numbers: shows the shortest text of the exact value.

    Point and comma are both the decimal separator in every locale (there are no thousands
    separators); the text has the locale's.
    """

    def __init__(self, like: QtWidgets.QDoubleSpinBox) -> None:
        """Limits, step, prefix and suffix as in `like`."""
        super().__init__(show_group_separator=False)
        self.setDecimals(FLOAT_DECIMALS)
        self.set_range(like.minimum(), like.maximum())
        self.setSingleStep(like.singleStep())
        self.setPrefix(like.prefix())
        self.setSuffix(like.suffix())

    def _number(self, text: str) -> str:
        """`text` as Python writes numbers, without prefix and suffix."""
        text = text.strip().removeprefix(self.prefix()).removesuffix(self.suffix()).strip()
        return text.replace(self.locale().decimalPoint(), ".").replace(",", ".")

    @typing.override
    def textFromValue(self, value: float) -> str:
        text = repr(value).removesuffix(".0")
        if "e-" in text and abs(value) >= 1e-10:  # noqa: PLR2004 - 0.00003, not 3e-05
            text = format(decimal.Decimal(text), "f")
        return text.replace(".", self.locale().decimalPoint())

    @typing.override
    def valueFromText(self, text: str) -> float:
        number = self._number(text)
        return float(number) if _FLOAT.fullmatch(number) else self.value()

    @typing.override
    def validate(self, text: str, pos: int) -> tuple[QtGui.QValidator.State, str, int]:
        state = QtGui.QValidator.State
        number = self._number(text)
        if not _FLOAT.fullmatch(number):
            start = _FLOAT_START.fullmatch(number)
            return (state.Intermediate if start else state.Invalid), text, pos
        value = float(number)
        if self.minimum() <= value <= self.maximum():
            return state.Acceptable, text, pos
        # more digits only lead away from zero
        too_far = value > self.maximum() if value >= 0 else value < self.minimum()
        return (state.Invalid if too_far else state.Intermediate), text, pos

    @typing.override
    def stepBy(self, steps: int) -> None:
        """Steps in decimal arithmetic: 0.1 + 0.2 is 0.3."""
        self.interpretText()
        step = decimal.Decimal(repr(self.singleStep()))
        self.setValue(float(decimal.Decimal(repr(self.value())) + steps * step))
        self.selectAll()


class ValueEditor(JsonEditor):
    """Line edit of a value that may be a number, true / false or text (filter values).

    What is typed is read as JSON (10115 is a number, "10115" text), anything else is text.
    For text columns (`is_text`) everything is text, with or without the quotes. A loaded
    value stays what it is until its text is edited.
    """

    def __init__(self, placeholder: str = "", is_text: Callable[[], bool] = bool):
        super().__init__(placeholder)
        self._is_text = is_text
        self._loaded: tuple[str, Any] | None = None
        """The value from `set_value` and its text."""
        self.lineedit.textChanged.connect(self._on_text)

    def _on_text(self, text: str) -> None:
        if self._loaded is not None and text != self._loaded[0]:
            self._loaded = None

    def get_value(self) -> Any:
        text = self.lineedit.text()
        if self._loaded is not None and text == self._loaded[0]:
            return self._loaded[1]
        value = _json_or_text(text)
        return value if isinstance(value, str) or not self._is_text() else text

    def set_value(self, value: Any) -> None:
        if isinstance(value, str) and _json_or_text(value) == value:
            text = value
        else:  # also text that would read back as something else ("1", "true")
            text = json.dumps(pydantic_core.to_jsonable_python(value))
        self._loaded = (text, value)
        self.lineedit.set_text(text)


def _json_or_text(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def exact_editor(editor: QtWidgets.QWidget, is_text: Callable[[], bool]) -> QtWidgets.QWidget:
    """The editor to use in place of prettyqt's `editor` of a field."""
    if isinstance(editor, JsonEditor):
        return ValueEditor(editor.lineedit.placeholderText(), is_text)
    if isinstance(editor, QtWidgets.QDoubleSpinBox):
        return FloatEditor(editor)
    return editor


def inner_editor(editor: QtWidgets.QWidget) -> QtWidgets.QWidget:
    """The editor itself, without the check box of an optional field."""
    return editor.editor if isinstance(editor, OptionalEditor) else editor
