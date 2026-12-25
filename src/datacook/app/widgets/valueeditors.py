"""Form editors for values that must stay exactly what they are: number or text."""

from typing import TYPE_CHECKING, Any
lazy import json

from prettyqt.custom_widgets.pydanticform import JsonEditor, OptionalEditor
lazy import pydantic_core


if TYPE_CHECKING:
    from collections.abc import Callable

    from prettyqt.qt import QtWidgets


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
    return editor


def inner_editor(editor: QtWidgets.QWidget) -> QtWidgets.QWidget:
    """The editor itself, without the check box of an optional field."""
    return editor.editor if isinstance(editor, OptionalEditor) else editor
