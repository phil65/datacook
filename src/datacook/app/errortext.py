"""Plain, translated texts for pydantic validation errors of the params forms (Qt-free).

Pydantic's messages are English and technical ("List should have at least 1 item after
validation, not 0"). `error_text()` maps the common error types to own texts, worded for
the field's editor (the `json_schema_extra` widget hint): "Choose at least one column.",
"Enter a whole number.". Unknown types keep pydantic's message; errors raised by a
validator (`value_error`) keep their own text without pydantic's "Value error, " prefix.
"""

from typing import TYPE_CHECKING, Any

from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Mapping


EMPTY_TYPES = frozenset({"missing", "none_required"})
"""Error types of a value that is not there at all."""

_EMPTY_BY_WIDGET = {
    "column": _("Choose a column."),
    "columns": _("Choose at least one column."),
    "column_map": _("Fill in at least one row."),
    "model_list": _("Add at least one row."),
    "file": _("Choose a file."),
    "code": _("Enter some code."),
}

_TYPE_TEXTS = {
    "int_type": _("Enter a whole number."),
    "int_parsing": _("Enter a whole number."),
    "int_from_float": _("Enter a whole number."),
    "float_type": _("Enter a number."),
    "float_parsing": _("Enter a number."),
    "bool_type": _("Choose yes or no."),
    "bool_parsing": _("Choose yes or no."),
    "string_type": _("Enter text."),
    "literal_error": _("Choose one of the offered values."),
    "enum": _("Choose one of the offered values."),
    "json_invalid": _("Enter valid JSON."),
    "date_parsing": _("Enter a date."),
    "datetime_parsing": _("Enter a date and time."),
}

_BOUND_TEXTS = {
    "greater_than": (_("Enter a value greater than {limit}."), "gt"),
    "greater_than_equal": (_("Enter {limit} or more."), "ge"),
    "less_than": (_("Enter a value less than {limit}."), "lt"),
    "less_than_equal": (_("Enter {limit} or less."), "le"),
    "multiple_of": (_("Enter a multiple of {limit}."), "multiple_of"),
}

_VALIDATOR_PREFIXES = ("Value error, ", "Assertion failed, ")


def is_empty(error: Mapping[str, Any]) -> bool:
    """Whether the error is about a value that was not given (None or left out)."""
    kind = str(error.get("type", ""))
    return kind in EMPTY_TYPES or (error.get("input") is None and kind.endswith("_type"))


def empty_text(widget: str | None) -> str:
    """The text for an empty required field with this editor."""
    return str(_EMPTY_BY_WIDGET.get(widget or "", _("Enter a value.")))


def _too_short(widget: str | None, minimum: int) -> str:
    if minimum <= 1:
        return (
            empty_text(widget)
            if widget in _EMPTY_BY_WIDGET
            else str(_("Enter at least one value."))
        )
    if widget == "columns":
        return str(_("Choose at least {count} columns.")).format(count=minimum)
    if widget == "model_list":
        return str(_("Add at least {count} rows.")).format(count=minimum)
    return str(_("Enter at least {count} values.")).format(count=minimum)


def error_text(error: Mapping[str, Any], widget: str | None = None) -> str:  # noqa: PLR0911
    """Plain, translated text for one pydantic error (`ValidationError.errors()` item).

    `widget`: the field's editor hint (`"column"`, `"columns"`, `"column_map"`, `"file"`,
    `"code"`, or `"model_list"` for a list of rows), for "Choose a column." instead of
    "Enter a value.".
    """
    kind = str(error.get("type", ""))
    ctx = error.get("ctx") or {}
    message = str(error.get("msg", ""))
    if is_empty(error):
        return empty_text(widget)
    if kind == "too_short":
        return _too_short(widget, int(ctx.get("min_length", 1)))
    if kind == "too_long":
        return str(_("Enter at most {count} values.")).format(count=ctx.get("max_length"))
    if kind == "string_too_short":
        minimum = int(ctx.get("min_length", 1))
        if minimum <= 1:
            return empty_text(widget)
        return str(_("Enter at least {count} characters.")).format(count=minimum)
    if kind == "string_too_long":
        return str(_("Enter at most {count} characters.")).format(count=ctx.get("max_length"))
    if kind in _BOUND_TEXTS:
        text, key = _BOUND_TEXTS[kind]
        return str(text).format(limit=ctx.get(key))
    if kind in _TYPE_TEXTS:
        return str(_TYPE_TEXTS[kind])
    if kind in ("value_error", "assertion_error"):
        for prefix in _VALIDATOR_PREFIXES:
            message = message.removeprefix(prefix)
        return message
    return message


def row_text(row: int, text: str) -> str:
    """An error of one row of a list editor (`row` counts from 0)."""
    return str(_("Row {row}: {message}")).format(row=row + 1, message=text)
