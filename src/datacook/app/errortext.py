"""DataCook's own wordings of form errors for its column, file and code editors (Qt-free).

prettyqt's `PydanticForm.error_text()` turns pydantic errors into plain texts ("Enter a
whole number.", "Enter 1 or more.", "Row 2: ..."; msgids listed in `PRETTYQT_LABELS` of
`widgets/paramsform.py`). `ParamsForm.error_text()` asks `widget_text()` first: an empty
value of a field with one of DataCook's editors (the `json_schema_extra` widget hint) says
what to do with that editor ("Choose a column." instead of "Enter a value.").
"""

from typing import TYPE_CHECKING, Any

from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Mapping


_EMPTY_BY_WIDGET = {
    "column": _("Choose a column."),
    "columns": _("Choose at least one column."),
    "column_map": _("Fill in at least one row."),
    "file": _("Choose a file."),
    "code": _("Enter some code."),
}
"""Text of an empty value per editor (widget hint)."""


def is_empty(error: Mapping[str, Any]) -> bool:
    """Whether the error is about a value that was not given (None or left out)."""
    kind = str(error.get("type", ""))
    return kind == "missing" or (error.get("input") is None and kind.endswith("_type"))


def widget_text(error: Mapping[str, Any], widget: str | None) -> str | None:
    """DataCook's text for an error of a field with editor `widget`; None: prettyqt's.

    Empty values (also "at least 1" items or characters) of the column, file and code
    editors, and "at least n" of a column list.
    """
    if widget not in _EMPTY_BY_WIDGET:
        return None
    kind = str(error.get("type", ""))
    minimum = int((error.get("ctx") or {}).get("min_length", 1))
    if is_empty(error) or (kind in ("too_short", "string_too_short") and minimum <= 1):
        return str(_EMPTY_BY_WIDGET[widget])
    if kind == "too_short" and widget == "columns":
        return str(_("Choose at least {count} columns.")).format(count=minimum)
    return None
