"""Typed values in op params: dates, times and durations besides plain literals.

Params stay JSON-friendly (project files, agents): a value is a plain literal (`bool`,
`int`, `float`, `str`) or the text of a date / time / duration, with a `value_type` param
saying how to read it. The generated code builds the typed value from that text
(`pd.Timestamp("2024-03-01 12:00:00")`, `datetime.date(2024, 3, 1)`, `datetime.time(12, 30)`,
`pd.Timedelta("1 days 02:00:00")`), never a formatted string, and the parser reads it back
(`from_node`). The texts are normalized (`normalize`), so a value read back from its code
gives the same params.

A cell value from a frame (`from_python`: pandas / NumPy / Python scalars) becomes such a
pair; values of other types (`Decimal`, lists, ...) have none.
"""

import ast
import datetime as dt
from typing import TYPE_CHECKING, Any, Literal
lazy import math

from pydantic import Field
lazy import numpy as np
lazy import pandas as pd

from datacook.engine.ops import base
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Sequence


type Scalar = bool | int | float | str
type ValueType = Literal["value", "timestamp", "date", "time", "timedelta"]

TYPED: tuple[ValueType, ...] = ("timestamp", "date", "time", "timedelta")
"""Value types written as text in the params."""

_ERRORS = {
    "timestamp": _("Enter a date and time, e.g. 2024-03-01 12:00."),
    "date": _("Enter a date, e.g. 2024-03-01."),
    "time": _("Enter a time of day, e.g. 12:30."),
    "timedelta": _("Enter a duration, e.g. 1 days 02:00:00."),
}
"""Validation errors per value type (shown in the form as they are: translated)."""


def value_type_field() -> Any:
    """The `value_type` param: how the values are read (a combo box in the form)."""
    return Field(
        "value",
        title=N_("Type of the values"),
        description=N_(
            "Dates, times and durations are written as text, e.g. 2024-03-01 12:00, 12:30 "
            "or 1 days 02:00:00."
        ),
        json_schema_extra={
            "mapping": {
                "value": N_("As written (number, text, true / false)"),
                "timestamp": N_("Date and time"),
                "date": N_("Date"),
                "time": N_("Time of day"),
                "timedelta": N_("Duration"),
            },
        },
    )


# --- params ------------------------------------------------------------------------------


def normalize(value: Any, value_type: ValueType) -> Scalar:
    """The canonical param value of `value` read as `value_type`; ValueError if invalid.

    Plain values stay as they are; dates, times and durations are text in one canonical
    form (`str(pd.Timestamp(...))`, ISO date / time, `str(pd.Timedelta(...))`).
    """
    if value_type == "value":
        if not isinstance(value, (bool, int, float, str)):
            msg = f"not a plain value: {value!r}"
            raise ValueError(msg)  # pydantic's own type check says it first
        return value
    if not isinstance(value, str):
        raise ValueError(str(_ERRORS[value_type]))  # noqa: TRY004 - pydantic: a field error
    try:
        match value_type:
            case "timestamp":
                stamp = pd.Timestamp(value)
                if stamp is pd.NaT:
                    raise ValueError(value)  # noqa: TRY301
                return str(stamp)
            case "date":
                return dt.date.fromisoformat(value.strip()).isoformat()
            case "time":
                time = dt.time.fromisoformat(value.strip())
                if time.tzinfo is not None:
                    raise ValueError(value)  # noqa: TRY301
                return time.isoformat()
            case _:
                delta = pd.Timedelta(value)
                if delta is pd.NaT:
                    raise ValueError(value)  # noqa: TRY301
                return str(delta)
    except (ValueError, TypeError, OverflowError) as e:
        raise ValueError(str(_ERRORS[value_type])) from e


def normalize_all(values: Sequence[Any], value_type: ValueType) -> list[Scalar]:
    return [normalize(v, value_type) for v in values]


def python_value(value: Scalar, value_type: ValueType) -> Any:
    """The value the generated code builds (`apply` uses it)."""
    match value_type:
        case "value":
            return value
        case "timestamp":
            return pd.Timestamp(str(value))
        case "date":
            return dt.date.fromisoformat(str(value))
        case "time":
            return dt.time.fromisoformat(str(value))
        case _:
            return pd.Timedelta(str(value))


# --- code ------------------------------------------------------------------------------


def imports(value_type: ValueType) -> tuple[str, ...]:
    """Import lines the code of such values needs (besides pandas)."""
    return ("import datetime",) if value_type in ("date", "time") else ()


def code(value: Scalar, value_type: ValueType) -> str:
    """Python source building the value: a literal or a typed constructor call."""
    match value_type:
        case "value":
            return base.literal(value)
        case "timestamp":
            return f"pd.Timestamp({base.literal(value)})"
        case "date":
            day = dt.date.fromisoformat(str(value))
            return f"datetime.date({day.year}, {day.month}, {day.day})"
        case "time":
            time = dt.time.fromisoformat(str(value))
            parts = [time.hour, time.minute]
            if time.second or time.microsecond:
                parts.append(time.second)
            if time.microsecond:
                parts.append(time.microsecond)
            return f"datetime.time({', '.join(map(str, parts))})"
        case _:
            return f"pd.Timedelta({base.literal(value)})"


_CONSTRUCTORS: dict[str, ValueType] = {
    "pd.Timestamp": "timestamp",
    "datetime.date": "date",
    "datetime.time": "time",
    "pd.Timedelta": "timedelta",
}


def from_node(node: ast.expr) -> tuple[Scalar, ValueType]:
    """`(param value, value type)` of a literal or typed constructor; ValueError otherwise."""
    if isinstance(node, ast.Call) and (name := base.dotted_name(node.func)) in _CONSTRUCTORS:
        value_type = _CONSTRUCTORS[name]
        if node.keywords:
            raise ValueError(ast.unparse(node))
        args = [base.literal_value(a) for a in node.args]
        match value_type:
            case "timestamp" | "timedelta" if len(args) == 1 and isinstance(args[0], str):
                return normalize(args[0], value_type), value_type
            case "date" if len(args) == 3 and all(type(a) is int for a in args):  # noqa: PLR2004
                return dt.date(*args).isoformat(), value_type
            case "time" if 2 <= len(args) <= 4 and all(type(a) is int for a in args):  # noqa: PLR2004
                return dt.time(*args).isoformat(), value_type
        raise ValueError(ast.unparse(node))
    value = base.literal_value(node)
    if not isinstance(value, (bool, int, float, str)):
        raise ValueError(ast.unparse(node))  # noqa: TRY004 - "not a value" for the parsers
    return value, "value"


def from_nodes(nodes: Sequence[ast.expr]) -> tuple[list[Scalar], ValueType]:
    """Values of one type (`from_node` of each); ValueError for mixed types."""
    found = [from_node(n) for n in nodes]
    types = {t for _v, t in found}
    if len(types) > 1:
        raise ValueError("values of different types")
    return [v for v, _t in found], types.pop() if types else "value"


# --- values from frames -------------------------------------------------------------------


def from_python(value: Any) -> tuple[Scalar, ValueType] | None:  # noqa: PLR0911
    """A cell value (pandas / NumPy / Python scalar) as `(param value, value type)`.

    None for missing values, NaN / infinite floats and types without a typed form
    (`Decimal`, lists, bytes, ...).
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        if isinstance(value, np.datetime64):
            value = pd.Timestamp(value)
        elif isinstance(value, np.timedelta64):
            value = pd.Timedelta(value)
        else:
            value = value.item()
    match value:
        case bool() | int() | str():
            return value, "value"
        case float():  # NaN / inf: not in JSON params (pydantic writes null)
            return (value, "value") if math.isfinite(value) else None
        case dt.datetime():  # pd.Timestamp too
            return str(pd.Timestamp(value)), "timestamp"
        case dt.date():
            return value.isoformat(), "date"
        case dt.time() if value.tzinfo is None:
            return value.isoformat(), "time"
        case dt.timedelta():  # pd.Timedelta too
            return str(pd.Timedelta(value)), "timedelta"
    return None


def is_nan(value: Scalar) -> bool:
    return isinstance(value, float) and math.isnan(value)


def is_ordered(value: Scalar, value_type: ValueType) -> bool:
    """Whether `<` / `>` with this value make sense (numbers, text, dates, durations)."""
    if value_type != "value":
        return True
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    return (numeric or isinstance(value, str)) and not is_nan(value)


def sort_key(value: Scalar, value_type: ValueType) -> Any:
    """What `min` / `max` of typed values compare (the values the code builds)."""
    return python_value(value, value_type)


def day_bounds(value: Any) -> tuple[str, str] | None:
    """Start of the day of a timestamp cell value and of the next day (timestamp texts).

    Days of a time zone-aware value are calendar days in its zone (23 or 25 hours on a
    daylight saving change). None if `value` is no timestamp.
    """
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)
    stamp = pd.Timestamp(value) if isinstance(value, dt.datetime) else None
    if not isinstance(stamp, pd.Timestamp):  # NaT is no Timestamp
        return None
    day = stamp.tz_localize(None).normalize() if stamp.tz is not None else stamp.normalize()
    bounds = [day, day + pd.DateOffset(days=1)]
    if stamp.tz is not None:  # a midnight that does not exist / exists twice (DST at 00:00)
        bounds = [
            b.tz_localize(stamp.tz, nonexistent="shift_forward", ambiguous=True) for b in bounds
        ]
    return str(bounds[0]), str(bounds[1])


def display(value: Scalar, value_type: ValueType, width: int = 32) -> str:
    """Short text of a value for menus and step names (cut to `width` characters)."""
    text = str(value)
    if value_type == "timestamp" and text.endswith(" 00:00:00"):
        text = text.removesuffix(" 00:00:00")
    text = text.replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"
