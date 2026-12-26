"""Value ops on all or some columns: absolute values, clip, replace.

**Fractions in integer columns.** pandas casts a float written into an arrow integer column
to the integer type (`int64[pyarrow]`: `fillna(1.5)` writes 1) and refuses it for `Int64`,
where numpy integers would become floats. Ops writing a non-integral float (fill, clip,
replace, pivot fill value) therefore turn the integer columns they work on into floats of
the same backend first (`ints_to_floats()`, `double[pyarrow]` / `Float64` / `float64`), in
`apply` and in the code alike (a shallow copy and a loop before the op's statement, which
works on the copy: `ints_to_floats_code()`). Whole numbers keep integer columns as they are.

**Means of decimal columns.** Arrow gives the mean of a `decimal128(p, s)` column that same
type, rounded to `s` places (1, 2, 2 with 0 places: 2). Ops that take means refuse such a
column (`check_decimal_mean()`) and name the way out; sums and differences are exact. Where
pandas fails on decimals with an Arrow error, `naming_decimals()` says so.
"""

import ast
import contextlib
from typing import TYPE_CHECKING, Any, Literal
lazy import math

import pydantic
from pydantic import Field
lazy import pandas as pd
lazy import pyarrow as pa

from datacook.engine import categories
from datacook.engine.ops import base, series
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from datacook.engine.frames import Frame


type Scalar = bool | int | float | str


# --- integer columns to floats ---------------------------------------------------------------


def is_fraction(value: object) -> bool:
    """Whether `value` is a float an integer column cannot hold (1.5, NaN, inf; not 2.0)."""
    return isinstance(value, float) and not value.is_integer()


ENOUGH_PLACES = 15
"""Decimal places from which a rounded mean is as good as that of 64-bit floats."""


def _decimal_type(dtype: Any) -> Any:
    """The Arrow type of a decimal column, else None."""
    if isinstance(dtype, pd.ArrowDtype) and pa.types.is_decimal(dtype.pyarrow_dtype):
        return dtype.pyarrow_dtype
    return None


CONVERT_FIRST = "Convert the column to double[pyarrow] first (Change data type)"


@contextlib.contextmanager
def naming_decimals(*inputs: Frame) -> Generator[None]:
    """Replace an Arrow error by one that names the decimal columns of `inputs`, if any."""
    try:
        yield
    except pa.ArrowException as e:
        dtypes = [item for frame in inputs for item in frame.dtypes.items()]
        names = dict.fromkeys(repr(name) for name, t in dtypes if _decimal_type(t) is not None)
        if not names:
            raise
        msg = f"this does not work with decimal columns ({', '.join(names)}). {CONVERT_FIRST}"
        raise base.OpError(msg) from e


def check_decimal_mean(frame: Frame, column: str, func: str) -> None:
    """Refuse a mean (`func`: also what is computed from one) that would be rounded."""
    if func not in ("mean", "zscore", "share", "prod"):
        return
    kind = _decimal_type(frame.dtypes.get(column))
    if kind is not None and kind.scale < ENOUGH_PLACES:
        msg = (
            f"{column!r} is {kind}: Arrow computes its {func} with too few decimal places"
            f" ({kind.scale}). {CONVERT_FIRST}"
        )
        raise base.OpError(msg)


def check_decimal_median(frame: Frame, column: str) -> None:
    """Refuse to fill a decimal column with its median, a float it cannot hold."""
    if (kind := _decimal_type(frame.dtypes.get(column))) is not None:
        msg = f"{column!r} is {kind}: it cannot hold its median, a float. {CONVERT_FIRST}"
        raise base.OpError(msg)


type FloatColumns = list[str] | Literal["all"] | None
"""Integer columns an op turns into floats: these, "all" (every column) or None (none)."""


def ints_to_floats(frame: Frame, columns: FloatColumns) -> Frame:
    """`frame` with its integer columns (of `columns`) as floats of the same backend.

    `* 1.0` keeps the backend: `int64[pyarrow]` -> `double[pyarrow]`, `Int64` -> `Float64`,
    `int64` -> `float64`. The code: `ints_to_floats_code()`.
    """
    if columns is None:
        return frame
    if columns == "all":
        return set_by_position(frame, numbered(frame).select_dtypes("integer").mul(1.0))
    base.check_unique(frame, columns)
    return base.assign_columns(frame, frame[columns].select_dtypes("integer").mul(1.0))


# Every column: by position, two of them may have the same name (joined tables).
NUMBERED = "{var}.set_axis(range({var}.shape[1]), axis=1)"


def numbered(frame: Frame) -> Frame:
    """`frame` with its columns named by position (`NUMBERED`)."""
    return frame.set_axis(range(frame.shape[1]), axis=1)


def set_by_position(frame: Frame, results: Mapping[Any, pd.Series] | Frame) -> Frame:
    """`frame` with the columns at the positions that `results` are named by replaced."""
    out = frame.copy(deep=False)
    for position, column in results.items():
        out.isetitem(position, column)
    return out


ALL_FLOATS_LOOP = (
    f"for i, column in {NUMBERED.format(var='{out}')}"
    '.select_dtypes("integer").items():\n'
    "    {out}.isetitem(i, column.mul(1.0))"
)
ALL_FLOATS_LOOP_BY_NAME = """for name, column in {out}.select_dtypes("integer").items():
    {out}[name] = column.mul(1.0)"""
"""What older versions wrote (the same, but wrong with repeated names); still recognised."""
FLOATS_LOOP = """for name, column in {out}[{columns}].select_dtypes("integer").items():
    {out}[name] = column.mul(1.0)"""


def ints_to_floats_code(var: str, output: str, columns: FloatColumns, code: str) -> str:
    """`code` (the op's statement on `output`) after setting `output` to `ints_to_floats()`.

    A shallow copy and a loop, not `var.assign(**...)`: `assign` cannot take a column named
    "self" (`base.SELF`), and with "all" any column may be named so, or two alike.
    """
    if columns is None:
        return code
    if columns == "all":
        loop = ALL_FLOATS_LOOP.format(out=output)
    else:
        loop = FLOATS_LOOP.format(out=output, columns=base.literal(columns))
    return f"{output} = {var}.copy(deep=False)\n{loop}\n{code}"


def renew_loop(stmts: Sequence[ast.stmt], old: str, new: str) -> list[ast.stmt]:
    """`stmts` with the second one as `new` if it is `old` (the code of older versions)."""
    if len(stmts) < 2 or not base.same_block(stmts[1:2], old):  # noqa: PLR2004
        return list(stmts)
    return [stmts[0], *ast.parse(new).body, *stmts[2:]]


def match_ints_to_floats(
    op: Any,
    stmt: ast.stmt,
    bound: Mapping[str, Any],
    recognise: Callable[[ast.stmt, Mapping[str, Any]], base.Match | None],
) -> base.Match | None:
    """Recognise the one-statement code of an op that may turn integer columns into floats.

    Params needing the conversion have block code (`match_ints_to_floats_block`): as one
    statement (`df.fillna(1.5)`, which truncates on arrow integers) it is user code.
    """
    match = recognise(stmt, bound)
    if match is None or op.float_columns(match.params) is not None:
        return None
    return match


def match_ints_to_floats_block(
    op: Any,
    stmts: Sequence[ast.stmt],
    bound: Mapping[str, Any],
    recognise: Callable[[ast.stmt, Mapping[str, Any]], base.Match | None],
) -> base.Match | None:
    """Recognise the `ints_to_floats_code()` block of an op.

    `recognise` reads the op's last statement, on `output` (`out[cols] = e` is read as
    `out = out.assign(**e)`); the op must regenerate exactly `stmts` from its params.
    """
    if len(stmts) != 3:  # noqa: PLR2004
        return None
    match base.assignment(stmts[0]):
        case (output, ast.Call(func=ast.Attribute(value=ast.Name(id=var), attr="copy"))) if (
            var in bound
        ):
            pass
        case _:
            return None
    last = stmts[2]
    if isinstance(last, ast.Assign) and isinstance(last.targets[0], ast.Subscript):
        copy = ast.parse(f"{output} = {output}.copy(deep=False)").body[0]
        last = base.unblock([copy, last], None)
        if last is None:
            return None
    found = recognise(last, {**bound, output: bound[var]})
    if (
        found is None
        or not found.inputs
        or found.inputs[0] != output
        or op.float_columns(found.params) is None
    ):
        return None
    inputs = (var, *found.inputs[1:])
    stmts = renew_loop(
        stmts,
        ALL_FLOATS_LOOP_BY_NAME.format(out=output),
        ALL_FLOATS_LOOP.format(out=output),
    )
    if not base.same_block(stmts, op.to_code(found.params, inputs, found.output)):
        return None
    return base.Match(found.params, inputs, found.output)


class Abs(series.SeriesOp):
    id = "abs"
    column_kinds = ("number",)
    title = _("Absolute values")
    description = _("Replace numbers by their absolute value.")
    category = categories.GENERAL
    icon = "mdi.plus-minus-variant"
    method = "abs"
    frame_call = True

    class Params(base.Params):
        columns: list[str] = Field(
            title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"}
        )


class Clip(series.SeriesOp):
    id = "clip"
    column_kinds = ("number",)
    title = _("Clip values")
    description = _(
        "Limit numbers to a range: values below the lower bound become the lower bound,"
        " values above the upper bound become the upper bound."
    )
    category = categories.GENERAL
    icon = "mdi.arrow-collapse-vertical"
    method = "clip"
    frame_call = True

    class Params(base.Params):
        columns: list[str] = Field(
            title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"}
        )
        lower: float | None = Field(None, title=N_("Lower bound"))
        upper: float | None = Field(None, title=N_("Upper bound"))

    @classmethod
    def float_columns(cls, params: Params) -> FloatColumns:
        """A fractional bound turns the integer columns into floats (like numpy integers)."""
        return params.columns if is_fraction(params.lower) or is_fraction(params.upper) else None

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        floats = cls.float_columns(params)
        frame = inputs[0]
        if floats is None or any(c not in frame.columns for c in params.columns):
            return super().apply(params, *inputs)  # (unknown columns: its error)
        frame = ints_to_floats(frame, floats)
        return base.assign_columns(frame, cls.call(params, frame[params.columns]))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        floats = cls.float_columns(params)
        if floats is None:
            return super().to_code(params, inputs, output)
        part = f"{output}[{base.literal(params.columns)}]"  # `output` is a copy already
        code = f"{part} = {cls.call_code(params, part, len(part) + 3)}"
        return ints_to_floats_code(inputs[0], output, floats, code)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        return match_ints_to_floats(cls, stmt, bound, super().from_code)

    @classmethod
    def from_block(cls, stmts: Sequence[ast.stmt], bound: Mapping[str, Any]) -> base.Match | None:
        found = match_ints_to_floats_block(cls, stmts, bound, super().from_code)
        return found if found is not None else super().from_block(stmts, bound)


def _no_nan(values: list[Scalar]) -> list[Scalar]:
    if any(isinstance(v, float) and math.isnan(v) for v in values):
        msg = "NaN is not a value to replace: use 'NaN to missing'"
        raise ValueError(msg)
    return values


class ReplaceValues(base.Op):
    """`df.replace(old, new)`; new = None replaces with a missing value (`pd.NA`).

    `pd.NA` keeps arrow dtypes (replacing with `None` would turn columns into `object`).
    """

    id = "replace_values"
    title = _("Replace values")
    description = _(
        "Replace values (in all or some columns) by a new value, or mark them as missing."
    )
    category = categories.GENERAL
    icon = "mdi.find-replace"

    class Params(base.Params):
        to_replace: list[Scalar] = Field(title=N_("Values"), min_length=1)
        value: Scalar | None = Field(None, title=N_("New value (empty: missing)"))
        columns: list[str] | None = Field(
            None, title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"}
        )

        _check_nan = pydantic.field_validator("to_replace")(_no_nan)

    @classmethod
    def value_columns(cls, field: str, values: Mapping[str, Any]) -> Sequence[str] | None:
        return (values.get("columns") or []) if field == "value" else None

    @classmethod
    def _call(cls, params: Params) -> tuple[Any, Any]:
        old: Any = params.to_replace[0] if len(params.to_replace) == 1 else params.to_replace
        if params.columns is not None:
            old = dict.fromkeys(params.columns, old)
        return old, params.value

    @classmethod
    def float_columns(cls, params: Params) -> FloatColumns:
        """A fractional new value for numbers turns the integer columns into floats."""
        if not is_fraction(params.value) or not any(
            isinstance(v, (int, float)) for v in params.to_replace
        ):
            return None
        return "all" if params.columns is None else params.columns

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        old, new = cls._call(params)
        frame = ints_to_floats(inputs[0], cls.float_columns(params))
        return frame.replace(old, pd.NA if new is None else new)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        old, new = cls._call(params)
        new_code = "pd.NA" if new is None else base.literal(new)
        floats = cls.float_columns(params)
        frame = inputs[0] if floats is None else output
        call = base.format_call(f"{frame}.replace", [base.literal(old), new_code], {})
        return ints_to_floats_code(inputs[0], output, floats, f"{output} = {call}")

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        return match_ints_to_floats(cls, stmt, bound, cls._from_code)

    @classmethod
    def from_block(cls, stmts: Sequence[ast.stmt], bound: Mapping[str, Any]) -> base.Match | None:
        return match_ints_to_floats_block(cls, stmts, bound, cls._from_code)

    @classmethod
    def _from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "replace"
            and isinstance(value.func.value, ast.Name)
            and (frame := value.func.value.id) in bound
            and len(value.args) == 2  # noqa: PLR2004
            and not value.keywords
        ):
            return None
        old_node, new_node = value.args
        try:
            old = base.literal_value(old_node)
            new = None if base.dotted_name(new_node) == "pd.NA" else base.literal_value(new_node)
        except ValueError:
            return None
        columns = None
        if isinstance(old, dict):
            columns = list(old)
            olds = list(old.values())
            if not olds or any(o != olds[0] for o in olds):
                return None  # different values per column: not this op
            old = olds[0]
        to_replace = old if isinstance(old, list) else [old]
        params = cls.Params(to_replace=to_replace, value=new, columns=columns)
        return base.Match(params, (frame,), output)
