"""Value ops on all or some columns: absolute values, clip, replace.

**Fractions in integer columns.** pandas casts a float written into an arrow integer column
to the integer type (`int64[pyarrow]`: `fillna(1.5)` writes 1) and refuses it for `Int64`,
where numpy integers would become floats. Ops writing a non-integral float (fill, clip,
replace, pivot fill value) therefore turn the integer columns they work on into floats of
the same backend first (`ints_to_floats()`, `double[pyarrow]` / `Float64` / `float64`), in
`apply` and in the code alike. Whole numbers keep integer columns as they are.
"""

import ast
from typing import TYPE_CHECKING, Any, Literal
lazy import copy
lazy import math

import pydantic
from pydantic import Field
lazy import pandas as pd

from datacook.engine import categories
from datacook.engine.ops import base, series
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from datacook.engine.frames import Frame


type Scalar = bool | int | float | str


# --- integer columns to floats ---------------------------------------------------------------


def is_fraction(value: object) -> bool:
    """Whether `value` is a float an integer column cannot hold (1.5, NaN, inf; not 2.0)."""
    return isinstance(value, float) and not value.is_integer()


type FloatColumns = list[str] | Literal["all"] | None
"""Integer columns an op turns into floats: these, "all" (every column) or None (none)."""


def ints_to_floats(frame: Frame, columns: FloatColumns) -> Frame:
    """`frame` with its integer columns (of `columns`) as floats of the same backend.

    `* 1.0` keeps the backend: `int64[pyarrow]` -> `double[pyarrow]`, `Int64` -> `Float64`,
    `int64` -> `float64`. The code: `ints_to_floats_code()`.
    """
    if columns is None:
        return frame
    part = frame if columns == "all" else frame[columns]
    return frame.assign(**part.select_dtypes("integer").mul(1.0))


def ints_to_floats_code(var: str, columns: FloatColumns) -> str:
    """Code of `ints_to_floats()` on the variable `var`."""
    if columns is None:
        return var
    part = var if columns == "all" else f"{var}[{base.literal(columns)}]"
    return f'{var}.assign(**{part}.select_dtypes("integer").mul(1.0))'


class _IntsToFloats(ast.NodeTransformer):
    """Replaces `ints_to_floats_code(var, ...)` expressions by `var`."""

    def __init__(self) -> None:
        self.found = False

    def visit_Call(self, node: ast.Call) -> ast.AST:
        var = _ints_to_floats_var(node)
        if var is None:
            return self.generic_visit(node)
        self.found = True
        return ast.Name(var, ast.Load())


def _ints_to_floats_var(node: ast.Call) -> str | None:
    """`var` if `node` is exactly `ints_to_floats_code(var, columns)`."""
    match node:
        case ast.Call(
            func=ast.Attribute(value=ast.Name(id=var), attr="assign"),
            args=[],
            keywords=[ast.keyword(arg=None, value=ast.Call(func=ast.Attribute(value=inner)))],
        ):
            pass
        case _:
            return None
    match inner:
        case ast.Call(func=ast.Attribute(value=ast.Name(id=name))) if name == var:
            columns: FloatColumns = "all"
        case ast.Call(func=ast.Attribute(value=ast.Subscript(value=ast.Name(id=name)) as part)):
            if name != var:
                return None
            try:
                columns = base.literal_value(part.slice)
            except ValueError:
                return None
            if not (isinstance(columns, list) and all(isinstance(c, str) for c in columns)):
                return None
        case _:
            return None
    expected = ast.parse(ints_to_floats_code(var, columns), mode="eval").body
    return var if ast.dump(expected) == ast.dump(node) else None


def without_ints_to_floats(stmt: ast.stmt) -> tuple[ast.stmt, bool]:
    """`stmt` with `ints_to_floats_code(var, ...)` replaced by `var`; whether it had one."""
    transformer = _IntsToFloats()
    plain = transformer.visit(copy.deepcopy(stmt))
    return plain, transformer.found


def match_ints_to_floats(
    op: Any,
    stmt: ast.stmt,
    bound: Mapping[str, Any],
    recognise: Callable[[ast.stmt, Mapping[str, Any]], base.Match | None],
) -> base.Match | None:
    """Recognise the code of an op that may turn integer columns into floats first.

    `recognise` reads the statement without the conversion. If there was one, or the params
    need one, the op must regenerate exactly `stmt` (else: user code, e.g. a plain
    `df.fillna(1.5)`, which truncates on arrow integers).
    """
    plain, found = without_ints_to_floats(stmt)
    match = recognise(plain, bound)
    if match is None:
        return None
    if not found and op.float_columns(match.params) is None:
        return match
    return series.confirm(op, match.params, match.inputs, match.output, stmt)


class Abs(series.SeriesOp):
    id = "abs"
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
        return frame.assign(**cls.call(params, ints_to_floats(frame, floats)[params.columns]))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        floats = cls.float_columns(params)
        if floats is None:
            return super().to_code(params, inputs, output)
        var = inputs[0]
        source = f"{ints_to_floats_code(var, floats)}[{base.literal(params.columns)}]"
        prefix = f"{output} = {var}.assign(**"
        return f"{prefix}{cls.call_code(params, source, len(prefix))})"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        return match_ints_to_floats(cls, stmt, bound, super().from_code)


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
        frame = ints_to_floats_code(inputs[0], cls.float_columns(params))
        call = base.format_call(f"{frame}.replace", [base.literal(old), new_code], {})
        return f"{output} = {call}"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        return match_ints_to_floats(cls, stmt, bound, cls._from_code)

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
