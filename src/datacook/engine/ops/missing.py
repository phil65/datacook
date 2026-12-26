"""Missing value ops.

**Missing values (policy).** Tables use arrow-backed dtypes, where a missing value is a
*null* (`pd.NA`): readers produce nulls, `isna()` / `fillna()` / `dropna()` and every op
here work on nulls. A float `NaN` ("not a number", e.g. from a numpy computation or a
Parquet file written that way) is a *value* in an arrow float column, not a missing one:
"NaN to missing" turns NaNs into nulls. In numpy float columns (after a cast to `"float64"`)
pandas treats NaN as missing, so the ops behave the same there. Ops that write missing
values write `pd.NA`, which keeps the column dtype (`None` would make it `object`).
"""

import ast
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from datacook.engine import categories, frames
from datacook.engine.ops import base, series, values
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from datacook.engine.frames import Frame


type Scalar = bool | int | float | str


def _subset() -> Any:
    return Field(None, title=N_("Columns (empty: all)"), json_schema_extra={"widget": "columns"})


def _columns() -> Any:
    return Field(title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"})


class FillMissing(base.CallOp):
    id = "fill_missing"
    title = _("Fill missing values")
    description = _("Replace missing values with a value (or one value per column).")
    category = categories.NAN
    icon = "mdi.format-color-fill"
    method = "fillna"
    positional = ("value",)

    class Params(base.Params):
        value: Scalar | dict[str, Scalar] = Field(
            title=N_("Value"),
            # empty is no value (not ""): the form asks for one
            json_schema_extra={"widget": "nullable_json"},
        )

    @classmethod
    def float_columns(cls, params: Params) -> values.FloatColumns:
        """A fractional value turns the integer columns it fills into floats."""
        if isinstance(params.value, dict):
            return [c for c, v in params.value.items() if values.is_fraction(v)] or None
        return "all" if values.is_fraction(params.value) else None

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = values.ints_to_floats(inputs[0], cls.float_columns(params))
        return super().apply(params, frame, *inputs[1:])

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        floats = cls.float_columns(params)
        frame = inputs[0] if floats is None else output
        code = super().to_code(params, [frame, *inputs[1:]], output)
        return values.ints_to_floats_code(inputs[0], output, floats, code)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        return values.match_ints_to_floats(cls, stmt, bound, super().from_code)

    @classmethod
    def from_block(cls, stmts: Sequence[ast.stmt], bound: Mapping[str, Any]) -> base.Match | None:
        return values.match_ints_to_floats_block(cls, stmts, bound, super().from_code)


class FillForward(series.SeriesOp):
    id = "ffill"
    title = _("Fill forward")
    description = _("Fill missing values with the last valid value.")
    category = categories.NAN
    icon = "mdi.arrow-down-bold"
    method = "ffill"
    frame_call = True

    class Params(base.Params):
        limit: int | None = Field(None, title=N_("Limit"), ge=1)
        columns: list[str] | None = _subset()


class FillBackward(FillForward):
    id = "bfill"
    title = _("Fill backward")
    description = _("Fill missing values with the next valid value.")
    icon = "mdi.arrow-up-bold"
    method = "bfill"


STATISTICS = ("mean", "median", "min", "max", "mode")


class FillWithStatistic(base.Op):
    """`df.fillna(df[cols].mean())` (one fill value per column).

    Means and medians are fractions: the integer columns become floats first
    (`values.ints_to_floats`). The mode is the first (smallest) mode per column,
    `{c: df[c].mode().get(0) for c in cols}` (None: no value, an empty or all-missing
    column); `df[cols].mode()` would pad every column to the longest list of tied modes
    (rows x columns for a column of unique values).
    """

    id = "fill_statistic"
    column_kinds = ("number",)
    title = _("Fill with mean / median / mode")
    description = _(
        "Fill missing values of each column with a statistic of that column"
        " (mean, median, minimum, maximum or most frequent value)."
    )
    category = categories.NAN
    icon = "mdi.format-color-fill"

    class Params(base.Params):
        columns: list[str] = _columns()
        statistic: Literal["mean", "median", "min", "max", "mode"] = Field(
            "mean", title=N_("Statistic")
        )

    @classmethod
    def float_columns(cls, params: Params) -> values.FloatColumns:
        return params.columns if params.statistic in {"mean", "median"} else None

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        base.check_unique(inputs[0], params.columns)
        for column in params.columns:
            values.check_decimal_mean(inputs[0], column, params.statistic)
            if params.statistic == "median":
                values.check_decimal_median(inputs[0], column)
        floats = cls.float_columns(params)
        frame = values.ints_to_floats(inputs[0], floats)  # the statistic of the floats
        if params.statistic == "mode":
            fill: Any = {c: frame[c].mode().get(0) for c in params.columns}
        else:
            fill = getattr(frame[params.columns], params.statistic)()
        return frame.fillna(fill)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        floats = cls.float_columns(params)
        frame = inputs[0] if floats is None else output
        columns = base.literal(params.columns)
        if params.statistic == "mode":
            c = "col" if frame == "c" else "c"
            fill = f"{{{c}: {frame}[{c}].mode().get(0) for {c} in {columns}}}"
        else:
            fill = f"{frame}[{columns}].{params.statistic}()"
        code = f"{output} = {frame}.fillna({fill})"
        return values.ints_to_floats_code(inputs[0], output, floats, code)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        found = cls._from_code(stmt, bound)
        if found is None:
            return None
        return series.confirm(cls, found.params, found.inputs, found.output, stmt)

    @classmethod
    def from_block(cls, stmts: Sequence[ast.stmt], bound: Mapping[str, Any]) -> base.Match | None:
        return values.match_ints_to_floats_block(cls, stmts, bound, cls._from_code)

    @classmethod
    def _from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        """The params of `out = var.fillna(<statistic>)`; `to_code` confirms the rest."""
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "fillna"
            and isinstance(value.func.value, ast.Name)
            and (frame := value.func.value.id) in bound
            and len(value.args) == 1
            and not value.keywords
        ):
            return None
        found = cls._fill(value.args[0])
        if found is None:
            return None
        try:
            params = cls.Params(columns=found[0], statistic=found[1])  # ty: ignore[invalid-argument-type]
        except ValueError:
            return None
        return base.Match(params, (frame,), output)

    @classmethod
    def _fill(cls, node: ast.expr) -> tuple[Any, str] | None:
        """`(columns, statistic)` of a fill value expression; `to_code` confirms the rest."""
        if isinstance(node, ast.DictComp):
            if len(node.generators) != 1:
                return None
            columns_node, statistic = node.generators[0].iter, "mode"
        else:
            chain = series.unchain(node)
            if chain is None or len(chain[1]) != 2:  # noqa: PLR2004
                return None
            item, call = chain[1]
            if item.kind != "item" or item.key is None or call.name not in STATISTICS:
                return None
            columns_node, statistic = item.key, call.name
        try:
            return base.literal_value(columns_node), statistic
        except ValueError:
            return None


class Interpolate(series.SeriesOp):
    id = "interpolate"
    column_kinds = ("number",)
    title = _("Interpolate missing values")
    description = _(
        "Fill missing numbers linearly between the neighbouring valid values"
        " (integer columns become floats)."
    )
    category = categories.NAN
    icon = "mdi.chart-bell-curve-cumulative"
    method = "interpolate"
    frame_call = True

    class Params(base.Params):
        columns: list[str] = _columns()
        limit: int | None = Field(None, title=N_("Limit"), ge=1)
        limit_direction: Literal["forward", "backward", "both"] = Field(
            "forward", title=N_("Direction")
        )
        limit_area: Literal["inside", "outside"] | None = Field(None, title=N_("Area"))


class DropMissing(base.CallOp):
    id = "drop_missing"
    title = _("Drop rows with missing values")
    description = _("Remove rows that contain missing values.")
    category = categories.NAN
    icon = "mdi.table-row-remove"
    method = "dropna"

    class Params(base.Params):
        how: Literal["any", "all"] = Field("any", title=N_("Drop if"))
        subset: list[str] | None = Field(
            None, title=N_("Columns"), json_schema_extra={"widget": "columns"}
        )
        ignore_index: bool = Field(False, title=N_("Reset index"))

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> pd.Series | None:
        """The rows `dropna` keeps (`notna` over the subset, all / any); None: pandas does it."""
        subset = params.subset
        if frame.columns.has_duplicates or (
            subset is not None and not set(subset) <= set(frame.columns)
        ):
            return None  # pandas' own label handling / KeyError
        part = frame if subset is None else frame[subset]
        valid = part.notna()
        return valid.all(axis=1) if params.how == "any" else valid.any(axis=1)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        """`df.dropna(...)`; a large frame's rows are selected in parallel."""
        frame = inputs[0]
        mask = cls._mask(params, frame)
        result = None if mask is None else frames.mask_rows(frame, mask)
        if result is None:
            return super().apply(params, *inputs)
        if params.ignore_index:
            result.index = range(len(result))
        return result

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        frame = inputs[0]
        mask = cls._mask(params, frame)
        result = None if mask is None else frames.mask_head(frame, mask, n)
        if result is not None and params.ignore_index:
            result.index = range(len(result))
        return result


class DropMissingColumns(base.CallOp):
    id = "drop_missing_columns"
    title = _("Drop columns with missing values")
    description = _("Remove columns that contain missing values (any or only missing values).")
    category = categories.NAN
    icon = "mdi.table-column-remove"
    method = "dropna"
    fixed = MappingProxyType({"axis": "columns"})
    always = ("how",)  # pandas' default is "any"

    class Params(base.Params):
        how: Literal["any", "all"] = Field("all", title=N_("Drop if"))

    @classmethod
    def params_from_call(cls, args: list[Any], kwargs: dict[str, Any]) -> base.Params | None:
        """A call without `how` drops columns with any missing value, as pandas does."""
        return super().params_from_call(args, {"how": "any", **kwargs})


class IsMissing(base.CallOp):
    id = "isna"
    title = _("Missing value mask")
    description = _("Replace every value with True if it is missing, else False.")
    category = categories.NAN
    icon = "mdi.checkbox-blank-off-outline"
    method = "isna"


def _any_missing(params: Any, frame: str) -> str:
    part = frame if params.columns is None else f"{frame}[{base.literal(params.columns)}]"
    return f"{part}.isna().{params.how}(axis=1)"


class FilterMissing(base.Op):
    id = "filter_missing"
    title = _("Rows with missing values")
    description = _("Keep only the rows that have missing values (to inspect them).")
    category = categories.NAN
    icon = "mdi.filter-variant-remove"

    class Params(base.Params):
        how: Literal["any", "all"] = Field("any", title=N_("Keep if"))
        columns: list[str] | None = _subset()

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> pd.Series:
        part = frame if params.columns is None else frame[params.columns]
        return getattr(part.isna(), params.how)(axis=1)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        mask = cls._mask(params, frame)
        result = frames.mask_rows(frame, mask)
        return frame[mask] if result is None else result

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        frame = inputs[0]
        return frames.mask_head(frame, cls._mask(params, frame), n)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        return f"{output} = {inputs[0]}[{_any_missing(params, inputs[0])}]"

    @classmethod
    def from_code(  # noqa: PLR0911
        cls, stmt: ast.stmt, bound: Mapping[str, Any]
    ) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and (frame := value.value.id) in bound
        ):
            return None
        mask = ast.unparse(value.slice)
        for how in ("any", "all"):
            if mask == f"{frame}.isna().{how}(axis=1)":
                return base.Match(cls.Params(how=how), (frame,), output)
            prefix, suffix = f"{frame}[", f"].isna().{how}(axis=1)"
            if mask.startswith(prefix) and mask.endswith(suffix):
                try:
                    columns = ast.literal_eval(mask[len(prefix) : -len(suffix)])
                except ValueError, SyntaxError:
                    return None
                if not isinstance(columns, list):
                    return None
                return base.Match(cls.Params(how=how, columns=columns), (frame,), output)
        return None


def _is_nan(frame: Frame) -> Frame:
    return frame != frame  # noqa: PLR0124


NAN_DTYPES = ["inexact", "object"]
"""`select_dtypes` of the columns that can hold NaN as a value (float, complex, object; not
`str`, where NaN is the missing value and `object` would include it). In the others
`d != d` is never True."""
NAN_LOOP = f"""for i, column in {values.NUMBERED.format(var="{out}")}.select_dtypes(
    {base.literal(NAN_DTYPES)}, exclude="str"
).items():
    {{out}}.isetitem(i, column.mask(column != column))"""
NAN_LOOP_BY_NAME = f"""for name, column in {{out}}.select_dtypes(
    {base.literal(NAN_DTYPES)}, exclude="str"
).items():
    {{out}}[name] = column.mask(column != column)"""
"""What older versions wrote (the same, but wrong with repeated names); still recognised."""


class NanToMissing(base.Op):
    """`df.mask(lambda d: d != d)`: NaN is the only value not equal to itself.

    Nulls compare as null (not True), so they stay. Without columns: the columns that can
    hold NaN (`NAN_DTYPES`), one by one (`d != d` on text columns is the expensive part).
    """

    id = "nan_to_missing"
    column_kinds = ("number",)
    title = _("NaN to missing")
    description = _(
        "Turn NaN ('not a number') values of float columns into missing values, so missing"
        " value ops see them."
    )
    category = categories.NAN
    icon = "mdi.help-circle-outline"

    class Params(base.Params):
        columns: list[str] | None = _subset()

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        if params.columns is None:
            columns = values.numbered(frame).select_dtypes(NAN_DTYPES, exclude="str")
            masked = {i: column.mask(column != column) for i, column in columns.items()}  # noqa: PLR0124
            return values.set_by_position(frame, masked)
        return base.assign_columns(frame, frame[params.columns].mask(_is_nan))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        if params.columns is None:  # a loop: any column may be named "self", or two alike
            loop = NAN_LOOP.format(out=output)
            return f"{output} = {frame}.copy(deep=False)\n{loop}"
        part = f"{frame}[{base.literal(params.columns)}].mask(lambda d: d != d)"
        if base.SELF in params.columns:
            return base.assign_frame_block(frame, output, params.columns, part)
        return f"{output} = {frame}.assign(**{part})"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        text = ast.unparse(value)
        for frame in bound:
            if text == f"{frame}.mask(lambda d: d != d)":  # the same result
                return base.Match(cls.Params(), (frame,), output)
            prefix, suffix = f"{frame}.assign(**{frame}[", "].mask(lambda d: d != d))"
            if text.startswith(prefix) and text.endswith(suffix):
                try:
                    columns = ast.literal_eval(text[len(prefix) : -len(suffix)])
                except ValueError, SyntaxError:
                    return None
                if not isinstance(columns, list):
                    return None
                return base.Match(cls.Params(columns=columns), (frame,), output)
        return None

    @classmethod
    def from_block(cls, stmts: Sequence[ast.stmt], bound: Mapping[str, Any]) -> base.Match | None:
        found = super().from_block(stmts, bound)
        if found is not None:
            return found
        copy = base.assignment(stmts[0]) if len(stmts) == 2 else None  # noqa: PLR2004
        match copy:
            case (output, ast.Call(func=ast.Attribute(value=ast.Name(id=frame)))) if frame in bound:
                pass
            case _:
                return None
        old, new = NAN_LOOP_BY_NAME.format(out=output), NAN_LOOP.format(out=output)
        stmts = values.renew_loop(stmts, old, new)
        if not base.same_block(stmts, cls.to_code(cls.Params(), [frame], output)):
            return None
        return base.Match(cls.Params(), (frame,), output)
