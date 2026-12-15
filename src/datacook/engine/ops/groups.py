"""Group ops: work with whole groups of rows (the Groups dock, O4).

Unlike "Group and aggregate" (`combine.GroupByAggregate`: one row per group), these keep the
rows of the groups:

- `GetGroups`: keep (or drop) the rows of the groups with the given key values,
  `df[pd.MultiIndex.from_frame(df[["k", "s"]]).isin([(1, "a"), (2, "b")])]`;
- `FilterGroups`: keep whole groups whose aggregate (the size, the mean of a column, the range
  of a time column = its duration, ...) compares with a value,
  `df[df.groupby(["k"])["x"].transform("mean") > 2.0]`;
- `GroupTransform`: a value per group (mean, sum, ...) or within the group (rank, cumulative
  sum, difference to the previous row, ...) in new columns,
  `df.assign(x_mean=df.groupby(["k"])["x"].transform("mean"))`.

Group keys (`GroupKeys`: filter and transform): key columns and / or a time column with a
time window, like `resample` (`pd.Grouper`):
`df.groupby(["sensor", pd.Grouper(key="time", freq="1D")])`. Rows with a missing key belong
to no group (pandas' `dropna=True`): a transform gives them a missing value, a filter drops
them. Everything is vectorised pandas (no Python loop over groups or rows).

`summarize()` is the group table of the Groups dock (keys, size, start / end / duration of a
time column, statistics of a column), `window_bounds()` the time range of a time window.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Self
lazy import ast

from pydantic import Field, field_validator, model_validator
lazy import pandas as pd

from datacook.engine import categories, frames
from datacook.engine.ops import base, rows, scalars, series
from datacook.engine.ops.timeseries import FREQ_DESCRIPTION
from datacook.engine.timecol import TIME_COLUMN
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from datacook.engine.frames import Frame


MAX_GROUPS = 10_000
"""Groups `summarize()` lists at most (the dock says how many there are)."""

AGGREGATES: Mapping[str, str] = MappingProxyType({
    "size": N_("number of rows"),
    "count": N_("count (values that are not missing)"),
    "nunique": N_("number of distinct values"),
    "sum": N_("sum"),
    "mean": N_("mean"),
    "median": N_("median"),
    "min": N_("minimum"),
    "max": N_("maximum"),
    "std": N_("standard deviation"),
    "first": N_("first value"),
    "last": N_("last value"),
    "range": N_("range (maximum - minimum; the duration of a time column)"),
})
"""A value per group: `transform(<name>)`; "range" = `transform("max") - transform("min")`."""

WITHIN: Mapping[str, str] = MappingProxyType({
    "share": N_("share of the group's sum"),
    "zscore": N_("z-score within the group"),
    "rank": N_("rank within the group"),
    "cumsum": N_("cumulative sum"),
    "cummin": N_("cumulative minimum"),
    "cummax": N_("cumulative maximum"),
    "cumcount": N_("row number in the group (from 0)"),
    "diff": N_("difference to an earlier row"),
    "shift": N_("value of an earlier row"),
    "pct_change": N_("relative change from an earlier row"),
})
"""A value per row, computed within its group."""

type Aggregate = Literal[
    "size",
    "count",
    "nunique",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "std",
    "first",
    "last",
    "range",
]
type TransformFunc = Literal[
    "mean",
    "sum",
    "median",
    "min",
    "max",
    "std",
    "count",
    "size",
    "nunique",
    "first",
    "last",
    "range",
    "share",
    "zscore",
    "rank",
    "cumsum",
    "cummin",
    "cummax",
    "cumcount",
    "diff",
    "shift",
    "pct_change",
]
METHODS = frozenset({
    "rank",
    "cumsum",
    "cummin",
    "cummax",
    "cumcount",
    "diff",
    "shift",
    "pct_change",
})
"""Group methods called directly (`g.cumsum()`), not through `transform`."""
PERIOD_FUNCS = ("diff", "shift", "pct_change")
"""Functions with a `periods` argument."""


# --- group keys --------------------------------------------------------------------------


class GroupKeys(base.Params):
    """Key columns and / or a time column with a time window (`pd.Grouper`)."""

    by: list[str] | None = Field(
        None, title=N_("Group by"), json_schema_extra={"widget": "columns"}
    )
    time_column: str | None = Field(
        None,
        title=N_("Time column"),
        description=N_("With a time window: one group per window (e.g. per day), like Resample."),
        json_schema_extra=TIME_COLUMN,
    )
    freq: str | None = Field(None, title=N_("Time window"), description=FREQ_DESCRIPTION)

    @field_validator("by")
    @classmethod
    def _no_empty_keys(cls, by: list[str] | None) -> list[str] | None:
        return by or None

    @field_validator("freq")
    @classmethod
    def _known_window(cls, freq: str | None) -> str | None:
        if freq is None or not freq.strip():
            return None
        try:
            pd.tseries.frequencies.to_offset(freq)
        except ValueError as e:
            message = _("Not a time window: {freq} (e.g. 10s, 1min, 1h, 1D, 1W, 1MS)")
            raise ValueError(str(message).format(freq=freq)) from e
        return freq

    @model_validator(mode="after")
    def _some_keys(self) -> Self:
        if (self.time_column is None) != (self.freq is None):
            raise ValueError(str(_("A time column needs a time window and the other way round.")))
        if not self.by and self.time_column is None:
            raise ValueError(str(_("Choose key columns or a time column with a time window.")))
        if self.time_column is not None and self.time_column in (self.by or ()):
            raise ValueError(str(_("The time column cannot also be a key column.")))
        return self

    def key_columns(self) -> list[str]:
        """The columns the keys read (the time column last)."""
        return [*(self.by or ()), *([self.time_column] if self.time_column else [])]


def group_keys(keys: GroupKeys) -> list[Any]:
    """The `groupby` keys: column names, then a `pd.Grouper` for the time window."""
    found: list[Any] = list(keys.by or ())
    if keys.time_column is not None:
        found.append(pd.Grouper(key=keys.time_column, freq=keys.freq))
    return found


def keys_code(keys: GroupKeys) -> str:
    """`["k", pd.Grouper(key="t", freq="1D")]`."""
    parts = [base.literal(c) for c in keys.by or ()]
    if keys.time_column is not None:
        parts.append(
            base.format_call("pd.Grouper", [], {"key": keys.time_column, "freq": keys.freq})
        )
    return f"[{', '.join(parts)}]"


def grouped(frame: Frame, keys: GroupKeys) -> Any:
    """`frame.groupby(<keys>)` after checking that the key columns exist."""
    check_columns(frame, keys.key_columns())
    return frame.groupby(group_keys(keys))


def check_columns(frame: Frame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise base.OpError(f"unknown columns: {missing}")


def _keys_from(node: ast.expr) -> dict[str, Any] | None:
    """The `GroupKeys` fields of a `keys_code()` list; None if it is not one."""
    if not isinstance(node, ast.List):
        return None
    by: list[str] = []
    time: dict[str, Any] = {}
    for position, item in enumerate(node.elts):
        if time:
            return None  # the window is the last key
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            by.append(item.value)
            continue
        if not (
            isinstance(item, ast.Call)
            and base.dotted_name(item.func) == "pd.Grouper"
            and not item.args
            and position == len(node.elts) - 1
        ):
            return None
        try:
            options = {kw.arg: base.literal_value(kw.value) for kw in item.keywords}
        except ValueError:
            return None
        if set(options) != {"key", "freq"}:
            return None
        time = {"time_column": options["key"], "freq": options["freq"]}
    return {"by": by or None, **time}


def _groupby_call(node: ast.AST, var: str) -> ast.Call | None:
    """The first `var.groupby([...])` call in `node`."""
    for item in ast.walk(node):
        if (
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Attribute)
            and item.func.attr == "groupby"
            and isinstance(item.func.value, ast.Name)
            and item.func.value.id == var
            and len(item.args) == 1
            and not item.keywords
        ):
            return item
    return None


def _grouped_column(node: ast.AST, call: ast.Call) -> str | None:
    """`"x"` of `<call>["x"]` somewhere in `node`."""
    for item in ast.walk(node):
        if (
            isinstance(item, ast.Subscript)
            and item.value is call
            and isinstance(item.slice, ast.Constant)
            and isinstance(item.slice.value, str)
        ):
            return item.slice.value
    return None


def _found_keys(node: ast.AST, var: str) -> tuple[dict[str, Any], str | None] | None:
    """`(key fields, grouped column)` of the first `var.groupby([...])[...]` in `node`."""
    call = _groupby_call(node, var)
    if call is None:
        return None
    keys = _keys_from(call.args[0])
    if keys is None:
        return None
    return keys, _grouped_column(node, call)


def _periods(node: ast.AST) -> int:
    """The literal `periods` of the first `diff` / `shift` / `pct_change` call (default 1)."""
    for item in ast.walk(node):
        if (
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Attribute)
            and item.func.attr in PERIOD_FUNCS
            and len(item.args) == 1
            and isinstance(arg := item.args[0], ast.Constant)
            and type(arg.value) is int
        ):
            return arg.value
    return 1


def _same_expr(node: ast.expr, code: str) -> bool:
    try:
        return ast.dump(ast.parse(code, mode="eval").body) == ast.dump(node)
    except SyntaxError:
        return False


def _frame_mask(value: ast.expr, bound: Mapping[str, Any]) -> tuple[str, ast.expr] | None:
    """`(frame, mask)` of `frame[mask]` on a bound frame variable."""
    if not (
        isinstance(value, ast.Subscript)
        and isinstance(value.value, ast.Name)
        and value.value.id in bound
    ):
        return None
    return value.value.id, value.slice


def _mask_statement(output: str, var: str, parts: Sequence[str]) -> str:
    """`out = df[<parts joined>]`; one part per line if that is too long."""
    line = f"{output} = {var}[{' '.join(parts)}]"
    if len(line) <= base.LINE_LENGTH:
        return line
    inner = "\n    ".join(parts)
    return f"{output} = {var}[\n    {inner}\n]"


# --- aggregates and transforms (shared by filter and transform) -------------------------


def _aggregate_code(func: str, grouped_code: str, column_code: str) -> str:
    """Code of a per-row value of `func` on a grouped column (`df.groupby(...)["x"]`)."""
    match func:
        case "range":
            return f'{grouped_code}.transform("max") - {grouped_code}.transform("min")'
        case "share":
            return f'{column_code} / {grouped_code}.transform("sum")'
        case "zscore":
            return (
                f'({column_code} - {grouped_code}.transform("mean"))'
                f' / {grouped_code}.transform("std")'
            )
        case _:
            return f"{grouped_code}.transform({base.literal(func)})"


def _aggregate(func: str, grouped_column: Any, column: Any) -> Any:
    """What `_aggregate_code()` computes, on a `SeriesGroupBy` and its column."""
    match func:
        case "range":
            return grouped_column.transform("max") - grouped_column.transform("min")
        case "share":
            return column / grouped_column.transform("sum")
        case "zscore":
            return (column - grouped_column.transform("mean")) / grouped_column.transform("std")
        case _:
            return grouped_column.transform(func)


# --- get groups -------------------------------------------------------------------------


class GetGroups(base.Op):
    """`df[pd.MultiIndex.from_frame(df[["k", "s"]]).isin([(1, "a"), (2, "b")])]`.

    The rows keep their order. Key values are typed per key column (`key_types`, see
    `ops.scalars`): a group of a date column is `(datetime.date(2024, 3, 1),)`.
    """

    id = "get_groups"
    title = _("Keep groups")
    description = _(
        "Keep the rows of the groups with the given key values (or drop those groups): "
        "one or several groups of the key columns as a table."
    )
    category = categories.GROUPS
    icon = "mdi.group"
    column_menu = False

    class Params(base.Params):
        by: list[str] = Field(
            title=N_("Group by"), min_length=1, json_schema_extra={"widget": "columns"}
        )
        keys: list[list[scalars.Scalar]] = Field(
            title=N_("Groups"),
            min_length=1,
            description=N_("The key values of each group: one value per key column."),
        )
        key_types: list[scalars.ValueType] | None = Field(
            None,
            title=N_("Types of the key values"),
            description=N_(
                "One per key column (value, timestamp, date, time, timedelta); empty: as written."
            ),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        invert: bool = Field(False, title=N_("Drop these groups (keep the others)"))

        @model_validator(mode="before")
        @classmethod
        def _normalize(cls, data: Any) -> Any:
            """Typed key values in their canonical text (the code reads back the same)."""
            if not isinstance(data, dict) or not data.get("key_types"):
                return data
            types = data["key_types"]
            keys = data.get("keys")
            if not isinstance(types, list) or not isinstance(keys, list):
                return data
            if all(t == "value" for t in types):
                return {**data, "key_types": None}
            normalized = []
            for key in keys:
                if not isinstance(key, (list, tuple)) or len(key) != len(types):
                    return data  # the length check below says it
                normalized.append([scalars.normalize(v, t) for v, t in zip(key, types)])
            return {**data, "keys": normalized}

        @model_validator(mode="after")
        def _lengths(self) -> Self:
            n = len(self.by)
            if any(len(key) != n for key in self.keys):
                message = _("Each group needs one value per key column ({n}).")
                raise ValueError(str(message).format(n=n))
            if self.key_types is not None and len(self.key_types) != n:
                message = _("Give one type per key column ({n}).")
                raise ValueError(str(message).format(n=n))
            return self

    @classmethod
    def _types(cls, params: Params) -> list[scalars.ValueType]:
        return list(params.key_types or ["value"] * len(params.by))

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        extra = {line for t in cls._types(params) for line in scalars.imports(t)}
        return (*cls.imports, *sorted(extra))

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> Any:
        check_columns(frame, params.by)
        types = cls._types(params)
        keys = [
            tuple(scalars.python_value(v, t) for v, t in zip(key, types)) for key in params.keys
        ]
        mask = pd.MultiIndex.from_frame(frame[params.by]).isin(keys)
        return pd.Series(~mask if params.invert else mask, index=frame.index)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        return rows.filtered(frame, cls._mask(params, frame))

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        frame = inputs[0]
        return frames.mask_head(frame, cls._mask(params, frame), n)

    @classmethod
    def _key_code(cls, key: Sequence[scalars.Scalar], types: Sequence[scalars.ValueType]) -> str:
        values = [scalars.code(v, t) for v, t in zip(key, types)]
        return f"({values[0]},)" if len(values) == 1 else f"({', '.join(values)})"

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        var = inputs[0]
        types = cls._types(params)
        index = f"pd.MultiIndex.from_frame({var}[{base.literal(params.by)}])"
        tuples = [cls._key_code(key, types) for key in params.keys]
        invert = "~" if params.invert else ""
        mask = f"{invert}{index}.isin([{', '.join(tuples)}])"
        line = f"{output} = {var}[{mask}]"
        if len(line) <= base.LINE_LENGTH:
            return line
        inner = "".join(f"        {t},\n" for t in tuples)
        return f"{output} = {var}[\n    {invert}{index}.isin([\n{inner}    ])\n]"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        found = _frame_mask(value, bound)
        if found is None:
            return None
        var, mask = found
        invert = isinstance(mask, ast.UnaryOp) and isinstance(mask.op, ast.Invert)
        if isinstance(mask, ast.UnaryOp):
            if not invert:
                return None
            mask = mask.operand
        if not (
            isinstance(mask, ast.Call)
            and isinstance(mask.func, ast.Attribute)
            and mask.func.attr == "isin"
            and len(mask.args) == 1
            and not mask.keywords
            and isinstance(items := mask.args[0], ast.List)
            and isinstance(index := mask.func.value, ast.Call)
            and base.dotted_name(index.func) == "pd.MultiIndex.from_frame"
            and len(index.args) == 1
            and not index.keywords
            and isinstance(columns := index.args[0], ast.Subscript)
            and isinstance(columns.value, ast.Name)
            and columns.value.id == var
        ):
            return None
        try:
            by = base.literal_value(columns.slice)
            keys: list[list[scalars.Scalar]] = []
            types: list[set[scalars.ValueType]] = []
            for item in items.elts:
                if not isinstance(item, ast.Tuple):
                    return None
                typed = [scalars.from_node(e) for e in item.elts]
                keys.append([v for v, _t in typed])
                if not types:
                    types = [set() for _ in typed]
                if len(typed) != len(types):
                    return None
                for kinds, (_v, t) in zip(types, typed):
                    kinds.add(t)
        except ValueError:
            return None
        if not isinstance(by, list) or any(len(kinds) != 1 for kinds in types):
            return None
        key_types = [kinds.pop() for kinds in types]
        params = cls.Params(
            by=by,
            keys=keys,
            key_types=None if all(t == "value" for t in key_types) else key_types,
            invert=invert,
        )
        return series.confirm(cls, params, [var], output, stmt)


# --- filter groups ------------------------------------------------------------------------


class FilterGroups(base.Op):
    """`df[df.groupby(["k"])["x"].transform("mean") > 2.0]`: whole groups by an aggregate.

    The size needs no column: `df.groupby(["k"]).transform("size")`. The range of a time
    column is its duration (compare with a duration, e.g. `pd.Timedelta("0 days 01:00:00")`).
    """

    id = "filter_groups"
    title = _("Filter groups")
    description = _(
        "Keep whole groups whose size, or an aggregate of a column (mean, sum, range / "
        "duration, ...), compares with a value; e.g. groups with more than 10 rows."
    )
    category = categories.GROUPS
    icon = "mdi.filter-variant"
    column_menu = False

    class Params(GroupKeys, rows.TypedValues):
        func: Aggregate = Field(
            "size", title=N_("Aggregate"), json_schema_extra={"mapping": dict(AGGREGATES)}
        )
        column: str | None = Field(
            None,
            title=N_("Of column"),
            json_schema_extra={
                "widget": "column",
                "when": {"func": [f for f in AGGREGATES if f != "size"]},
            },
        )
        comparison: rows.Comparison = Field(
            ">", title=N_("Comparison"), json_schema_extra={"mapping": dict(rows.COMPARISON_SIGNS)}
        )
        value: scalars.Scalar = Field(title=N_("Value"))
        value_type: scalars.ValueType = scalars.value_type_field()

        @model_validator(mode="before")
        @classmethod
        def _size_has_no_column(cls, data: Any) -> Any:
            if isinstance(data, dict) and data.get("func", "size") == "size" and data.get("column"):
                return {**data, "column": None}
            return data

        @model_validator(mode="after")
        def _column_given(self) -> Self:
            if self.func != "size" and self.column is None:
                raise ValueError(str(_("Choose the column to aggregate.")))
            return self

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        return (*cls.imports, *scalars.imports(params.value_type))

    @classmethod
    def _aggregate_parts(cls, params: Params, var: str) -> list[str]:
        """The aggregate's code, split where a long line wraps."""
        group = f"{var}.groupby({keys_code(params)})"
        if params.column is None:
            return [f'{group}.transform("size")']
        grouped_code = f"{group}[{base.literal(params.column)}]"
        if params.func == "range":
            return [f'{grouped_code}.transform("max")', f'- {grouped_code}.transform("min")']
        return [f"{grouped_code}.transform({base.literal(params.func)})"]

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> Any:
        group = grouped(frame, params)
        if params.column is None:
            values = group.transform("size")
        else:
            check_columns(frame, [params.column])
            values = _aggregate(params.func, group[params.column], frame[params.column])
        value = scalars.python_value(params.value, params.value_type)
        return rows.COMPARISONS[params.comparison](values, value)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        return rows.filtered(frame, cls._mask(params, frame))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        var = inputs[0]
        value = scalars.code(params.value, params.value_type)
        parts = [*cls._aggregate_parts(params, var), f"{params.comparison} {value}"]
        return _mask_statement(output, var, parts)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        found = _frame_mask(value, bound)
        if found is None:
            return None
        var, mask = found
        if not (
            isinstance(mask, ast.Compare)
            and len(mask.ops) == 1
            and type(mask.ops[0]) in rows.AST_COMPARISONS
        ):
            return None
        keys = _found_keys(mask.left, var)
        if keys is None:
            return None
        fields, column = keys
        try:
            typed, value_type = scalars.from_node(mask.comparators[0])
        except ValueError:
            return None
        common = {
            **fields,
            "column": column,
            "comparison": rows.AST_COMPARISONS[type(mask.ops[0])],
            "value": typed,
            "value_type": value_type,
        }
        funcs = ["size"] if column is None else [f for f in AGGREGATES if f != "size"]
        for func in funcs:
            try:
                params = cls.Params.model_validate({**common, "func": func})
            except ValueError:
                return None
            if _same_expr(mask.left, " ".join(cls._aggregate_parts(params, var))):
                return series.confirm(cls, params, [var], output, stmt)
        return None


# --- group transform ----------------------------------------------------------------------


class GroupTransform(base.Op):
    """`df.assign(x_mean=df.groupby(["k"])["x"].transform("mean"))`: values per group.

    One new column `<column><suffix>` per selected column (suffix default `_<function>`).
    Within-group functions follow the row order (sort by the time column first).
    """

    id = "group_transform"
    title = _("Calculate per group")
    description = _(
        "For each row a value of its group (mean, sum, range, ...) or within its group "
        "(share, z-score, rank, cumulative sum, difference to the previous row, ...), "
        "in new columns."
    )
    category = categories.GROUPS
    icon = "mdi.group"

    class Params(GroupKeys):
        columns: list[str] = Field(
            title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"}
        )
        func: TransformFunc = Field(
            "mean",
            title=N_("Function"),
            json_schema_extra={"mapping": {**AGGREGATES, **WITHIN}},
        )
        periods: int = Field(
            1,
            title=N_("Rows back"),
            description=N_("How many rows back (negative: ahead)."),
            json_schema_extra={"when": {"func": list(PERIOD_FUNCS)}},
        )
        suffix: str = Field(
            "",
            title=N_("Suffix for new columns"),
            description=N_("Empty: _<function>, e.g. price_mean."),
        )

        @model_validator(mode="before")
        @classmethod
        def _canonical(cls, data: Any) -> Any:
            """The default suffix as "", and periods 1 where the function has none."""
            if not isinstance(data, dict):
                return data
            func = data.get("func", "mean")
            if data.get("suffix") == f"_{func}":
                data = {**data, "suffix": ""}
            if func not in PERIOD_FUNCS and "periods" in data:
                data = {**data, "periods": 1}
            return data

    @classmethod
    def results(cls, params: Params) -> dict[str, str]:
        """Result column per selected column."""
        suffix = params.suffix or f"_{params.func}"
        return {c: f"{c}{suffix}" for c in params.columns}

    @classmethod
    def _expr(cls, params: Params, var: str, column: str) -> str:
        grouped_code = f"{var}.groupby({keys_code(params)})[{base.literal(column)}]"
        if params.func in METHODS:
            args = str(params.periods) if params.periods != 1 else ""
            return f"{grouped_code}.{params.func}({args})"
        return _aggregate_code(params.func, grouped_code, series.column_code(var, column))

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        check_columns(frame, params.columns)
        group = grouped(frame, params)
        values = {}
        for column, name in cls.results(params).items():
            grouped_column = group[column]
            if params.func in METHODS:
                method = getattr(grouped_column, params.func)
                values[name] = method(params.periods) if params.func in PERIOD_FUNCS else method()
            else:
                values[name] = _aggregate(params.func, grouped_column, frame[column])
        return base.assign_columns(frame, values)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        var = inputs[0]
        values = {
            name: cls._expr(params, var, column) for column, name in cls.results(params).items()
        }
        return series.assign_code(var, output, values)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        found = series.assigned(stmt, bound)
        if found is None:
            return None
        output, var, pairs = found
        name, node = pairs[0]
        keys = _found_keys(node, var)
        if keys is None:
            return None
        fields, column = keys
        if column is None or not name.startswith(column):
            return None
        suffix = name[len(column) :]
        columns = []
        for other, _node in pairs:
            if not other.endswith(suffix) or not other.removesuffix(suffix):
                return None
            columns.append(other.removesuffix(suffix))
        periods = _periods(node)
        for func in [*AGGREGATES, *WITHIN]:
            try:
                params = cls.Params.model_validate({
                    **fields,
                    "columns": columns,
                    "func": func,
                    "periods": periods,
                    "suffix": suffix,
                })
            except ValueError:
                return None
            if _same_expr(node, cls._expr(params, var, column)):
                return series.confirm(cls, params, [var], output, stmt)
        return None


# --- the group table (Groups dock) ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GroupTable:
    """The groups of a frame: one row per group (at most `MAX_GROUPS`)."""

    frame: Frame
    """The key columns first (`n_keys`), then `size`, [`start`, `end`, `duration`], [the
    statistics]. Column names may repeat (a key column named "size")."""
    n_keys: int
    groups: int
    """How many groups there are (non-empty ones; `frame` may list fewer)."""
    rows: int
    """Rows in some group (rows with a missing key are in none)."""
    stats_column: str | None = None
    stats: tuple[str, ...] = ()
    """The statistics of `stats_column`: the last columns of `frame`."""

    @property
    def truncated(self) -> bool:
        return len(self.frame) < self.groups


def statistics_for(dtype: str) -> tuple[str, ...]:
    """The statistics `summarize()` computes for a column of this dtype (name)."""
    match frames.kind_of_dtype(dtype):
        case "number":
            return ("count", "mean", "std", "min", "max", "sum")
        case "bool":
            return ("count", "sum", "mean")
        case "datetime" | "timedelta":
            return ("count", "min", "max")
        case _:
            return ("count", "nunique")


def summarize(
    frame: Frame,
    keys: GroupKeys,
    *,
    span_column: str | None = None,
    stats_column: str | None = None,
    limit: int = MAX_GROUPS,
) -> GroupTable:
    """The group table of `frame` (at most `limit` groups).

    Keys, size, first / last value of `span_column` and their difference (start, end,
    duration of a time column) and statistics of `stats_column`.

    Groups in key order; empty time windows are left out. Vectorised (one `groupby`).
    """
    check_columns(frame, [*keys.key_columns(), *filter(None, (span_column, stats_column))])
    group = frame.groupby(group_keys(keys), sort=True, observed=True)
    sizes = group.size()
    sizes = sizes[sizes > 0]
    parts = [sizes.rename("size")]
    if span_column is not None:
        span = group[span_column].agg(["min", "max"]).reindex(sizes.index)
        parts += [
            span["min"].rename("start"),
            span["max"].rename("end"),
            (span["max"] - span["min"]).rename("duration"),
        ]
    stats: tuple[str, ...] = ()
    if stats_column is not None:
        stats = statistics_for(str(frame[stats_column].dtype))
        parts.append(group[stats_column].agg(list(stats)).reindex(sizes.index))
    table = pd.concat(parts, axis=1).iloc[:limit]
    key_frame = table.index.to_frame(index=False)
    out = pd.concat([key_frame, table.reset_index(drop=True)], axis=1)
    return GroupTable(out, key_frame.shape[1], len(sizes), int(sizes.sum()), stats_column, stats)


def window_bounds(label: Any, freq: str) -> tuple[Any, Any, rows.Inclusive]:
    """`(start, end, inclusive)` of the time window `label` of `pd.Grouper(freq=freq)`.

    Left-labelled windows (the default of most frequencies) are `[label, label + freq)`,
    right-labelled ones (week, month / quarter / year end) `(label - freq, label]`.
    """
    grouper = pd.Grouper(freq=freq)
    offset = pd.tseries.frequencies.to_offset(freq)
    if getattr(grouper, "label", "left") == "right":
        return label - offset, label, "right"
    return label, label + offset, "left"
