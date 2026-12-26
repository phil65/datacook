"""Group ops: work with whole groups of rows (the Groups dock, O4).

Unlike "Group and aggregate" (`combine.GroupByAggregate`: one row per group), these keep the
rows of the groups:

- `GetGroups`: keep (or drop) the rows of the groups with the given key values,
  `df[pd.MultiIndex.from_frame(df[["k", "s"]]).isin([(1, "a"), (2, "b")])]`;
- `FilterGroups`: keep whole groups whose aggregate (the size, the mean of a column, the range
  of a time column = its duration, ...) compares with a value,
  `df[df.groupby(["k"])["x"].transform("mean") > 2.0]`;
- `FilterGroupsByExpression`: keep whole groups for which a condition on their aggregates
  holds (`size > 10 and x_mean < 3`), each aggregate a `transform`, evaluated row-wise:
  `df[df.groupby(["k"]).ngroup().notna() & df[[]].assign(size=..., x_mean=...).eval("...")]`;
- `GroupTransform`: a value per group (mean, sum, ...) or within the group (rank, cumulative
  sum, difference to the previous row, ...) in new columns,
  `df.assign(x_mean=df.groupby(["k"])["x"].transform("mean"))`;
- `GroupCorrelation`: a correlation or covariance matrix per group (a new table),
  `df.groupby(["k"])[["x", "y"]].corr(numeric_only=True).reset_index(names=["k", "column"])`.

Group keys (`GroupKeys`: filter and transform): key columns and / or a time column with a
time window, like `resample` (`pd.Grouper`):
`df.groupby(["sensor", pd.Grouper(key="time", freq="1D")])`. Rows with a missing key belong
to no group (pandas' `dropna=True`): a transform gives them a missing value, a filter drops
them. Everything is vectorised pandas (no Python loop over groups or rows).

`summarize()` is the group table of the Groups dock (keys, size, start / end / duration of a
time column, statistics of a column).
"""

from dataclasses import dataclass
import keyword
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Self
lazy import ast

from pydantic import Field, field_validator, model_validator
lazy import numpy as np
lazy import pandas as pd

from datacook.engine import categories, frames
from datacook.engine.ops import base, expressions, rows, scalars, series, stats
from datacook.engine.ops.timeseries import FREQ_DESCRIPTION
from datacook.engine.ops.values import check_decimal_mean
from datacook.engine.timecol import TIME_COLUMN, check_timestamps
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

COUNTS = ("size", "count", "nunique")
"""Aggregates that are numbers for every column."""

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
    if keys.time_column is not None:
        check_timestamps(frame, keys.time_column)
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
        ):
            try:
                value = base.literal_value(item.args[0])  # `-1` is a unary minus, not a constant
            except ValueError:
                return 1
            return value if type(value) is int else 1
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
    """Keep (or drop) whole groups, chosen by their key values; the rows keep their order.

    Key columns only: `df[pd.MultiIndex.from_frame(df[["k", "s"]]).isin([(1, "a")])]`.
    With a time window the groups are numbered by the same `groupby` that lists them, so a
    window is exactly pandas' bin (right-labelled frequencies like W / ME end with the label's
    day), whatever the key values and windows chosen:

        groups = df.groupby(["k", pd.Grouper(key="t", freq="1W")])
        chosen = groups.size().index.isin([(1, pd.Timestamp(...))])
        out = df[groups.ngroup().isin(chosen.nonzero()[0])]

    (in one statement: the numbers of the groups whose key is one of the chosen ones).

    Key values are typed per key (`key_types`, see `ops.scalars`; a window's label is a
    timestamp). Rows with a missing key are in no group: kept when dropping groups.

    `drop_keys`: the key columns are dropped from the result (`.drop(columns=["k", "s"])`
    after the mask; a time column stays, it is not a key column). Without key columns (only
    a time window) there is nothing to drop: normalised to False.
    """

    id = "get_groups"
    title = _("Keep groups")
    description = _(
        "Keep the rows of the groups with the given key values (or drop those groups): "
        "one or several groups of key columns and / or time windows as a table."
    )
    category = categories.GROUPS
    icon = "mdi.group"
    column_menu = False

    class Params(GroupKeys):
        keys: list[list[scalars.Scalar]] = Field(
            title=N_("Groups"),
            min_length=1,
            description=N_(
                "The key values of each group: one value per key column (and the window's "
                "label for a time window, as the Groups dock lists it)."
            ),
        )
        key_types: list[scalars.ValueType] | None = Field(
            None,
            title=N_("Types of the key values"),
            description=N_(
                "One per key (value, timestamp, date, time, timedelta); empty: as written."
            ),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        invert: bool = Field(False, title=N_("Drop these groups (keep the others)"))
        drop_keys: bool = Field(
            False,
            title=N_("Without the key columns"),
            description=N_("Drop the key columns from the result (a time column stays)."),
        )

        @model_validator(mode="before")
        @classmethod
        def _nothing_to_drop(cls, data: Any) -> Any:
            """`drop_keys` without key columns (only a time window) is False."""
            if isinstance(data, dict) and data.get("drop_keys") and not data.get("by"):
                return {**data, "drop_keys": False}
            return data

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
            if any(t not in ("value", *scalars.TYPED) for t in types):
                return data  # pydantic's own error for the unknown type
            normalized = []
            for key in keys:
                if not isinstance(key, (list, tuple)) or len(key) != len(types):
                    return data  # the length check below says it
                normalized.append([scalars.normalize(v, t) for v, t in zip(key, types)])
            n = len(data.get("by") or ()) + (1 if data.get("time_column") else 0)
            plain = all(t == "value" for t in types) and len(types) == n
            return {**data, "keys": normalized, "key_types": None if plain else types}

        @model_validator(mode="after")
        def _lengths(self) -> Self:
            n = len(self.key_columns())
            if any(len(key) != n for key in self.keys):
                message = _("Each group needs one value per key ({n}).")
                raise ValueError(str(message).format(n=n))
            if self.key_types is not None and len(self.key_types) != n:
                message = _("Give one type per key ({n}).")
                raise ValueError(str(message).format(n=n))
            return self

    @classmethod
    def _types(cls, params: Params) -> list[scalars.ValueType]:
        return list(params.key_types or ["value"] * len(params.key_columns()))

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        extra = {line for t in cls._types(params) for line in scalars.imports(t)}
        return (*cls.imports, *sorted(extra))

    @classmethod
    def _keys(cls, params: Params, frame: Frame | None = None) -> list[Any]:
        """The key values as the code builds them: tuples, a scalar for a single key.

        With `frame`, timestamps are in their column's time zone: the same instants, but an
        Arrow index looks up values of another zone one by one (seconds for a million
        groups), and does not find the repeated hour at the end of daylight saving time in
        tuples (`_key_codes`).
        """
        types = cls._types(params)
        zones: list[Any] = [None] * len(types)
        if frame is not None:
            for position, column in enumerate(params.key_columns()):
                if types[position] == "timestamp":
                    zones[position] = getattr(frame[column].dt, "tz", None)
        keys = []
        for key in params.keys:
            values = []
            for value, kind, zone in zip(key, types, zones):
                typed = scalars.python_value(value, kind)
                if zone is not None and getattr(typed, "tzinfo", None) is not None:
                    typed = typed.tz_convert(zone)
                values.append(typed)
            keys.append(tuple(values))
        return [key[0] for key in keys] if len(types) == 1 else keys

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> Any:
        check_columns(frame, params.key_columns())
        if params.time_column is not None:
            check_timestamps(frame, params.time_column)
        keys = cls._keys(params, frame)
        if params.time_column is None:
            assert params.by is not None
            found = pd.MultiIndex.from_frame(frame[params.by]).isin([
                k if isinstance(k, tuple) else (k,) for k in keys
            ])
            mask = pd.Series(found, index=frame.index)
        else:
            group = frame.groupby(group_keys(params))
            numbers = group.size().index.isin(keys).nonzero()[0]
            mask = group.ngroup().isin(numbers)
        return ~mask if params.invert else mask

    @classmethod
    def row_mask(cls, params: Params, frame: Frame) -> Any:
        """The rows of the chosen groups (inverted for `invert`): a boolean Series."""
        return cls._mask(params, frame)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        out = rows.filtered(frame, cls._mask(params, frame))
        return out.drop(columns=params.by) if params.drop_keys else out

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        frame = inputs[0]
        out = frames.mask_head(frame, cls._mask(params, frame), n)
        return out.drop(columns=params.by) if out is not None and params.drop_keys else out

    @classmethod
    def _key_codes(cls, params: Params, *, tuples: bool, var: str | None = None) -> list[str]:
        """The keys' code; with `var`, tuples have the timestamps in their column's zone.

        `pd.Timestamp("2024-10-27 02:00:00+01:00")` equals the same time in Europe/Berlin, but
        in the repeated hour the hashes differ, and an index looks up tuples by their hash.
        """
        types = cls._types(params)
        out = []
        for key in params.keys:
            values = [scalars.code(v, t) for v, t in zip(key, types)]
            if var is not None and len(values) > 1:
                for i, column in enumerate(params.key_columns()):
                    if types[i] == "timestamp" and pd.Timestamp(str(key[i])).tzinfo is not None:
                        values[i] += f".tz_convert({var}[{base.literal(column)}].dt.tz)"
            if len(values) > 1:
                out.append(f"({', '.join(values)})")
            else:
                out.append(f"({values[0]},)" if tuples else values[0])
        return out

    @classmethod
    def to_code(
        cls, params: Params, inputs: Sequence[str], output: str, *, local: str = "groups"
    ) -> str:
        var = inputs[0]
        invert = "~" if params.invert else ""
        tail = f".drop(columns={base.literal(params.by)})" if params.drop_keys else ""
        if params.time_column is None:
            head = f"{invert}pd.MultiIndex.from_frame({var}[{base.literal(params.by)}]).isin"
            keys = cls._key_codes(params, tuples=True)
            line = f"{output} = {var}[{head}([{', '.join(keys)}])]{tail}"
            if len(line) <= base.LINE_LENGTH:
                return line
            inner = "".join(f"        {key},\n" for key in keys)
            return f"{output} = {var}[\n    {head}([\n{inner}    ])\n]{tail}"
        first = f"{local} = {var}.groupby({keys_code(params)})"
        keys = cls._key_codes(params, tuples=False, var=var)
        found = f"{local}.size().index.isin"
        numbers = f"{found}([{', '.join(keys)}]).nonzero()[0]"
        line = f"{output} = {var}[{invert}{local}.ngroup().isin({numbers})]{tail}"
        if len(line) > base.LINE_LENGTH:
            inner = "".join(f"            {key},\n" for key in keys)
            line = (
                f"{output} = {var}[\n    {invert}{local}.ngroup().isin(\n"
                f"        {found}([\n{inner}        ]).nonzero()[0]\n    )\n]{tail}"
            )
        return f"{first}\n{line}"

    @classmethod
    def to_code_block(
        cls, params: Params, inputs: Sequence[str], output: str, used: set[str]
    ) -> str:
        if params.time_column is None:
            return cls.to_code(params, inputs, output)
        local = fresh_name("groups", used | set(inputs) | {output})
        used.add(local)
        return cls.to_code(params, inputs, output, local=local)

    @classmethod
    def _typed_keys(
        cls, items: ast.List, n: int | None
    ) -> tuple[list[list[scalars.Scalar]], list[scalars.ValueType]] | None:
        """Key values and their types from the literal list of keys; None if not keys."""
        keys: list[list[scalars.Scalar]] = []
        types: list[set[scalars.ValueType]] = []
        try:
            for item in items.elts:
                elts = item.elts if isinstance(item, ast.Tuple) else [item]
                if n is not None and len(elts) != n:
                    return None
                typed = [scalars.from_node(_without_zone(e)) for e in elts]
                keys.append([v for v, _t in typed])
                if not types:
                    types = [set() for _ in typed]
                if len(typed) != len(types):
                    return None
                for kinds, (_v, t) in zip(types, typed):
                    kinds.add(t)
        except ValueError:
            return None
        if any(len(kinds) != 1 for kinds in types):
            return None
        return keys, [kinds.pop() for kinds in types]

    @classmethod
    def _params(
        cls,
        fields: Mapping[str, Any],
        keys: Any,
        types: list[scalars.ValueType],
        invert: bool,
        drop_keys: bool,
    ) -> Params | None:
        try:
            return cls.Params.model_validate({
                **fields,
                "keys": keys,
                "key_types": None if all(t == "value" for t in types) else types,
                "invert": invert,
                "drop_keys": drop_keys,
            })
        except ValueError:
            return None

    @staticmethod
    def _dropped(value: ast.expr) -> tuple[ast.expr, bool]:
        """`(frame[mask], True)` of `frame[mask].drop(columns=[...])`, else `(value, False)`.

        The dropped columns are not checked here: `confirm` / `same_block` compare the
        regenerated code (the key columns) with the statement.
        """
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "drop"
            and isinstance(value.func.value, ast.Subscript)
            and not value.args
            and [kw.arg for kw in value.keywords] == ["columns"]
        ):
            return value.func.value, True
        return value, False

    @staticmethod
    def _inverted(mask: ast.expr) -> tuple[ast.expr, bool] | None:
        if isinstance(mask, ast.UnaryOp):
            if not isinstance(mask.op, ast.Invert):
                return None
            return mask.operand, True
        return mask, False

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        value, drop_keys = cls._dropped(value)
        found = _frame_mask(value, bound)
        if found is None or (inverted := cls._inverted(found[1])) is None:
            return None
        var, (mask, invert) = found[0], inverted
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
            and all(isinstance(item, ast.Tuple) for item in items.elts)
        ):
            return None
        try:
            by = base.literal_value(columns.slice)
        except ValueError:
            return None
        typed = cls._typed_keys(items, None)
        if not isinstance(by, list) or typed is None:
            return None
        params = cls._params({"by": by}, typed[0], typed[1], invert, drop_keys)
        if params is None:
            return None
        return series.confirm(cls, params, [var], output, stmt)

    @classmethod
    def from_block(cls, stmts: Sequence[ast.stmt], bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        """The time window form: `groups = df.groupby([...])` + the `ngroup()` mask."""
        if len(stmts) != 2:  # noqa: PLR2004
            return super().from_block(stmts, bound)
        first, second = base.assignment(stmts[0]), base.assignment(stmts[1])
        if first is None or second is None or first[0] in bound:
            return None
        local, grouped_expr = first
        if not (
            isinstance(grouped_expr, ast.Call)
            and isinstance(grouped_expr.func, ast.Attribute)
            and grouped_expr.func.attr == "groupby"
            and isinstance(grouped_expr.func.value, ast.Name)
            and grouped_expr.func.value.id in bound
            and len(grouped_expr.args) == 1
            and not grouped_expr.keywords
        ):
            return None
        var = grouped_expr.func.value.id
        fields = _keys_from(grouped_expr.args[0])
        output, value = second
        value, drop_keys = cls._dropped(value)
        found = _frame_mask(value, bound)
        if fields is None or found is None or found[0] != var:
            return None
        inverted = cls._inverted(found[1])
        lists = [n for n in ast.walk(found[1]) if isinstance(n, ast.List)]
        if inverted is None or len(lists) != 1:
            return None
        n = len(fields.get("by") or ()) + 1
        typed = cls._typed_keys(lists[0], None if n > 1 else 1)
        if typed is None:
            return None
        params = cls._params(fields, typed[0], typed[1], inverted[1], drop_keys)
        if params is None or not base.same_block(
            stmts, cls.to_code(params, [var], output, local=local)
        ):
            return None
        return base.Match(params, (var,), output)


def _without_zone(node: ast.expr) -> ast.expr:
    """`x` of `x.tz_convert(...)` (a group's key; the regenerated code is compared)."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "tz_convert"
    ):
        return node.func.value
    return node


def group_rows(params: GetGroups.Params, frame: Frame) -> Any:
    """The rows `params` keeps, as a NumPy boolean mask by row position.

    Exactly `GetGroups`' rows, time windows included (the Groups dock marks them in the
    data view).
    """
    return GetGroups.row_mask(params, frame).to_numpy(dtype=bool, na_value=False)


def fresh_name(prefix: str, used: set[str]) -> str:
    """`prefix`, or `prefix2`, `prefix3`, ... if taken."""
    if prefix not in used:
        return prefix
    number = 2
    while f"{prefix}{number}" in used:
        number += 1
    return f"{prefix}{number}"


# --- filter groups ------------------------------------------------------------------------


class FilterGroups(base.Op):
    """`df[df.groupby(["k"])["x"].transform("mean") > 2.0]`: whole groups by an aggregate.

    The size is that of the first key column (`df.groupby(["k"])["k"].transform("size")`):
    rows with a missing key get a missing size, not a crash when no row has a key. The range
    of a time column is its duration (compare with a duration, e.g.
    `pd.Timedelta("0 days 01:00:00")`). `!=` drops rows of no group (NumPy results have NaN
    there, and NaN != x is true): `agg.pipe(lambda v: v.notna() & (v != x))`.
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
    def value_columns(cls, field: str, values: Mapping[str, Any]) -> Sequence[str] | None:
        if field != "value" or values.get("func") in COUNTS or not values.get("column"):
            return None
        return [values["column"]]

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        return (*cls.imports, *scalars.imports(params.value_type))

    @classmethod
    def _aggregate_parts(cls, params: Params, var: str) -> list[str]:
        """The aggregate's code, split where a long line wraps."""
        group = f"{var}.groupby({keys_code(params)})"
        if params.column is None:  # the size of a key column: missing keys stay missing
            return [f'{group}[{base.literal(params.key_columns()[0])}].transform("size")']
        grouped_code = f"{group}[{base.literal(params.column)}]"
        if params.func == "range":
            return [f'{grouped_code}.transform("max")', f'- {grouped_code}.transform("min")']
        return [f"{grouped_code}.transform({base.literal(params.func)})"]

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> Any:
        group = grouped(frame, params)
        if params.column is None:
            values = group[params.key_columns()[0]].transform("size")
        else:
            check_columns(frame, [params.column])
            check_decimal_mean(frame, params.column, params.func)
            values = _aggregate(params.func, group[params.column], frame[params.column])
        value = scalars.python_value(params.value, params.value_type)
        result = rows.COMPARISONS[params.comparison](values, value)
        if params.comparison == "!=":  # NaN != x is true: rows of no group stay out
            result = values.notna() & result
        return result

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        return rows.filtered(frame, cls._mask(params, frame))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        var = inputs[0]
        value = scalars.code(params.value, params.value_type)
        parts = cls._aggregate_parts(params, var)
        if params.comparison != "!=":
            return _mask_statement(output, var, [*parts, f"{params.comparison} {value}"])
        # a missing aggregate (rows of no group) is NaN in NumPy results: NaN != x is true
        receiver = parts[0] if len(parts) == 1 else f"({' '.join(parts)})"
        test = f".pipe(lambda v: v.notna() & (v != {value}))"
        line = f"{output} = {var}[{receiver}{test}]"
        if len(line) <= base.LINE_LENGTH:
            return line
        if len(parts) == 1:
            return f"{output} = {var}[\n    {receiver}\n    {test}\n]"
        inner = "\n        ".join(parts)
        return f"{output} = {var}[\n    (\n        {inner}\n    ){test}\n]"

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
        compared = _comparison(mask)
        if compared is None:
            return None
        aggregate, comparison, comparator = compared
        keys = _found_keys(aggregate, var)
        if keys is None or keys[1] is None:
            return None
        fields, column = keys
        try:
            typed, value_type = scalars.from_node(comparator)
        except ValueError:
            return None
        common = {
            **fields,
            "column": column,
            "comparison": comparison,
            "value": typed,
            "value_type": value_type,
        }
        for func in AGGREGATES:
            try:
                params = cls.Params.model_validate({**common, "func": func})
            except ValueError:
                continue
            if _same_expr(aggregate, " ".join(cls._aggregate_parts(params, var))):
                return series.confirm(cls, params, [var], output, stmt)
        return None


def _comparison(mask: ast.expr) -> tuple[ast.expr, rows.Comparison, ast.expr] | None:
    """`(aggregate, comparison, value)` of `agg > v` or the `!=` form.

    `!=`: `agg.pipe(lambda v: v.notna() & (v != x))` (`FilterGroups.to_code`).
    """
    if isinstance(mask, ast.Compare):
        if len(mask.ops) == 1 and type(mask.ops[0]) in rows.AST_COMPARISONS:
            return mask.left, rows.AST_COMPARISONS[type(mask.ops[0])], mask.comparators[0]
        return None
    if not (
        isinstance(mask, ast.Call)
        and isinstance(mask.func, ast.Attribute)
        and mask.func.attr == "pipe"
        and len(mask.args) == 1
        and not mask.keywords
        and isinstance(func := mask.args[0], ast.Lambda)
        and len(func.args.args) == 1
        and isinstance(body := func.body, ast.BinOp)
        and isinstance(body.op, ast.BitAnd)
        and isinstance(test := body.right, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.NotEq)
    ):
        return None
    return mask.func.value, "!=", test.comparators[0]


# --- filter groups by an expression -------------------------------------------------------

NAMED_AGGREGATES = tuple(f for f in AGGREGATES if f != "size")
"""Aggregates a condition names as `<column>_<aggregate>` (`size` stands alone)."""


def aggregate_of(name: str) -> tuple[str | None, str]:
    """`(column, aggregate)` of a name in a group condition: `x_mean` -> `("x", "mean")`.

    `size` is the number of rows (`(None, "size")`); a column's name may contain `_` (the
    aggregate is the part after the last one). ValueError (translated) for other names.
    """
    if name == "size":
        return None, "size"
    column, _sep, func = name.rpartition("_")
    if column and func in NAMED_AGGREGATES:
        return column, func
    message = _(
        "Unknown name {name!r} in the condition: use size or <column>_<aggregate> "
        "({aggregates}), e.g. x_mean."
    )
    raise ValueError(str(message).format(name=name, aggregates=", ".join(NAMED_AGGREGATES)))


def _wrapped(head: str, parts: Sequence[str], indent: int) -> str:
    """`head + parts,` on one line, or the parts (a range: `a`, `- b`) one per line."""
    pad = " " * indent
    line = f"{pad}{head}{' '.join(parts)},\n"
    if len(line) <= base.LINE_LENGTH + 1 or len(parts) == 1:
        return line
    inner = "".join(f"{pad}    {part}\n" for part in parts)
    return f"{pad}{head}(\n{inner}{pad}),\n"


class FilterGroupsByExpression(base.Op):
    """Keep whole groups for which a condition on their aggregates holds.

    The condition is a pandas expression (`DataFrame.eval`, checked by `ops.expressions`)
    on named aggregates: `size` (rows of the group) and `<column>_<aggregate>` (`x_mean`,
    `t_range`, ...). Each named aggregate is a `transform` (a value per row: its group's),
    the condition is evaluated row-wise on a frame of only those columns, so a group is
    kept or dropped as a whole:

        df[
            df.groupby(["k"]).ngroup().notna()
            & df[[]]
            .assign(
                size=df.groupby(["k"])["k"].transform("size"),
                x_mean=df.groupby(["k"])["x"].transform("mean"),
            )
            .eval("size > 10 and x_mean < 3")
        ]

    Rows with a missing key are in no group and always dropped (`ngroup()` is missing
    there; NumPy aggregates would be NaN, and `not` / `!=` of NaN is true).
    """

    id = "filter_groups_expr"
    title = _("Filter groups by expression")
    description = _(
        "Keep whole groups for which a condition on their aggregates holds: size and "
        "<column>_<aggregate>, e.g. size > 10 and x_mean < 3."
    )
    category = categories.GROUPS
    icon = "mdi.filter-variant"
    column_menu = False
    expression_param = "expr"

    class Params(GroupKeys):
        expr: str = Field(
            title=N_("Condition"),
            min_length=1,
            examples=["size > 10 and x_mean < 3"],
            description=N_(
                "Names: size (rows of the group) and <column>_<aggregate> with count, "
                "nunique, sum, mean, median, min, max, std, first, last or range, e.g. "
                "size > 10 and x_mean < 3 (pandas query syntax)."
            ),
        )

        @field_validator("expr")
        @classmethod
        def _only_aggregates(cls, value: str) -> str:
            expressions.check(value)
            if not expressions.is_condition(value):
                raise ValueError(str(_("The condition is one line (no assignments).")))
            for name in expressions.names(value):
                aggregate_of(name)
            return value

    @classmethod
    def aggregates(cls, params: Params) -> dict[str, tuple[str | None, str]]:
        """The named aggregates of the condition: name -> (column, aggregate)."""
        return {name: aggregate_of(name) for name in expressions.names(params.expr)}

    @classmethod
    def _code_aggregates(cls, params: Params) -> dict[str, tuple[str | None, str]]:
        """`aggregates()`, skipping names that are no aggregate.

        For the code of an unchecked expression from a file, which becomes custom code
        (`engine.trust`).
        """
        try:
            names = expressions.names(params.expr)
        except expressions.UnsafeExpression:
            return {}
        found = {}
        for name in names:
            try:
                found[name] = aggregate_of(name)
            except ValueError:
                continue
        return found

    @classmethod
    def _value_parts(cls, params: Params, var: str, column: str | None, func: str) -> list[str]:
        """The code of a named aggregate, split where a long line wraps (a range)."""
        group = f"{var}.groupby({keys_code(params)})"
        if column is None:  # the size of a key column: missing keys stay missing
            return [f'{group}[{base.literal(params.key_columns()[0])}].transform("size")']
        grouped_code = f"{group}[{base.literal(column)}]"
        if func == "range":
            return [f'{grouped_code}.transform("max")', f'- {grouped_code}.transform("min")']
        return [f"{grouped_code}.transform({base.literal(func)})"]

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> Any:
        found = cls.aggregates(params)
        missing = sorted({c for c, _f in found.values() if c is not None} - set(frame.columns))
        if missing:
            names = [n for n, (c, _f) in found.items() if c in missing]
            msg = f"the condition names aggregates of unknown columns {missing}: {names}"
            raise base.OpError(msg)
        group = grouped(frame, params)
        values = {}
        for name, (column, func) in found.items():
            if column is None:
                values[name] = group[params.key_columns()[0]].transform("size")
            else:
                check_decimal_mean(frame, column, func)
                values[name] = _aggregate(func, group[column], frame[column])
        table = frame[[]].assign(**values)
        try:
            condition = table.eval(params.expr, **expressions.empty_scope())
        except NotImplementedError as e:
            if (hint := expressions.arrow_mod_hint(e)) is not None:
                raise base.OpError(hint) from e
            raise
        return group.ngroup().notna() & condition

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        return rows.filtered(frame, cls._mask(params, frame))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        var = inputs[0]
        guard = f"{var}.groupby({keys_code(params)}).ngroup().notna()"
        values = {
            name: cls._value_parts(params, var, column, func)
            for name, (column, func) in cls._code_aggregates(params).items()
        }
        condition = f".eval({base.literal(params.expr)})"
        if all(name.isidentifier() and not keyword.iskeyword(name) for name in values):
            parts = [f"{name}={' '.join(code)}" for name, code in values.items()]
            line = f"{output} = {var}[{guard} & {var}[[]].assign({', '.join(parts)}){condition}]"
            if len(line) <= base.LINE_LENGTH:
                return line
            inner = "".join(_wrapped(f"{name}=", code, 8) for name, code in values.items())
        else:
            items = "".join(
                _wrapped(f"{base.literal(name)}: ", code, 12) for name, code in values.items()
            )
            inner = f"        **{{\n{items}        }}\n"
        return (
            f"{output} = {var}[\n    {guard}\n    & {var}[[]]\n    .assign(\n{inner}    )\n"
            f"    {condition}\n]"
        )

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        found = _frame_mask(value, bound)
        if found is None:
            return None
        var, mask = found
        if not (
            isinstance(mask, ast.BinOp)
            and isinstance(mask.op, ast.BitAnd)
            and isinstance(evaluated := mask.right, ast.Call)
            and isinstance(evaluated.func, ast.Attribute)
            and evaluated.func.attr == "eval"
            and len(evaluated.args) == 1
            and not evaluated.keywords
            and isinstance(text := evaluated.args[0], ast.Constant)
            and isinstance(expr := text.value, str)
        ):
            return None
        call = _groupby_call(mask.left, var)
        fields = None if call is None else _keys_from(call.args[0])
        if fields is None or not expressions.is_safe(expr):
            return None
        try:
            params = cls.Params.model_validate({**fields, "expr": expr})
        except ValueError:
            return None
        return series.confirm(cls, params, [var], output, stmt)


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
            check_decimal_mean(frame, column, params.func)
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


# --- correlation per group ----------------------------------------------------------------


MATRICES: Mapping[str, str] = MappingProxyType({
    "corr": N_("correlation"),
    "cov": N_("covariance"),
})


class GroupCorrelation(base.Op):
    """A correlation or covariance matrix of the numeric columns for each group.

    `df.groupby(["k"])[["x", "y"]].corr(numeric_only=True).reset_index(names=["k", "column"])`:
    one block of rows per group (one row per column), the keys and the column's name
    (`column`) as columns. Options as in Correlations / Covariances (`ops.stats`). pandas
    computes it group by group (`groupby.corr` is an `apply`): fine for hundreds of groups,
    slow for hundreds of thousands. Empty time windows get a block of missing values.
    """

    id = "group_corr"
    title = _("Correlation per group")
    description = _(
        "A correlation (Pearson, Spearman, Kendall) or covariance matrix of the numeric "
        "columns for each group: one block of rows per group, with the keys."
    )
    category = categories.GROUPS
    icon = "mdi.chart-scatter-plot"
    column_menu = False

    class Params(GroupKeys):
        columns: stats.Subset = Field(
            None,
            title=N_("Columns (empty: all numeric)"),
            json_schema_extra={"widget": "columns"},
        )
        statistic: Literal["corr", "cov"] = Field(
            "corr", title=N_("Matrix"), json_schema_extra={"mapping": dict(MATRICES)}
        )
        method: stats.CorrelationMethod = Field(
            "pearson",
            title=N_("Method"),
            description=N_("pearson: linear; spearman / kendall: rank correlation."),
            json_schema_extra={"when": {"statistic": ["corr"]}},
        )
        min_periods: int | None = Field(
            None,
            title=N_("Minimum values"),
            ge=1,
            description=N_("Pairs of values a result needs (empty: pandas' default)."),
            json_schema_extra={"none_text": N_("Default")},
        )
        ddof: int = Field(
            1,
            title=N_("Delta degrees of freedom"),
            ge=0,
            json_schema_extra={"when": {"statistic": ["cov"]}},
        )

        @model_validator(mode="after")
        def _columns_are_not_keys(self) -> Self:
            both = [c for c in self.columns or () if c in self.key_columns()]
            if both:
                message = _("Key columns cannot be matrix columns too: {columns}")
                raise ValueError(str(message).format(columns=", ".join(both)))
            return self

        @model_validator(mode="before")
        @classmethod
        def _canonical(cls, data: Any) -> Any:
            """Options of the other matrix at their defaults (the code does not show them)."""
            if not isinstance(data, dict):
                return data
            if data.get("statistic", "corr") == "corr" and "ddof" in data:
                return {**data, "ddof": 1}
            if data.get("statistic") == "cov" and "method" in data:
                return {**data, "method": "pearson"}
            return data

    @classmethod
    def _kwargs(cls, params: Params) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if params.statistic == "corr" and params.method != "pearson":
            kwargs["method"] = params.method
        if params.min_periods is not None:
            kwargs["min_periods"] = params.min_periods
        if params.statistic == "cov" and params.ddof != 1:
            kwargs["ddof"] = params.ddof
        return {**kwargs, "numeric_only": True}

    @classmethod
    def _names(cls, params: Params) -> list[str]:
        return [*params.key_columns(), "column"]

    @classmethod
    def _leaves_out_times(cls, params: Params) -> bool:
        """`corr` does it by itself."""
        return params.statistic == "cov" and params.columns is None

    @classmethod
    def _source(cls, params: Params, var: str) -> str:
        """The table to group (`stats.without_times()`)."""
        if not cls._leaves_out_times(params):
            return var
        keys = base.literal(params.key_columns())
        times = f't.kind not in "mM" or c in {keys} for c, t in d.dtypes.items()'
        return f"{var}.loc[\n    :, lambda d: [{times}]\n]"

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        check_columns(frame, params.columns or ())
        if "column" in params.key_columns():
            msg = "a key column is named 'column', like the result's label column: rename it"
            raise base.OpError(msg)
        if cls._leaves_out_times(params):
            frame = stats.without_times(frame, params.key_columns())
        group = grouped(frame, params)
        selected = group[params.columns] if params.columns is not None else group
        result = getattr(selected, params.statistic)(**cls._kwargs(params))
        stats.check_label("column", result.columns)
        return result.reset_index(names=cls._names(params))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        var = inputs[0]
        source = f"{cls._source(params, var)}.groupby({keys_code(params)})"
        if params.columns is not None:
            source += f"[{base.literal(params.columns)}]"
        names = base.literal(cls._names(params))
        func = f"{source}.{params.statistic}"
        arguments = ", ".join(f"{k}={base.literal(v)}" for k, v in cls._kwargs(params).items())
        call = f"{func}({arguments})"
        line = f"{output} = {call}.reset_index(names={names})"
        if len(line) <= base.LINE_LENGTH or cls._leaves_out_times(params):
            return line
        head = f"{output} = {call}.reset_index("
        if len(head) <= base.LINE_LENGTH:
            return f"{head}\n    names={names}\n)"
        width = len(output) + 3 + len(f".reset_index(names={names})")
        wrapped = base.format_call(func, [], cls._kwargs(params), width)
        return f"{output} = {wrapped}.reset_index(names={names})"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        return stats.match_without_times(cls, stmt, bound, cls._from_code)

    @classmethod
    def _from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "reset_index"
            and isinstance(matrix := value.func.value, ast.Call)
            and isinstance(matrix.func, ast.Attribute)
            and matrix.func.attr in MATRICES
            and not matrix.args
        ):
            return None
        receiver = matrix.func.value
        columns: Any = None
        if isinstance(receiver, ast.Subscript):
            try:
                columns = base.literal_value(receiver.slice)
            except ValueError:
                return None
            if not isinstance(columns, list):
                return None
            receiver = receiver.value
        if not (
            isinstance(receiver, ast.Call)
            and isinstance(receiver.func, ast.Attribute)
            and isinstance(receiver.func.value, ast.Name)
            and receiver.func.value.id in bound
        ):
            return None
        var = receiver.func.value.id
        call = _groupby_call(receiver, var)
        fields = None if call is not receiver else _keys_from(call.args[0])
        try:
            kwargs = {kw.arg: base.literal_value(kw.value) for kw in matrix.keywords}
        except ValueError:
            return None
        if fields is None or None in kwargs or kwargs.pop("numeric_only", None) is not True:
            return None
        try:
            params = cls.Params.model_validate({
                **fields,
                **kwargs,
                "columns": columns,
                "statistic": matrix.func.attr,
            })
        except ValueError:
            return None
        if cls._leaves_out_times(params):  # `from_code` compares that part of the code
            plain = cls.to_code(params, ["d"], output).replace(cls._source(params, "d"), var)
            return base.Match(params, (var,), output) if series.same_code(stmt, plain) else None
        return series.confirm(cls, params, [var], output, stmt)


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
    """The statistics of `stats_column`: the last columns of `frame` ("corr": the
    correlation with `corr_column`)."""
    corr_column: str | None = None
    """The column `stats_column` is correlated with (Pearson, per group), if any."""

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


def can_correlate(dtype: str) -> bool:
    """Whether `summarize()` correlates a column of this dtype (name): numbers, booleans."""
    return frames.kind_of_dtype(dtype) in {"number", "bool"}


def _floats(column: Any) -> Any:
    """The column as a float64 NumPy array, NaN where missing."""
    return column.to_numpy(dtype="float64", na_value=np.nan)


def group_correlations(codes: Any, x: Any, y: Any, n_groups: int) -> Any:
    """Pearson correlation of `x` and `y` per group: an array of `n_groups` values.

    `codes`: the group number of each row (`GroupBy.ngroup()`, NaN for rows of no group);
    `x`, `y`: the columns. Pairs with a missing value are skipped (like `Series.corr`);
    fewer than two pairs or a constant column give NaN. Vectorised: sums per group with
    `np.bincount` over the deviations from the group means (no loop over groups).
    """
    numbers = codes.to_numpy()
    xs, ys = _floats(x), _floats(y)
    valid = ~(np.isnan(xs) | np.isnan(ys))
    if numbers.dtype.kind == "f":
        valid &= ~np.isnan(numbers)
    if not valid.all():  # rows of no group, pairs with a missing value
        numbers, xs, ys = numbers[valid], xs[valid], ys[valid]
    group = numbers.astype(np.intp, copy=False)
    pairs = np.bincount(group, minlength=n_groups)
    with np.errstate(divide="ignore", invalid="ignore"):
        # deviations from the group means, in place: three row-sized buffers in all
        dx = np.take(np.bincount(group, xs, n_groups) / pairs, group)
        np.subtract(xs, dx, out=dx)
        dy = np.take(np.bincount(group, ys, n_groups) / pairs, group)
        np.subtract(ys, dy, out=dy)
        product = np.multiply(dx, dx)
        sxx = np.bincount(group, product, n_groups)
        syy = np.bincount(group, np.multiply(dy, dy, out=product), n_groups)
        sxy = np.bincount(group, np.multiply(dx, dy, out=product), n_groups)
        result = np.clip(sxy / np.sqrt(sxx * syy), -1.0, 1.0)
    result[(pairs < 2) | ~(sxx > 0) | ~(syy > 0)] = np.nan  # noqa: PLR2004
    return result


def summarize(
    frame: Frame,
    keys: GroupKeys,
    *,
    span_column: str | None = None,
    stats_column: str | None = None,
    corr_column: str | None = None,
    limit: int = MAX_GROUPS,
) -> GroupTable:
    """The group table of `frame` (at most `limit` groups).

    Keys, size, first / last value of `span_column` and their difference (start, end,
    duration of a time column), statistics of `stats_column` and, if both are numbers
    (or booleans), its correlation with `corr_column` per group (`group_correlations`).

    Groups in key order; empty time windows are left out. Vectorised (one `groupby`).
    """
    named = (span_column, stats_column, corr_column)
    check_columns(frame, [*keys.key_columns(), *filter(None, named)])
    if keys.time_column is not None:
        check_timestamps(frame, keys.time_column)
    group = frame.groupby(group_keys(keys), sort=True, observed=True)
    all_sizes = group.size()
    sizes = all_sizes[all_sizes > 0]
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
        dtype = str(frame[stats_column].dtype)
        stats = statistics_for(dtype)
        values = group[stats_column].agg(list(stats))
        if dtype.startswith("decimal"):  # a decimal mean is rounded to the column's places
            floats = frame[[*keys.key_columns()]].assign(
                __mean=frame[stats_column].astype("double[pyarrow]")
            )
            means = floats.groupby(group_keys(keys), sort=True, observed=True)["__mean"]
            values["mean"] = means.mean()
        parts.append(values.reindex(sizes.index))
    if not (
        stats_column is not None
        and corr_column is not None
        and can_correlate(str(frame[stats_column].dtype))
        and can_correlate(str(frame[corr_column].dtype))
    ):
        corr_column = None
    else:
        values = group_correlations(
            group.ngroup(), frame[stats_column], frame[corr_column], len(all_sizes)
        )
        parts.append(pd.Series(values, index=all_sizes.index, name="corr").reindex(sizes.index))
        stats = (*stats, "corr")
    table = pd.concat(parts, axis=1).iloc[:limit]
    key_frame = table.index.to_frame(index=False)
    out = pd.concat([key_frame, table.reset_index(drop=True)], axis=1)
    return GroupTable(
        out,
        key_frame.shape[1],
        len(sizes),
        int(sizes.sum()),
        stats_column,
        stats,
        corr_column,
    )
