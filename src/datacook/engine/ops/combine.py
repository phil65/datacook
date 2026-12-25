"""Ops combining frames or rows: merge (two inputs), concat (two or more), group-by aggregate."""

from typing import TYPE_CHECKING, Any, Literal, TypeIs
lazy import ast
lazy import keyword

from pydantic import Field, field_validator
lazy import pandas as pd

from datacook.engine import categories, frames
from datacook.engine.ops import base, series, values
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from datacook.engine.frames import Frame


# Parameters of DataFrameGroupBy.agg (pandas 3.1) that swallow a result name, plus the
# bound method. Resampler.agg has a smaller set and forwards these names the same way.
AGG_RESERVED = frozenset({"func", "engine", "engine_kwargs", "self"})


def can_be_keyword(name: str) -> bool:
    """True when `name` can be written as a keyword argument."""
    return name.isidentifier() and not keyword.iskeyword(name)


def safe_named_agg(
    named: Mapping[str, tuple[str, str]],
    avoid: Collection[str] = (),
) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """`(call, rename)` so `.agg(**call).rename(columns=rename)` keeps every result name.

    Names in `AGG_RESERVED` are aggregated under a temporary column. `avoid` lists columns
    already in the result (group keys) that a temporary must not reuse.
    """
    used = set(avoid)
    used.update(named)
    call: dict[str, tuple[str, str]] = {}
    rename: dict[str, str] = {}
    for name, spec in named.items():
        if name not in AGG_RESERVED:
            call[name] = spec
            continue
        temp = _temporary_agg_name(used)
        used.add(temp)
        call[temp] = spec
        rename[temp] = name
    return call, rename


def _temporary_agg_name(used: set[str]) -> str:
    number = 0
    while True:
        temp = f"__datacook_agg_{number}"
        number += 1
        if temp not in used and temp not in AGG_RESERVED:
            return temp


def apply_named_agg(
    grouped: Any,
    named: Mapping[str, tuple[str, str]],
    avoid: Collection[str] = (),
) -> Any:
    """Run a named aggregation, then restore names that `.agg()` would otherwise swallow."""
    call, rename = safe_named_agg(named, avoid)
    result = grouped.agg(**call)
    if rename:
        result = result.rename(columns=rename)
    return result


def named_agg_code(
    named: Mapping[str, tuple[str, str]],
    avoid: Collection[str],
    indent: int,
) -> str:
    """`.agg(...)` or `.agg(**{...})`, plus `.rename(columns=...)` when a name was reserved."""
    call, rename = safe_named_agg(named, avoid)
    if all(can_be_keyword(name) for name in call):
        code = base.format_call(".agg", [], call, indent)
    else:
        code = f".agg(**{base.literal(call)})"
    if rename:
        code += f".rename(columns={base.literal(rename)})"
    return code


def peel_named_agg(value: ast.expr) -> tuple[ast.Call, dict[str, str]] | None:
    """`.agg(...).rename(columns=...)` or `.agg(...)` -> `(agg call, rename map)`."""
    rename: dict[str, str] = {}
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "rename"
        and not value.args
        and len(value.keywords) == 1
        and value.keywords[0].arg == "columns"
    ):
        try:
            columns = base.literal_value(value.keywords[0].value)
        except ValueError:
            return None
        if not _string_map(columns):
            return None
        rename = columns
        value = value.func.value
    if not (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "agg"
        and not value.args
    ):
        return None
    return value, rename


def result_rename(columns: object, named: Mapping[str, Any]) -> dict[str, Any] | None:
    """Apply a rename that only retitles aggregation outputs. None if it does more.

    Two outputs that land on the same name are not one aggregation, so that returns None.
    """
    if not _string_map(columns) or not set(columns) <= set(named):
        return None
    restored = {columns.get(name, name): spec for name, spec in named.items()}
    if len(restored) != len(named):
        return None
    return restored


def _string_map(value: object) -> TypeIs[dict[str, str]]:
    return isinstance(value, dict) and all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    )


class Merge(base.CallOp):
    id = "merge"
    title = _("Merge")
    description = _("Join two tables on key columns (database-style join).")
    category = categories.COMBINE
    icon = "mdi.set-merge"
    n_inputs = 2
    method = "merge"

    class Params(base.Params):
        how: Literal["inner", "left", "right", "outer", "cross"] = Field(
            "inner", title=N_("Join type")
        )
        on: list[str] | None = Field(
            None,
            title=N_("Key columns"),
            json_schema_extra={"widget": "columns", "inputs": [0, 1]},  # in both tables
        )
        left_on: list[str] | None = Field(
            None, title=N_("Left key columns"), json_schema_extra={"widget": "columns"}
        )
        right_on: list[str] | None = Field(
            None,
            title=N_("Right key columns"),
            json_schema_extra={"widget": "columns", "input": 1},
        )
        suffixes: tuple[str, str] = Field(("_x", "_y"), title=N_("Suffixes"))
        indicator: bool = Field(False, title=N_("Add indicator column"))

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        left, right = inputs
        if params.how != "cross":
            common = [c for c in left.columns if c in right.columns]
            for a, b in zip(
                params.on or params.left_on or common, params.on or params.right_on or common
            ):
                check_key_types(left, a, right, b)
        return super().apply(params, *inputs)


def _key_type(column: Any) -> tuple[str, str]:
    """`(kind, variant)`: keys with other kinds or variants never match in a merge.

    The variant tells times with a time zone from others, and NumPy's from Arrow's.
    """
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        dtype = dtype.categories.dtype
    kind = frames.kind_of_dtype(str(dtype))
    if kind == "bool":
        return "number", ""  # True matches 1
    if kind not in ("datetime", "timedelta"):
        return kind, ""
    arrow = isinstance(dtype, pd.ArrowDtype)
    zone = dtype.pyarrow_dtype if arrow else dtype
    zoned = " with time zone" if getattr(zone, "tz", None) else ""
    return kind, zoned + ("" if arrow else " (NumPy)")


def check_key_types(left: Frame, a: str, right: Frame, b: str) -> None:
    """Refuse key columns whose types cannot match (a missing column is left to pandas).

    pandas raises for NumPy types; with Arrow types text and dates, or times with and
    without a time zone, just never match: an empty result, or missing columns.
    """
    keys = [(f, name) for f, name in ((left, a), (right, b)) if name in f.columns]
    columns = [f[name] for f, name in keys]
    if len(columns) != 2 or any(isinstance(c, pd.DataFrame) for c in columns):  # noqa: PLR2004
        return
    (kind, variant), (other, other_variant) = map(_key_type, columns)
    known = {"text", "number", "datetime", "timedelta"}
    if (kind, variant) == (other, other_variant) or not {kind, other} <= known:
        return
    if not all(column.notna().any() for column in columns):
        return  # nothing to match, whatever the type
    if kind != other:
        hint = "Convert to date / time" if "datetime" in (kind, other) else "Change data type"
        why = "columns of these types never match"
    elif variant.removesuffix(" (NumPy)") != other_variant.removesuffix(" (NumPy)"):
        hint, why = "Set time zone", "only one of them has a time zone"
    else:
        hint, why = "Infer data types", "one is a NumPy type, the other an Arrow type"
    types = f"{a!r} is {columns[0].dtype}, {b!r} is {columns[1].dtype}"
    raise base.OpError(f"key columns: {types}: {why}. Convert one of them first ({hint})")


class Concat(base.Op):
    """`pd.concat([a, b, ...])`: rows below each other (new row numbers) or side by side."""

    id = "concat"
    title = _("Concatenate")
    description = _(
        "Stack two or more tables: rows below each other (columns matched by name) or side by side."
    )
    category = categories.COMBINE
    icon = "mdi.table-plus"
    n_inputs = 2
    variadic = True

    class Params(base.Params):
        axis: Literal["rows", "columns"] = Field(
            "rows",
            title=N_("Direction"),
            description=N_("rows: below each other; columns: side by side."),
        )
        join: Literal["outer", "inner"] = Field(
            "outer",
            title=N_("Columns"),
            description=N_(
                "outer: all columns (missing values where a table has none);"
                " inner: only the common ones."
            ),
        )
        sort: bool = Field(False, title=N_("Sort the other axis"))

    @classmethod
    def _kwargs(cls, params: Params) -> dict[str, Any]:
        kwargs: dict[str, Any] = (
            {"ignore_index": True} if params.axis == "rows" else {"axis": "columns"}
        )
        if params.join != "outer":
            kwargs["join"] = params.join
        if params.sort:
            kwargs["sort"] = True
        return kwargs

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        return pd.concat(list(inputs), **cls._kwargs(params))

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frames = f"[{', '.join(inputs)}]"
        call = base.format_call("pd.concat", [frames], cls._kwargs(params), len(output) + 3)
        return f"{output} = {call}"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Call)
            and base.dotted_name(value.func) == "pd.concat"
            and len(value.args) == 1
            and isinstance(items := value.args[0], ast.List)
            and len(items.elts) >= cls.n_inputs
            and all(isinstance(e, ast.Name) and e.id in bound for e in items.elts)
        ):
            return None
        inputs = [e.id for e in items.elts if isinstance(e, ast.Name)]
        found = base.CallOp.literal_args(value, 1)
        if found is None:
            return None
        kwargs = found[1]
        axis = "columns" if kwargs.get("axis") == "columns" else "rows"
        options = {k: kwargs[k] for k in ("join", "sort") if k in kwargs}
        params = cls.Params(axis=axis, **options)
        return series.confirm(cls, params, inputs, output, stmt)


AGG_FUNCTIONS = (
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "count",
    "nunique",
    "first",
    "last",
    "std",
    "var",
)
"""The functions an aggregation row offers (any other pandas name can be typed)."""


class Aggregation(base.Params):
    column: str = Field(title=N_("Column"), json_schema_extra={"widget": "column"})
    func: str = Field("sum", title=N_("Function"), examples=list(AGG_FUNCTIONS))
    name: str | None = Field(
        None,
        title=N_("Result name"),
        description=N_("Empty: <column>_<function>"),
        json_schema_extra={"placeholder_format": "{column}_{func}"},
    )

    @property
    def output_name(self) -> str:
        return self.name or f"{self.column}_{self.func}"


def validate_aggregation_names(aggregations: list[Aggregation]) -> list[Aggregation]:
    seen: set[str] = set()
    for aggregation in aggregations:
        name = aggregation.output_name
        if name in seen:
            message = _("Two aggregations have the same result name: {name}")
            raise ValueError(str(message).format(name=name))
        seen.add(name)
    return aggregations


def last_of_each_name(params: Mapping[str, Any]) -> Mapping[str, Any]:
    """`params` of a file without aggregations whose result a later one replaced.

    Up to version 2.15.0 two aggregations could have the same result name: the second one won,
    in the place of the first.
    """
    aggregations = params.get("aggregations")
    if not isinstance(aggregations, list):
        return params
    named: dict[str, Any] = {}
    for item in aggregations:
        try:
            named[Aggregation.model_validate(item).output_name] = item
        except ValueError:
            return params  # refused as it is
    return {**params, "aggregations": list(named.values())}


class GroupByAggregate(base.Op):
    id = "groupby_aggregate"
    title = _("Group and aggregate")
    description = _("Group rows by key columns and aggregate other columns per group.")
    category = categories.RESHAPE
    icon = "mdi.group"

    class Params(base.Params):
        by: list[str] = Field(
            title=N_("Group by"), min_length=1, json_schema_extra={"widget": "columns"}
        )
        aggregations: list[Aggregation] = Field(title=N_("Aggregations"), min_length=1)
        dropna: bool = Field(True, title=N_("Drop missing keys"))
        sort: bool = Field(True, title=N_("Sort groups"))

        @field_validator("aggregations")
        @classmethod
        def _unique_aggregation_names(cls, aggregations: list[Aggregation]) -> list[Aggregation]:
            return validate_aggregation_names(aggregations)

    @classmethod
    def upgrade_params(cls, params: Mapping[str, Any]) -> Mapping[str, Any]:
        return last_of_each_name(params)

    @classmethod
    def _named(cls, params: Params) -> dict[str, tuple[str, str]]:
        return {a.output_name: (a.column, a.func) for a in params.aggregations}

    @classmethod
    def _groupby_kwargs(cls, params: Params) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"as_index": False}
        if not params.dropna:
            kwargs["dropna"] = False
        if not params.sort:
            kwargs["sort"] = False
        return kwargs

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        for aggregation in params.aggregations:
            values.check_decimal_mean(inputs[0], aggregation.column, aggregation.func)
        grouped = inputs[0].groupby(params.by, **cls._groupby_kwargs(params))
        return apply_named_agg(grouped, cls._named(params), params.by)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        gb = base.format_call(
            f"{inputs[0]}.groupby", [base.literal(params.by)], cls._groupby_kwargs(params)
        )
        call, rename = safe_named_agg(cls._named(params), params.by)
        indent = len(output) + len(gb) + 3
        if all(can_be_keyword(name) for name in call):
            agg = base.format_call(".agg", [], call, indent)
        else:
            agg = f".agg(**{base.literal(call)})"
        rename_code = f".rename(columns={base.literal(rename)})" if rename else ""
        line = f"{output} = {gb}{agg}{rename_code}"
        if "\n" in line or len(line) <= base.LINE_LENGTH:
            return line
        parts = [gb, agg]
        if rename_code:
            parts.append(rename_code)
        return f"{output} = (\n    " + "\n    ".join(parts) + "\n)"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        peeled = peel_named_agg(value)
        if peeled is None:
            return None
        value, rename = peeled
        assert isinstance(value.func, ast.Attribute)
        gb = value.func.value
        if not (
            isinstance(gb, ast.Call)
            and isinstance(gb.func, ast.Attribute)
            and gb.func.attr == "groupby"
            and isinstance(gb.func.value, ast.Name)
            and gb.func.value.id in bound
            and len(gb.args) == 1
        ):
            return None
        try:
            by = base.literal_value(gb.args[0])
            gb_kwargs = {kw.arg: base.literal_value(kw.value) for kw in gb.keywords}
            named: dict[str, Any] = {}
            for kw in value.keywords:
                if kw.arg is None:
                    named.update(base.literal_value(kw.value))
                else:
                    named[kw.arg] = base.literal_value(kw.value)
        except ValueError:
            return None
        if gb_kwargs.pop("as_index", True) is not False or set(gb_kwargs) - {"dropna", "sort"}:
            return None
        restored = result_rename(rename, named)
        if restored is None:
            return None
        aggregations = []
        for name, spec in restored.items():
            if not (isinstance(spec, tuple) and len(spec) == 2):  # noqa: PLR2004
                return None
            column, func = spec
            if not isinstance(column, str) or not isinstance(func, str):
                return None
            default = f"{column}_{func}"
            aggregations.append(
                Aggregation(column=column, func=func, name=None if name == default else name)
            )
        params = cls.Params(
            by=[by] if isinstance(by, str) else by,
            aggregations=aggregations,
            dropna=gb_kwargs.get("dropna", True),
            sort=gb_kwargs.get("sort", True),
        )
        # Only keep the match when regenerated code is the same statement. A rename onto a
        # group key, or a shorthand `.agg(a="sum")`, must stay custom code.
        return series.confirm(cls, params, (gb.func.value.id,), output, stmt)
