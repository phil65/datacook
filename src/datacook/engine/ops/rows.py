"""Row ops: filters, sort, head / tail, slice, top-k, sample, drop duplicates, reset index.

Filters: by an expression (`query`), by values (`isin`), by comparing with a value or a range
(typed values: `ops.scalars`).
"""

import ast
import operator
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import pydantic
from pydantic import Field
lazy import numpy as np
lazy import pandas as pd
lazy import pyarrow as pa

from datacook.engine import categories, frames
from datacook.engine.ops import base, expressions, scalars
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from datacook.engine.frames import Frame


class FilterRows(base.CallOp):
    id = "filter_rows"
    title = _("Filter rows")
    description = _("Keep the rows for which an expression is true (pandas query syntax).")
    category = categories.FILTER
    icon = "mdi.filter-outline"
    method = "query"
    expression_param = "expr"
    positional = ("expr",)

    class Params(base.Params):
        expr: str = Field(title=N_("Expression"), min_length=1, examples=["a > 0 and b == 'x'"])

        @pydantic.field_validator("expr")
        @classmethod
        def _only_table_values(cls, value: str) -> str:
            expressions.check(value)
            return value

    @classmethod
    def params_from_call(cls, args: list[Any], kwargs: dict[str, Any]) -> base.Params | None:
        if not expressions.is_safe(args[0] if args else kwargs.get("expr")):
            return None  # more than a filter on the table: kept as custom code
        return super().params_from_call(args, kwargs)

    @classmethod
    def apply_kwargs(cls, params: Params) -> dict[str, Any]:
        return expressions.empty_scope()

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> Any:
        """The `eval` result `query` selects with; None: leave it to `query` itself."""
        if frame.columns.has_duplicates:  # query's own resolution
            return None
        try:
            return frame.eval(params.expr, target=None, **cls.apply_kwargs(params))
        except NotImplementedError as e:
            if (hint := expressions.arrow_mod_hint(e)) is not None:
                raise base.OpError(hint) from e
            raise

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        """`df.query(expr)`; the rows of a large frame are selected in parallel."""
        frame = inputs[0]
        mask = cls._mask(params, frame)
        if mask is None:
            try:
                return super().apply(params, *inputs)
            except NotImplementedError as e:
                if (hint := expressions.arrow_mod_hint(e)) is not None:
                    raise base.OpError(hint) from e
                raise
        result = frames.mask_rows(frame, mask)
        if result is not None:
            return result
        try:  # what `query` does with other results (it aligns or raises)
            return frame.loc[mask]
        except ValueError:
            return frame[mask]

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        """The whole mask (errors as in `apply`), but only the first `n` matches are taken."""
        frame = inputs[0]
        mask = cls._mask(params, frame)
        return None if mask is None else frames.mask_head(frame, mask, n)


class SortRows(base.CallOp):
    id = "sort_rows"
    title = _("Sort rows")
    description = _("Sort rows by one or more columns.")
    category = categories.ROWS
    icon = "mdi.sort"
    method = "sort_values"

    class Params(base.Params):
        by: list[str] = Field(
            title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"}
        )
        ascending: bool | list[bool] = Field(True, title=N_("Ascending"))
        na_position: Literal["first", "last"] = Field("last", title=N_("Missing values"))
        kind: Literal["quicksort", "mergesort", "heapsort", "stable"] = Field(
            "quicksort", title=N_("Algorithm")
        )
        ignore_index: bool = Field(False, title=N_("Reset index"))

    @classmethod
    def _keys(cls, params: Params, frame: Frame) -> Frame | None:
        """The key columns on a 0..n-1 index; None: leave the sort to pandas itself."""
        by = params.by
        if (
            frame.columns.has_duplicates
            or not set(by) <= set(frame.columns)
            or len(set(by)) < len(by)
            or set(by) & set(frame.index.names)  # pandas checks label / level ambiguity
        ):
            return None
        return frame[by].set_axis(range(len(frame)))

    @classmethod
    def _order(cls, params: Params, keys: Frame) -> np.ndarray:
        """Row positions in sorted order (labels of `keys` are positions)."""
        return keys.sort_values(
            params.by,
            ascending=params.ascending,
            kind=params.kind,
            na_position=params.na_position,
        ).index.to_numpy()

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        """`df.sort_values(...)`; a large frame's rows are taken in parallel.

        The order comes from pandas itself (`sort_values` on the key columns only), so ties,
        missing values and `kind` behave exactly as in the generated code.
        """
        frame = inputs[0]
        keys = cls._keys(params, frame)
        if keys is None:
            return super().apply(params, *inputs)
        order = cls._order(params, keys)
        if (order == np.arange(len(order))).all():
            result = frame.copy(deep=False)
        else:
            result = frames.take_rows(frame, order)
        if params.ignore_index:
            result.index = range(len(result))
        return result

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        """The first `n` rows of the sort, taking only those rows.

        If the sort is stable (several keys, `kind="stable"` / `"mergesort"`, or an Arrow
        key: pandas sorts those with Arrow's stable sort), only the rows that can be among
        the first `n` are sorted: those whose first key is not past the `n`-th value of it
        (top-k, O(rows)). The order of a stable sort is a total order on (keys, position),
        so sorting that subset gives the same first rows as sorting everything. Otherwise
        (an unstable sort orders ties by the whole array) the full order is computed and
        only its head is taken.
        """
        frame = inputs[0]
        keys = cls._keys(params, frame)
        if keys is None or n < 0:
            return None
        ascending = params.ascending
        if isinstance(ascending, list) and len(ascending) != len(params.by):
            return None  # pandas raises: leave it to `apply`
        first = ascending if isinstance(ascending, bool) else ascending[0]
        candidates = None
        if _stable_sort(keys, params):
            candidates = frames.top_k_candidates(
                keys[params.by[0]], n, ascending=first, na_position=params.na_position
            )
        if candidates is None:
            order = cls._order(params, keys)[:n]
        else:
            order = cls._order(params, keys.take(candidates))[:n]
        result = frames.take_few(frame, order)
        if params.ignore_index:
            result.index = range(len(result))
        return result


def _stable_sort(keys: Frame, params: SortRows.Params) -> bool:
    """True if pandas' `sort_values` on `keys` orders ties by position (stable)."""
    if len(params.by) > 1 or params.kind in ("stable", "mergesort"):
        return True  # several keys: `lexsort_indexer` (stable)
    # one key: an Arrow array sorts with `pc.array_sort_indices` (stable), whatever `kind`
    return isinstance(keys[params.by[0]].array, pd.arrays.ArrowExtensionArray)


class Head(base.CallOp):
    id = "head"
    title = _("First rows")
    description = _("Keep the first n rows.")
    category = categories.ROWS
    icon = "mdi.format-vertical-align-top"
    method = "head"
    positional = ("n",)

    class Params(base.Params):
        n: int = Field(5, title=N_("Rows"))


class Sample(base.CallOp):
    id = "sample"
    title = _("Random sample")
    description = _(
        "Random rows (a fixed seed keeps the result stable when the node is recomputed)."
    )
    category = categories.ROWS
    icon = "mdi.dice-multiple-outline"
    method = "sample"
    always = ("random_state",)  # pandas' default is None (a new random draw every time)

    class Params(base.Params):
        n: int | None = Field(None, title=N_("Rows"), ge=0)
        frac: float | None = Field(None, title=N_("Fraction"), ge=0)
        replace: bool = Field(False, title=N_("With replacement"))
        random_state: int = Field(0, title=N_("Seed"))

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        """`df.sample(...)`; a large frame's rows are taken in parallel.

        The positions come from `sample` itself on a frame without columns of the same
        length (pandas draws them from the length, size, `replace` and seed only), so the
        rows are the same as in the generated code.
        """
        return frames.take_rows(inputs[0], cls._positions(params, inputs[0]))

    @classmethod
    def _positions(cls, params: Params, frame: Frame) -> np.ndarray:
        args, kwargs = cls.call_args(params)
        drawn = pd.DataFrame(index=pd.RangeIndex(len(frame))).sample(*args, **kwargs)
        return drawn.index.to_numpy()

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        """All positions are drawn (errors as in `apply`), the first `n` rows are taken."""
        if n < 0:
            return None
        return frames.take_few(inputs[0], cls._positions(params, inputs[0])[:n])


PREFIX_ROWS = 65_536
"""Rows a head-only "drop duplicates" checks first (then 4x more each time)."""
NARROW_PREFIX_ROWS = 4_096
"""The same for `keep="last"` / False (then 8x more each time)."""


class DropDuplicates(base.CallOp):
    id = "drop_duplicates"
    title = _("Drop duplicates")
    description = _("Remove duplicate rows (optionally compared on a subset of columns).")
    category = categories.ROWS
    icon = "mdi.content-duplicate"
    method = "drop_duplicates"

    class Params(base.Params):
        subset: list[str] | None = Field(
            None, title=N_("Columns"), json_schema_extra={"widget": "columns"}
        )
        keep: Literal["first", "last", False] = Field("first", title=N_("Keep"))
        ignore_index: bool = Field(False, title=N_("Reset index"))

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> pd.Series:
        """What `drop_duplicates` keeps: `~duplicated(subset, keep)` (pandas does the same)."""
        return ~frame.duplicated(subset=params.subset, keep=params.keep)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        """`df.drop_duplicates(...)`; a large frame's rows are selected in parallel."""
        frame = inputs[0]
        if frame.empty:  # pandas returns it unchanged (no `ignore_index` either)
            return super().apply(params, *inputs)
        result = frames.mask_rows(frame, cls._mask(params, frame))
        if result is None:
            return super().apply(params, *inputs)
        if params.ignore_index:
            result.index = range(len(result))
        return result

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        """The first `n` kept rows.

        `keep="first"`: whether a row is kept depends on the rows before it only, so a
        growing prefix of the frame is checked until it has `n` kept rows. `keep="last"` /
        False: whether a row is kept depends on the rows equal to it, so a growing prefix
        is checked together with the rows that can equal one of its rows
        (`_prefix_kept_last`). Otherwise the whole frame is checked and only the first `n`
        kept rows are taken.
        """
        frame = inputs[0]
        if frame.empty or n < 0:
            return None
        result = None
        if params.keep == "first":
            length = max(4 * n, PREFIX_ROWS)
            while length < len(frame):
                kept = np.flatnonzero(cls._mask(params, frame.iloc[:length]).to_numpy())
                if len(kept) >= n:
                    result = frames.take_few(frame, kept[:n])
                    break
                length *= 4
        else:
            kept = cls._prefix_kept_last(params, frame, n)
            if kept is not None:
                result = frames.take_few(frame, kept[:n])
        if result is None:
            result = frames.mask_head(frame, cls._mask(params, frame), n)
        if result is not None and params.ignore_index:
            result.index = range(len(result))
        return result

    @classmethod
    def _prefix_kept_last(cls, params: Params, frame: Frame, n: int) -> np.ndarray | None:
        """Positions of at least `n` kept rows of a prefix (`keep="last"` / False); else None.

        Every row equal to a prefix row has, in each compared column, a value that occurs in
        the prefix (or a missing value). Those rows (found with `isin`, a cheap pass over the
        frame) plus the prefix are checked with `duplicated`, in frame order: for the prefix
        rows that gives the same answer as checking the whole frame. Only columns whose
        `isin` equality is plainly `duplicated`'s narrow the rows down (integers, booleans,
        Arrow strings, timestamps, dates); floats and objects, whose equality has special
        cases (0.0 / -0.0, NaN, 1 == 1.0 == True), are compared but not narrowed on. None:
        no such column, or too many candidates to save time (then the whole frame is
        checked).
        """
        columns = list(frame.columns) if params.subset is None else params.subset
        valid = (
            bool(columns)
            and not frame.columns.has_duplicates
            and set(columns) <= set(frame.columns)
        )
        narrowing = [c for c in columns if _exact_isin(frame[c].dtype)] if valid else []
        if not narrowing:
            return None  # pandas' own handling (and errors), or no column narrows
        length = max(4 * n, NARROW_PREFIX_ROWS)
        limit = len(frame) // 8  # more candidates: little to save, check the whole frame
        while length < len(frame):
            prefix = [(c, frame[c].iloc[:length].dropna().unique()) for c in narrowing]
            tail = frame.iloc[max(length, len(frame) - NARROW_PREFIX_ROWS * 16) :]
            if _maybe_equal(tail, prefix).mean() * (len(frame) - length) > limit:
                return None  # estimated from the last rows first (cheap)
            candidates = _maybe_equal(frame, prefix)
            candidates[:length] = True
            positions = np.flatnonzero(candidates)
            if len(positions) > limit:
                return None
            subset = frames.take_rows(frame[columns], positions)
            duplicated = subset.duplicated(keep=params.keep).to_numpy(dtype=bool)
            kept = positions[(positions < length) & ~duplicated]
            if len(kept) >= n:
                return kept
            # e.g. keep="last": the first rows are rarely the last of their values
            needed = length * n // max(len(kept), 1) + 1
            if not len(kept) or len(positions) * needed / length > limit:
                return None
            length = 2 * max(needed, length)
        return None


def _maybe_equal(frame: Frame, prefix: Sequence[tuple[str, Any]]) -> np.ndarray:
    """Rows whose values (or missing values) all occur in the prefix's `(column, values)`."""
    mask = np.ones(len(frame), dtype=bool)
    for column, values in prefix:
        col = frame[column]
        mask &= (col.isin(values) | col.isna()).to_numpy(dtype=bool)
    return mask


def _exact_isin(dtype: Any) -> bool:
    """Whether `Series.isin` matches the values `duplicated` treats as equal."""
    if isinstance(dtype, pd.ArrowDtype):
        t = dtype.pyarrow_dtype
        return any(
            check(t)
            for check in (
                pa.types.is_integer,
                pa.types.is_boolean,
                pa.types.is_string,
                pa.types.is_large_string,
                pa.types.is_timestamp,
                pa.types.is_date,
            )
        )
    if isinstance(dtype, pd.StringDtype):
        return dtype.storage == "pyarrow"
    if isinstance(dtype, np.dtype):
        return dtype.kind in "iubM"
    return isinstance(
        dtype,
        (
            pd.Int64Dtype,
            pd.Int32Dtype,
            pd.Int16Dtype,
            pd.Int8Dtype,
            pd.UInt64Dtype,
            pd.UInt32Dtype,
            pd.UInt16Dtype,
            pd.UInt8Dtype,
            pd.BooleanDtype,
        ),
    )


class Tail(Head):
    id = "tail"
    title = _("Last rows")
    description = _("Keep the last n rows.")
    icon = "mdi.format-vertical-align-bottom"
    method = "tail"


class NLargest(base.CallOp):
    id = "nlargest"
    column_kinds = ("number", "datetime", "timedelta")
    title = _("Largest values")
    description = _("Keep the n rows with the largest values in the given columns.")
    category = categories.FILTER
    icon = "mdi.sort-numeric-descending"
    method = "nlargest"
    positional = ("n",)

    class Params(base.Params):
        n: int = Field(5, title=N_("Rows"), ge=0)
        columns: list[str] = Field(
            title=N_("Columns"), min_length=1, json_schema_extra={"widget": "columns"}
        )
        keep: Literal["first", "last", "all"] = Field("first", title=N_("Ties"))

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        assert cls.method is not None
        frame = inputs[0]
        cols = list(dict.fromkeys(params.columns))
        args, kwargs = cls.call_args(params)
        ranked = frame[cols].reset_index(drop=True).rank(method="min")
        picked = getattr(ranked, cls.method)(*args, **kwargs)
        return frame.iloc[picked.index]

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        cols = base.literal(list(dict.fromkeys(params.columns)))
        args, kwargs = cls.call_args(params)
        call = base.format_call(
            f'{frame}[{cols}].reset_index(drop=True).rank(method="min").{cls.method}',
            [base.literal(a) for a in args],
            kwargs,
        )
        return f"{output} = {frame}.iloc[{call}.index]"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        if (plain := super().from_code(stmt, bound)) is not None:
            return plain
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        match value:
            case ast.Subscript(
                value=ast.Attribute(value=ast.Name(id=frame), attr="iloc"),
                slice=ast.Attribute(
                    value=ast.Call(
                        func=ast.Attribute(
                            value=ast.Call(
                                func=ast.Attribute(
                                    value=ast.Call(
                                        func=ast.Attribute(
                                            value=ast.Subscript(value=ast.Name(id=key_frame)),
                                            attr="reset_index",
                                        ),
                                        args=[],
                                        keywords=[
                                            ast.keyword(arg="drop", value=ast.Constant(value=True))
                                        ],
                                    ),
                                    attr="rank",
                                ),
                                args=[],
                                keywords=[
                                    ast.keyword(arg="method", value=ast.Constant(value="min"))
                                ],
                            ),
                            attr=method,
                        ),
                        args=call_args,
                        keywords=call_kws,
                    ),
                    attr="index",
                ),
            ) if frame in bound and key_frame == frame and method == cls.method:
                pass
            case _:
                return None
        synthetic = ast.Assign(
            targets=[ast.Name(id=output, ctx=ast.Store())],
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id=frame, ctx=ast.Load()), attr=cls.method, ctx=ast.Load()
                ),
                args=call_args,
                keywords=call_kws,
            ),
        )
        ast.copy_location(synthetic, stmt)
        matched = super().from_code(synthetic, bound)
        if matched is None or not isinstance(matched.params, cls.Params):
            return None
        expected = cls.to_code(matched.params, [frame], output)
        return matched if base.same_block([stmt], expected) else None


class NSmallest(NLargest):
    id = "nsmallest"
    column_kinds = ("number", "datetime", "timedelta")
    title = _("Smallest values")
    description = _("Keep the n rows with the smallest values in the given columns.")
    icon = "mdi.sort-numeric-ascending"
    method = "nsmallest"


class SliceRows(base.Op):
    id = "slice_rows"
    title = _("Slice rows")
    description = _(
        "Keep rows by position: from start (inclusive) to stop (exclusive), every n-th row."
    )
    category = categories.ROWS
    icon = "mdi.table-split-cell"

    class Params(base.Params):
        start: int | None = Field(None, title=N_("Start"))
        stop: int | None = Field(None, title=N_("Stop"))
        step: int | None = Field(None, title=N_("Every n-th row"), ge=1)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        return inputs[0].iloc[params.start : params.stop : params.step]

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        start, stop = ("" if v is None else str(v) for v in (params.start, params.stop))
        index = f"{start}:{stop}" if params.step is None else f"{start}:{stop}:{params.step}"
        return f"{output} = {inputs[0]}.iloc[{index}]"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Attribute)
            and value.value.attr == "iloc"
            and isinstance(value.value.value, ast.Name)
            and (frame := value.value.value.id) in bound
            and isinstance(index := value.slice, ast.Slice)
        ):
            return None
        try:
            start, stop, step = (
                None if node is None else base.literal_value(node)
                for node in (index.lower, index.upper, index.step)
            )
        except ValueError:
            return None
        return base.Match(cls.Params(start=start, stop=stop, step=step), (frame,), output)


class TypedValues(base.Params):
    """Params with typed values (`ops.scalars`): plain literals or dates / times / durations."""

    @pydantic.model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        """Dates, times and durations in their canonical text (the code reads back the same)."""
        value_type = data.get("value_type", "value") if isinstance(data, dict) else "value"
        if value_type not in scalars.TYPED:
            return data  # plain values, or an unknown type: pydantic's own error
        assert isinstance(data, dict)
        fields = [f for f in _VALUE_FIELDS if f in data]
        updates: dict[str, Any] = {}
        for name in fields:
            value = data[name]
            if isinstance(value, (list, tuple)):
                updates[name] = scalars.normalize_all(value, value_type)
            else:
                updates[name] = scalars.normalize(value, value_type)
        return {**data, **updates}


_VALUE_FIELDS = ("values", "value", "left", "right")
"""Param names holding typed values (`TypedValues`)."""


def _compared_column(field: str, values: Mapping[str, Any]) -> list[str] | None:
    """`Op.value_columns` of the filters that compare one column."""
    return [column] if field in _VALUE_FIELDS and (column := values.get("column")) else None


def _column_field() -> Any:
    return Field(title=N_("Column"), json_schema_extra={"widget": "column"})


def filtered(frame: Frame, mask: pd.Series) -> Frame:
    """`frame[mask]` (missing values in the mask count as False)."""
    result = frames.mask_rows(frame, mask)
    return frame[mask] if result is None else result


def _frame_mask(value: ast.expr, bound: Mapping[str, Any]) -> tuple[str, ast.expr] | None:
    """`(frame, mask)` of `frame[mask]` on a bound frame variable."""
    if not (
        isinstance(value, ast.Subscript)
        and isinstance(value.value, ast.Name)
        and value.value.id in bound
    ):
        return None
    return value.value.id, value.slice


def _column_of(node: ast.expr, frame: str) -> str | None:
    """`"x"` of `frame["x"]`, else None."""
    if not (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == frame
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return None
    return node.slice.value


class FilterIsIn(base.Op):
    """`df[df["x"].isin([1, 2])]`: rows whose value is in a list.

    With nanoseconds: `.isin(pd.to_datetime([pd.Timestamp("..."), ...]))`. For Arrow columns
    pandas makes an array with microseconds from a plain list, which cuts them.
    """

    id = "filter_isin"
    title = _("Filter by values")
    description = _("Keep the rows whose value in a column is one of the given values.")
    category = categories.FILTER
    icon = "mdi.filter-variant-plus"

    class Params(TypedValues):
        column: str = _column_field()
        values: list[scalars.Scalar] = Field(title=N_("Values"), min_length=1)
        invert: bool = Field(False, title=N_("Keep the other rows"))
        value_type: scalars.ValueType = scalars.value_type_field()

    @classmethod
    def _to_datetime(cls, params: Params) -> dict[str, Any] | None:
        """The keywords of `pd.to_datetime` for values with nanoseconds, else None."""
        if params.value_type != "timestamp":
            return None
        stamps = [pd.Timestamp(str(v)) for v in params.values]
        zoned = {s.tzinfo is not None for s in stamps}
        if len(zoned) > 1 or not any(s.nanosecond for s in stamps):
            return None
        return {"utc": True} if zoned == {True} else {}

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        return (*cls.imports, *scalars.imports(params.value_type))

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> pd.Series:
        values: Any = [scalars.python_value(v, params.value_type) for v in params.values]
        if (kwargs := cls._to_datetime(params)) is not None:
            values = pd.to_datetime(values, **kwargs)
        mask = frame[params.column].isin(values)
        return ~mask if params.invert else mask

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        return filtered(inputs[0], cls._mask(params, inputs[0]))

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        frame = inputs[0]
        return frames.mask_head(frame, cls._mask(params, frame), n)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        values = f"[{', '.join(scalars.code(v, params.value_type) for v in params.values)}]"
        if (kwargs := cls._to_datetime(params)) is not None:
            values = f"pd.to_datetime({values}{', utc=True' if kwargs else ''})"
        mask = f"{frame}[{base.literal(params.column)}].isin({values})"
        return f"{output} = {frame}[{'~' if params.invert else ''}{mask}]"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        found = _frame_mask(value, bound)
        if found is None:
            return None
        frame, mask = found
        invert = isinstance(mask, ast.UnaryOp) and isinstance(mask.op, ast.Invert)
        if isinstance(mask, ast.UnaryOp):
            if not invert:
                return None
            mask = mask.operand
        if not (
            isinstance(mask, ast.Call)
            and isinstance(mask.func, ast.Attribute)
            and mask.func.attr == "isin"
            and (column := _column_of(mask.func.value, frame)) is not None
            and len(mask.args) == 1
            and not mask.keywords
        ):
            return None
        items, to_datetime = mask.args[0], None
        if (
            isinstance(items, ast.Call)
            and base.dotted_name(items.func) == "pd.to_datetime"
            and len(items.args) == 1
        ):
            try:
                to_datetime = {str(kw.arg): base.literal_value(kw.value) for kw in items.keywords}
            except ValueError:
                return None
            items = items.args[0]
        if not isinstance(items, (ast.List, ast.Tuple)):
            return None
        try:
            values, value_type = scalars.from_nodes(items.elts)
        except ValueError:
            return None
        params = cls.Params(column=column, values=values, invert=invert, value_type=value_type)
        if cls._to_datetime(params) != to_datetime:
            return None  # a plain list with nanoseconds: other rows than the step's
        return base.Match(params, (frame,), output)


type Comparison = Literal["==", "!=", "<", "<=", ">", ">="]

COMPARISONS: Mapping[Comparison, Callable[[Any, Any], Any]] = MappingProxyType({
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
})
AST_COMPARISONS: Mapping[type[ast.cmpop], Comparison] = MappingProxyType({
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
})
COMPARISON_SIGNS: Mapping[Comparison, str] = MappingProxyType({
    "==": "=",
    "!=": "≠",
    "<": "<",
    "<=": "≤",
    ">": ">",
    ">=": "≥",
})
"""How the comparisons read (form labels, step names)."""


class FilterCompare(base.Op):
    """`df[df["price"] >= 12.5]`: rows whose value compares with one value.

    Missing values as in pandas: in Arrow columns a comparison with them is missing, so their
    rows are dropped (also for `!=`; "Filter by values" with "Keep the other rows" keeps
    them); in NumPy and category columns `!=` is true for them.
    """

    id = "filter_compare"
    title = _("Filter by comparison")
    description = _(
        "Keep the rows whose value in a column is equal to, different from, less or greater "
        "than a value (numbers, text, dates, times, durations)."
    )
    category = categories.FILTER
    icon = "mdi.code-greater-than-or-equal"

    class Params(TypedValues):
        column: str = _column_field()
        comparison: Comparison = Field(
            "==",
            title=N_("Comparison"),
            json_schema_extra={"mapping": dict(COMPARISON_SIGNS)},
        )
        value: scalars.Scalar = Field(title=N_("Value"))
        value_type: scalars.ValueType = scalars.value_type_field()

    @classmethod
    def value_columns(cls, field: str, values: Mapping[str, Any]) -> Sequence[str] | None:
        return _compared_column(field, values)

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        return (*cls.imports, *scalars.imports(params.value_type))

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> pd.Series:
        value = scalars.python_value(params.value, params.value_type)
        return COMPARISONS[params.comparison](frame[params.column], value)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        return filtered(inputs[0], cls._mask(params, inputs[0]))

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        frame = inputs[0]
        return frames.mask_head(frame, cls._mask(params, frame), n)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        column = f"{frame}[{base.literal(params.column)}]"
        value = scalars.code(params.value, params.value_type)
        return f"{output} = {frame}[{column} {params.comparison} {value}]"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        found = _frame_mask(value, bound)
        if found is None:
            return None
        frame, mask = found
        if not (
            isinstance(mask, ast.Compare)
            and len(mask.ops) == 1
            and type(mask.ops[0]) in AST_COMPARISONS
            and (column := _column_of(mask.left, frame)) is not None
        ):
            return None
        try:
            typed, value_type = scalars.from_node(mask.comparators[0])
        except ValueError:
            return None
        params = cls.Params(
            column=column,
            comparison=AST_COMPARISONS[type(mask.ops[0])],
            value=typed,
            value_type=value_type,
        )
        return base.Match(params, (frame,), output)


type Inclusive = Literal["both", "neither", "left", "right"]


class FilterBetween(base.Op):
    """`df[df["price"].between(3, 12.5)]`: rows whose value lies in a range."""

    id = "filter_between"
    title = _("Filter by range")
    description = _(
        "Keep the rows whose value in a column lies between two values "
        "(numbers, text, dates, times, durations)."
    )
    category = categories.FILTER
    icon = "mdi.arrow-expand-horizontal"

    class Params(TypedValues):
        column: str = _column_field()
        left: scalars.Scalar = Field(title=N_("From"))
        right: scalars.Scalar = Field(title=N_("To"))
        inclusive: Inclusive = Field(
            "both",
            title=N_("Include"),
            json_schema_extra={
                "mapping": {
                    "both": N_("both ends"),
                    "left": N_("only the start"),
                    "right": N_("only the end"),
                    "neither": N_("neither end"),
                },
            },
        )
        value_type: scalars.ValueType = scalars.value_type_field()

    @classmethod
    def value_columns(cls, field: str, values: Mapping[str, Any]) -> Sequence[str] | None:
        return _compared_column(field, values)

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        return (*cls.imports, *scalars.imports(params.value_type))

    @classmethod
    def _mask(cls, params: Params, frame: Frame) -> pd.Series:
        left, right = (
            scalars.python_value(v, params.value_type) for v in (params.left, params.right)
        )
        return frame[params.column].between(left, right, inclusive=params.inclusive)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        return filtered(inputs[0], cls._mask(params, inputs[0]))

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        frame = inputs[0]
        return frames.mask_head(frame, cls._mask(params, frame), n)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        frame = inputs[0]
        args = [scalars.code(v, params.value_type) for v in (params.left, params.right)]
        kwargs = {} if params.inclusive == "both" else {"inclusive": params.inclusive}
        func = f"{frame}[{base.literal(params.column)}].between"
        mask = base.format_call(func, args, kwargs, len(output) + len(frame) + 4)
        return f"{output} = {frame}[{mask}]"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        found = _frame_mask(value, bound)
        if found is None:
            return None
        frame, mask = found
        if not (
            isinstance(mask, ast.Call)
            and isinstance(mask.func, ast.Attribute)
            and mask.func.attr == "between"
            and (column := _column_of(mask.func.value, frame)) is not None
            and len(mask.args) == 2  # noqa: PLR2004
        ):
            return None
        options: dict[str, Any] = {}
        for kw in mask.keywords:
            if kw.arg != "inclusive" or not isinstance(kw.value, ast.Constant):
                return None
            options["inclusive"] = kw.value.value
        try:
            values, value_type = scalars.from_nodes(mask.args)
        except ValueError:
            return None
        params = cls.Params(
            column=column,
            left=values[0],
            right=values[1],
            value_type=value_type,
            **options,
        )
        return base.Match(params, (frame,), output)


class ResetIndex(base.CallOp):
    id = "reset_index"
    title = _("Reset index")
    description = _("Number the rows 0, 1, 2, ...; the old index becomes columns or is dropped.")
    category = categories.ROWS
    icon = "mdi.format-list-numbered"
    method = "reset_index"

    class Params(base.Params):
        drop: bool = Field(False, title=N_("Drop the old index"))
