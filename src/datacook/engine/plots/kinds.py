"""Built-in plot kinds (entry point group `datacook.plots`).

Line, scatter, histogram, bar, box, heatmap. Generated code uses the pandas plotting API
or matplotlib's `Axes` directly (box, heatmap), one figure per plot:

    fig, ax = plt.subplots()
    df.plot.line(x="time", y=["price"], ax=ax)

`prepare` computes what that code would draw, reduced to the view (`reduce`).

Colour by a column (line, scatter: `color`): the `groups` most frequent values of the
column get a series each (matplotlib colours `C0`, `C1`, ...), in the order of
`value_counts()`; the other values and nulls are "other" (grey; scatter only: a line
through unrelated rows would mean nothing). The generated code loops over the groups:

    top = df["sensor"].value_counts().index[:8]
    for i, name in enumerate(top):
        df[df["sensor"].isin([name])].plot.scatter(..., color=f"C{i}", label=name, ax=ax)
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

from pydantic import Field, model_validator
lazy import numpy as np

from datacook.engine.ops.base import format_call, literal
from datacook.engine.plots import reduce
from datacook.engine.plots.base import (
    BinsLayer,
    BoxLayer,
    CategoryLayer,
    DensityLayer,
    GroupDensityLayer,
    MatrixLayer,
    PlotData,
    PlotKind,
    PlotParams,
    View,
    XYLayer,
    dtype_kind,
    is_bool,
    pick,
)
from datacook.i18n import N_, _
lazy from datacook.engine import frames


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.frames import AxisKind
    from datacook.engine.plots.base import PlotSource


class _Raw:
    """Code inserted as is by `format_call` (`literal` falls back to `repr`)."""

    __slots__ = ("code",)

    def __init__(self, code: str) -> None:
        self.code = code

    def __repr__(self) -> str:
        return self.code


AX = _Raw("ax")


def _figure(call: str) -> str:
    return f"fig, ax = plt.subplots()\n{call}"


def _expand(bounds: tuple[float, float] | None) -> tuple[float, float]:
    """Bounds with a non-zero span (a constant column still gets an axis)."""
    if bounds is None:
        return 0.0, 1.0
    lo, hi = bounds
    return (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)


OTHER = "other"
"""Label of the rest of a colour grouping (other values and nulls)."""

MAX_GROUPS = 10
"""Most colour groups: matplotlib's default cycle (tab10) has ten colours."""


def _color_field() -> Any:
    return Field(
        None,
        title=N_("Colour by"),
        description=N_("A category column: one colour per value (the most frequent ones)."),
        json_schema_extra={"widget": "column"},
    )


def _groups_field() -> Any:
    return Field(
        8,
        ge=1,
        le=MAX_GROUPS,
        title=N_("Colour groups"),
        description=N_("Values of the colour column with their own colour; the rest is other."),
    )


_COLOR_I = 'f"C{i}"'
"""The loop's colour: matplotlib's i-th cycle colour (the dock's palette is the same)."""


def _grouped_code(
    var: str, color: str, top: int, method: str, args: str, *, other: bool
) -> list[str]:
    """Statements plotting `<rows>.plot.<method>(<args>, ...)` once per colour group.

    Pieces are joined with f-strings, not `str.format`: `args` holds column names, which
    may contain braces.
    """
    col = literal(color)

    def call(rows: str, color: str, label: str) -> str:
        return f"{rows}.plot.{method}({args}, color={color}, label={label}, ax=ax)"

    group = call(f"{var}[{var}[{col}].isin([name])]", _COLOR_I, "name")
    lines = [
        f"top = {var}[{col}].value_counts().index[:{top}]",
        "for i, name in enumerate(top):",
        f"    {group}",
    ]
    if other:
        rest = call("rest", '"0.6"', literal(OTHER))
        lines += [f"rest = {var}[~{var}[{col}].isin(top)]", "if len(rest):", f"    {rest}"]
    return lines


def _union(ranges: Sequence[tuple[float, float] | None]) -> tuple[float, float] | None:
    found = [r for r in ranges if r is not None]
    if not found:
        return None
    return min(r[0] for r in found), max(r[1] for r in found)


class LinePlot(PlotKind):
    id = "line"
    title = _("Line")
    description = _("One line per value column over a sorted x column or the row number.")
    icon = "mdi.chart-line"
    primary = "y"
    zoomable = True
    MAX_UNSORTED: ClassVar[int] = 20_000
    """Unsorted x (no pixel buckets possible): at most this many points (every k-th row).

    Each segment of such a line can cross the whole plot: pyqtgraph paints 20,000 in ~0.14 s,
    200,000 took 0.4-0.6 s per repaint and zoom (`docs/design/large-data.md`).
    """

    class Params(PlotParams):
        y: list[str] = Field(
            min_length=1, title=N_("Values"), json_schema_extra={"widget": "columns"}
        )
        x: str | None = Field(
            None,
            title=N_("X axis (empty: row number)"),
            json_schema_extra={"widget": "column"},
        )
        color: str | None = _color_field()
        groups: int = _groups_field()

        @model_validator(mode="after")
        def _one_value_per_colour(self) -> Self:
            if self.color is not None and len(self.y) != 1:
                msg = "colour by a column needs exactly one value column"
                raise ValueError(msg)
            return self

    @classmethod
    def accepts(cls, dtype: str) -> bool:
        return dtype_kind(dtype) != "other" and not is_bool(dtype)

    @classmethod
    def prepare(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        if params.x is None:
            x, x_kind = source.row_numbers(), "number"
            x_bounds = (0.0, float(max(source.rows - 1, 0)))
        else:
            x, x_kind = source.values(params.x)
            x_bounds = source.range(params.x)
        for column in params.y:
            if is_bool(str(source.frame[column].dtype)):
                msg = f"{column!r} is boolean: use a bar chart for its counts"
                raise TypeError(msg)
        if params.color is not None:
            ordered = source.is_sorted(params.x)
            return cls._prepare_groups(params, source, view, x, x_kind, x_bounds, ordered)
        raw = _raw(source.rows * len(params.y), view)
        ordered = raw or source.is_sorted(params.x)
        layers = []
        methods = set()
        shown = 0
        strided = _Strided()
        y_kinds: set[AxisKind] = set()
        for column in params.y:
            y, col_kind = source.values(column)
            y_kinds.add(col_kind)
            if len(y_kinds) > 1:
                msg = "cannot combine numeric and date / time columns on the y axis"
                raise TypeError(msg)
            if raw:  # the GPU renderer draws every row: no copies, the memoized columns
                red = reduce.Reduced(x, y, len(x))
            elif ordered:
                red = reduce.minmax_line(x, y, max(view.width, 1), view.x_range)
            else:
                red = reduce.stride(x, y, cls.MAX_UNSORTED)
            methods.add(red.method)
            shown += len(red.x)
            strided.add(red)
            layers.append(XYLayer(column, red.x, red.y, "line"))
        y_kind: AxisKind = next(iter(y_kinds))
        return PlotData(
            tuple(layers),
            x_label=params.x or str(_("row")),
            y_label=", ".join(params.y),
            x_kind=x_kind,
            y_kind=y_kind,
            x_bounds=_expand(x_bounds),
            y_bounds=_expand(_union([source.range(c) for c in params.y])),
            rows=source.rows,
            note=_RAW_NOTE() if raw else _line_note(methods, strided),
            points=shown,
            exact=raw,
        )

    @classmethod
    def _prepare_groups(
        cls,
        params: Params,
        source: PlotSource,
        view: View,
        x: np.ndarray,
        x_kind: AxisKind,
        x_bounds: tuple[float, float] | None,
        ordered: bool,
    ) -> PlotData:
        """One line per colour group; the rows of a group are gathered for the view only.

        Sorted x: the view's rows are one slice `[start, stop)` of the frame, and each
        group's (ascending) row numbers are cut to that slice plus one row on each side,
        so a zoomed view gathers only what it shows. Unsorted x: per group, min / max
        buckets if the group's own x is sorted (long data sorted by group, then time),
        else every k-th row.
        """
        assert params.color is not None
        groups = source.groups(params.color, params.groups)
        column = params.y[0]
        y, y_kind = source.values(column)
        start, stop = 0, len(x)
        if ordered and view.x_range is not None:
            start = int(np.searchsorted(x, view.x_range[0], side="left"))
            stop = int(np.searchsorted(x, view.x_range[1], side="right"))
        layers = []
        methods: set[str] = set()
        shown = 0
        strided = _Strided()
        width = max(view.width, 1)
        group_rows = source.group_rows(params.color, params.groups)
        raw = _raw(source.rows - len(group_rows.other), view)
        for label, members in zip(groups.labels, group_rows.members, strict=True):
            rows = members
            if raw:
                red = reduce.Reduced(x[rows], y[rows], len(rows))
                shown += len(red.x)
                layers.append(XYLayer(label, red.x, red.y, "line"))
                continue
            if ordered:
                lo = max(int(np.searchsorted(members, start)) - 1, 0)
                hi = min(int(np.searchsorted(members, stop)) + 1, len(members))
                rows = members[lo:hi]
            xs, ys = x[rows], y[rows]
            if ordered or reduce.is_sorted(xs):
                red = reduce.minmax_line(xs, ys, width, view.x_range)
            else:
                red = reduce.stride(xs, ys, cls.MAX_UNSORTED // len(groups.labels))
            methods.add(red.method)
            shown += len(red.x)
            strided.add(red)
            layers.append(XYLayer(label, red.x, red.y, "line"))
        notes = [_line_note(methods, strided)] if any(methods) else []
        if raw:
            notes = [_RAW_NOTE()]
        if len(group_rows.other):
            text = str(_("{rows:,} rows in other groups not drawn"))
            notes.append(text.format(rows=len(group_rows.other)))
        return PlotData(
            tuple(layers),
            x_label=params.x or str(_("row")),
            y_label=column,
            x_kind=x_kind,
            y_kind=y_kind,
            x_bounds=_expand(x_bounds),
            y_bounds=_expand(source.range(column)),
            rows=source.rows,
            note=", ".join(notes),
            points=shown,
            exact=raw,
        )

    @classmethod
    def to_code(cls, params: Params, var: str) -> str:
        # pandas moves the x column into the index first: it is no value column any more
        both = params.x in params.y
        x = f"{var}.set_index({literal(params.x)}, drop=False)" if both else var
        if params.color is not None:
            lines = ["fig, ax = plt.subplots()"]
            if params.x is None:  # the row number: an index that sorts / filters kept
                lines.append(f"rows = {var}.reset_index(drop=True)")
                var = "rows"
            elif both:
                lines.append(f"rows = {x}")
                var = "rows"
            kwargs: dict[str, Any] = {} if params.x is None or both else {"x": params.x}
            kwargs |= {"y": params.y[0]}
            args = ", ".join(f"{k}={literal(v)}" for k, v in kwargs.items())
            lines += _grouped_code(var, params.color, params.groups, "line", args, other=False)
            return "\n".join(lines)
        # no x: `prepare` draws over the row number, not over a sorted / filtered index
        kwargs: dict[str, Any] = {} if params.x is None or both else {"x": params.x}
        kwargs |= {"y": list(params.y)}
        kwargs |= {"use_index": False} if params.x is None else {}
        kwargs |= {"ax": AX}
        return _figure(format_call(f"{x}.plot.line", [], kwargs))

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        non_bool = [(name, dtype) for name, dtype in columns if not is_bool(dtype)]
        x = pick(non_bool, "time")
        y = pick(non_bool, "number", prefer=selected, skip=[x] if x else ())
        return {k: v for k, v in {"x": x, "y": [y] if y else None}.items() if v is not None}


def _raw(points: int, view: View) -> bool:
    """Hand over every row: the renderer draws up to `view.raw_points` itself (GPU)."""
    return 0 < points <= view.raw_points


def _RAW_NOTE() -> str:  # noqa: N802
    return str(_("every row, drawn by the GPU"))


@dataclass(slots=True)
class _Strided:
    """Points drawn / rows behind them of the lines reduced to every k-th row."""

    shown: int = 0
    rows: int = 0

    def add(self, red: reduce.Reduced) -> None:
        if red.method == "stride":
            self.shown += len(red.x)
            self.rows += red.source_rows


def _line_note(methods: set[str], strided: _Strided) -> str:
    note = {
        "minmax": str(_("min / max per pixel")),
        "stride": str(
            _("x is not sorted: {shown:,} of {rows:,} rows drawn, sort by x for the full line")
        ).format(shown=strided.shown, rows=strided.rows),
    }
    return ", ".join(note[m] for m in sorted(methods) if m)


class ScatterPlot(PlotKind):
    id = "scatter"
    title = _("Scatter")
    description = _(
        "One point per row; with more points than the limit, points per pixel (density)."
    )
    icon = "mdi.chart-scatter-plot"
    primary = "y"
    zoomable = True

    class Params(PlotParams):
        x: str = Field(title=N_("X axis"), json_schema_extra={"widget": "column"})
        y: str = Field(title=N_("Y axis"), json_schema_extra={"widget": "column"})
        max_points: int = Field(
            20_000,
            ge=1,
            title=N_("Points before density"),
            description=N_("More points in view than this: drawn as points per pixel."),
        )
        color: str | None = _color_field()
        groups: int = _groups_field()

    @classmethod
    def accepts(cls, dtype: str) -> bool:
        return dtype_kind(dtype) != "other" and not is_bool(dtype)

    @classmethod
    def prepare(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        for column in (params.x, params.y):
            if is_bool(str(source.frame[column].dtype)):
                msg = f"{column!r} is boolean: use a bar chart for its counts"
                raise TypeError(msg)
        if params.color is not None:
            return cls._prepare_groups(params, source, view)
        x, x_kind = source.values(params.x)
        y, y_kind = source.values(params.y)
        x_bounds = _expand(source.range(params.x))
        y_bounds = _expand(source.range(params.y))
        x_range = view.x_range or x_bounds
        y_range = view.y_range or y_bounds
        whole = view.x_range is None and view.y_range is None
        visible = source.rows if whole else reduce.count_in_range(x, y, x_range, y_range)
        note = ""
        layer: XYLayer | DensityLayer
        raw = _raw(source.rows, view)
        if raw:  # every row, also for a zoomed view: a zoom needs no new prepare
            layer, points, note = XYLayer(params.y, x, y, "markers"), len(x), _RAW_NOTE()
        elif visible <= max(params.max_points, view.raw_points):
            if whole:
                xs, ys = x, y
            else:  # few points: one full-length mask is fine
                mask = reduce.in_range(x, y, x_range, y_range)
                xs, ys = x[mask], y[mask]
            layer, points = XYLayer(params.y, xs, ys, "markers"), len(xs)
        else:
            w, h = max(view.width, 1), max(view.height, 1)
            grid = reduce.density(x, y, w, h, x_range, y_range)
            layer = DensityLayer(params.y, grid.counts, grid.x_range, grid.y_range)
            points = grid.counts.size
            note = str(_("{points:,} points: points per pixel")).format(points=grid.source_rows)
        return PlotData(
            (layer,),
            x_label=params.x,
            y_label=params.y,
            x_kind=x_kind,
            y_kind=y_kind,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            rows=source.rows,
            note=note,
            points=points,
            exact=raw,
        )

    @classmethod
    def _prepare_groups(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        """Markers per colour group, or one coloured points-per-pixel image."""
        assert params.color is not None
        x, x_kind = source.values(params.x)
        y, y_kind = source.values(params.y)
        groups = source.groups(params.color, params.groups)
        x_bounds = _expand(source.range(params.x))
        y_bounds = _expand(source.range(params.y))
        x_range = view.x_range or x_bounds
        y_range = view.y_range or y_bounds
        whole = view.x_range is None and view.y_range is None
        visible = source.rows if whole else reduce.count_in_range(x, y, x_range, y_range)
        note = ""
        layers: list[XYLayer | GroupDensityLayer] = []
        raw = _raw(source.rows, view)
        if raw or visible <= max(params.max_points, view.raw_points):
            rows = (
                np.arange(source.rows)
                if whole or raw
                else np.flatnonzero(reduce.in_range(x, y, x_range, y_range))
            )
            codes = groups.codes[rows]
            for k, label in enumerate(groups.labels):
                picked = rows[codes == k]
                layers.append(XYLayer(label, x[picked], y[picked], "markers"))
            rest = rows[codes < 0]
            if len(rest):
                layers.append(XYLayer(OTHER, x[rest], y[rest], "markers", muted=True))
            points = len(rows)
            note = _RAW_NOTE() if raw else ""
        else:
            w, h = max(view.width, 1), max(view.height, 1)
            n = len(groups.labels)
            counts = reduce.group_density(x, y, groups.codes, n, w, h, x_range, y_range)
            other = bool(counts[n].any())
            names = (*groups.labels, OTHER) if other else groups.labels
            counts = counts if other else counts[:n]
            layers.append(GroupDensityLayer(names, counts, x_range, y_range, other))
            points = w * h
            text = str(_("{points:,} points: points per pixel, coloured by group"))
            note = text.format(points=int(counts.sum()))
        return PlotData(
            tuple(layers),
            x_label=params.x,
            y_label=params.y,
            x_kind=x_kind,
            y_kind=y_kind,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            rows=source.rows,
            note=note,
            points=points,
            exact=raw,
        )

    @classmethod
    def to_code(cls, params: Params, var: str) -> str:
        if params.color is not None:
            args = f"x={literal(params.x)}, y={literal(params.y)}, s=2"
            lines = _grouped_code(var, params.color, params.groups, "scatter", args, other=True)
            return "\n".join(["fig, ax = plt.subplots()", *lines])
        kwargs = {"x": params.x, "y": params.y, "s": 2, "ax": AX}
        return _figure(format_call(f"{var}.plot.scatter", [], kwargs))

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        non_bool = [(name, dtype) for name, dtype in columns if not is_bool(dtype)]
        y = pick(non_bool, "number", prefer=selected)
        x = pick(non_bool, "number", skip=[y] if y else ()) or pick(non_bool, "time")
        return {k: v for k, v in {"x": x, "y": y}.items() if v is not None}


class HistogramPlot(PlotKind):
    id = "histogram"
    title = _("Histogram")
    description = _("Distribution of one numeric column: rows per value range.")
    icon = "mdi.chart-histogram"
    primary = "column"

    class Params(PlotParams):
        column: str = Field(title=N_("Column"), json_schema_extra={"widget": "column"})
        bins: int = Field(50, ge=1, le=10_000, title=N_("Bins"))

    @classmethod
    def accepts(cls, dtype: str) -> bool:
        return dtype_kind(dtype) != "other" and not is_bool(dtype)

    @classmethod
    def prepare(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        # the generated `Series.plot.hist` fails on these, so the dock does not draw them
        if is_bool(str(source.frame[params.column].dtype)):
            msg = f"{params.column!r} is boolean: use a bar chart for its counts"
            raise TypeError(msg)
        values, kind = source.values(params.column)
        if np.isinf(values).any():
            msg = f"{params.column!r} has infinite values (pandas cannot bin them)"
            raise ValueError(msg)
        edges, counts = reduce.histogram(values, params.bins)
        layer = BinsLayer(params.column, edges, counts.astype(float))
        return PlotData(
            (layer,),
            x_label=params.column,
            y_label=str(_("rows")),
            x_kind=kind,
            x_bounds=(float(edges[0]), float(edges[-1])),
            y_bounds=(0.0, float(max(counts.max(initial=0), 1))),
            rows=source.rows,
            points=len(counts),
        )

    @classmethod
    def to_code(cls, params: Params, var: str) -> str:
        return _figure(f"ax.hist({var}[{literal(params.column)}].dropna(), bins={params.bins})")

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        columns = [(name, dtype) for name, dtype in columns if not is_bool(dtype)]
        column = pick(columns, "number", prefer=selected)
        return {"column": column} if column else {}


type Aggregation = Literal["count", "sum", "mean", "median", "min", "max"]


class BarPlot(PlotKind):
    id = "bar"
    title = _("Bar")
    description = _(
        "One bar per category: rows per value, or an aggregate of a value column; "
        "the largest bars first."
    )
    icon = "mdi.chart-bar"
    primary = "x"

    @classmethod
    def accepts(cls, dtype: str) -> bool:
        return True

    class Params(PlotParams):
        x: str = Field(title=N_("Categories"), json_schema_extra={"widget": "column"})
        y: str | None = Field(
            None, title=N_("Values (empty: rows)"), json_schema_extra={"widget": "column"}
        )
        agg: Aggregation = Field("count", title=N_("Aggregation"))
        top: int = Field(30, ge=1, le=1000, title=N_("Bars"))
        order: Literal["value", "label"] = Field("value", title=N_("Order"))

        @model_validator(mode="after")
        def _needs_values(self) -> Self:
            if self.y is None and self.agg != "count":
                msg = "choose a value column for this aggregation"
                raise ValueError(msg)
            return self

    @classmethod
    def prepare(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        if params.y is not None and params.agg != "count":
            dtype = str(source.frame[params.y].dtype)
            if dtype_kind(dtype) == "time":
                msg = f"{params.y!r} is date / time: only 'count' is supported for bar charts"
                raise TypeError(msg)
            if params.agg in {"min", "max"} and is_bool(dtype):
                msg = f"{params.y!r} is boolean: use 'count', 'sum' or 'mean'"
                raise TypeError(msg)
        labels, heights = frames.category_values(
            source.frame, params.x, params.y, params.agg, params.top, params.order
        )
        finite = heights[np.isfinite(heights)]  # NaN: an all-null group; +-inf: no bound
        low = min(0.0, float(finite.min(initial=0.0)))
        high = max(0.0, float(finite.max(initial=0.0)))
        layer = CategoryLayer(params.y or params.x, tuple(labels), heights)
        return PlotData(
            (layer,),
            x_label=params.x,
            y_label=f"{params.agg}({params.y})" if params.y else str(_("rows")),
            y_bounds=_expand((low, high)) if low == high else (low, high),
            rows=source.rows,
            points=len(labels),
        )

    @classmethod
    def to_code(cls, params: Params, var: str) -> str:
        if params.y is None:
            expr = f"{var}[{literal(params.x)}].value_counts()"
        else:
            expr = (
                f"{var}.groupby({literal(params.x)}, observed=True)[{literal(params.y)}]"
                f".{params.agg}().sort_values(ascending=False)"
            )
        expr += f".head({params.top})"
        if params.order == "label":
            expr += ".sort_index()"
        return _figure(f"{expr}.plot.bar(ax=ax)")

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        x = pick(columns, "other", prefer=selected) or pick(columns, "number", prefer=selected)
        return {"x": x} if x else {}


class BoxPlot(PlotKind):
    id = "box"
    title = _("Box plot")
    description = _(
        "Quartiles, whiskers (1.5 IQR) and outliers of a numeric column, "
        "per value of a category column (the most frequent ones)."
    )
    icon = "mdi.chart-box-outline"
    primary = "column"

    class Params(PlotParams):
        column: str = Field(title=N_("Values"), json_schema_extra={"widget": "column"})
        by: str | None = Field(
            None, title=N_("Group by (empty: one box)"), json_schema_extra={"widget": "column"}
        )
        groups: int = Field(10, ge=1, le=100, title=N_("Boxes"))

    @classmethod
    def accepts(cls, dtype: str) -> bool:
        return dtype_kind(dtype) == "number" and not is_bool(dtype)

    @classmethod
    def prepare(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        if is_bool(str(source.frame[params.column].dtype)):
            msg = f"{params.column!r} is boolean: use a bar chart for its counts"
            raise TypeError(msg)
        values, kind = source.values(params.column)
        if kind != "number":
            msg = f"{params.column!r} is not numeric"
            raise TypeError(msg)
        if np.isinf(values).any():
            msg = f"{params.column!r} has infinite values (no quartiles)"
            raise ValueError(msg)
        if params.by is None:
            labels: tuple[str, ...] = (params.column,)
            parts = [values]
            rest = 0
        else:
            groups = source.groups(params.by, params.groups)
            group_rows = source.group_rows(params.by, params.groups)
            labels = groups.labels
            parts = [values[rows] for rows in group_rows.members]
            rest = len(group_rows.other)
        stats = [reduce.box_stats(part) for part in parts]
        layer = BoxLayer(
            labels,
            *(np.array([getattr(b, f) for b in stats]) for f in ("q1", "median", "q3")),
            *(np.array([getattr(b, f) for b in stats]) for f in ("low", "high")),
            fliers=tuple(b.fliers for b in stats),
            outliers=np.array([b.outliers for b in stats]),
            counts=np.array([b.count for b in stats]),
        )
        ends = [
            r
            for b in stats
            for r in ((b.low, b.high), reduce.finite_range(b.fliers))
            if r is not None and np.isfinite(r[0])
        ]
        notes = []
        if not all(b.exact for b in stats):
            text = _("quartiles of boxes over {limit:,} values from a random sample of as many")
            notes.append(str(text).format(limit=reduce.EXACT_QUANTILES))
        if (drawn := sum(len(b.fliers) for b in stats)) < (total := int(layer.outliers.sum())):
            text = _("{drawn:,} of {total:,} outliers drawn (the most extreme)")
            notes.append(str(text).format(drawn=drawn, total=total))
        if rest:
            notes.append(str(_("{rows:,} rows in other groups not drawn")).format(rows=rest))
        return PlotData(
            (layer,),
            x_label=params.by or "",
            y_label=params.column,
            y_bounds=_expand(_union(ends)),
            rows=source.rows,
            note=", ".join(notes),
            points=len(labels),
        )

    @classmethod
    def to_code(cls, params: Params, var: str) -> str:
        column = literal(params.column)
        if params.by is None:
            call = f"ax.boxplot([{var}[{column}].dropna().astype(float)], tick_labels=[{column}])"
            return _figure(call)
        by = literal(params.by)
        return "\n".join([
            "fig, ax = plt.subplots()",
            f"top = {var}[{by}].value_counts().index[:{params.groups}]",
            (
                f"boxes = [{var}.loc[{var}[{by}].isin([name]), {column}].dropna().astype(float)"
                " for name in top]"
            ),
            "ax.boxplot(boxes, tick_labels=[str(name) for name in top])",
        ])

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        columns = [(name, dtype) for name, dtype in columns if not is_bool(dtype)]
        column = pick(columns, "number", prefer=selected)
        return {"column": column} if column else {}


class HeatmapPlot(PlotKind):
    id = "heatmap"
    title = _("Heatmap")
    description = _(
        "A table of two category columns (the most frequent values of each): rows per "
        "cell, or an aggregate of a value column, as colours."
    )
    icon = "mdi.grid"
    primary = "value"
    imports = ("import matplotlib.pyplot as plt", "import numpy as np")

    class Params(PlotParams):
        x: str = Field(title=N_("Columns"), json_schema_extra={"widget": "column"})
        y: str = Field(title=N_("Rows"), json_schema_extra={"widget": "column"})
        value: str | None = Field(
            None, title=N_("Values (empty: rows)"), json_schema_extra={"widget": "column"}
        )
        agg: Aggregation = Field("count", title=N_("Aggregation"))
        top: int = Field(30, ge=1, le=500, title=N_("Values per axis"))

        @model_validator(mode="after")
        def _check(self) -> Self:
            if self.value is None and self.agg != "count":
                msg = "choose a value column for this aggregation"
                raise ValueError(msg)
            if self.x == self.y:
                msg = "choose two different columns"
                raise ValueError(msg)
            return self

    @classmethod
    def accepts(cls, dtype: str) -> bool:
        return dtype_kind(dtype) == "number"

    @classmethod
    def prepare(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        """Cells from the axes' group codes (memoized: a new aggregation reuses them).

        Same result as the generated `groupby([y, x])...unstack()`: axes sorted like
        `groupby` sorts keys, only values that have rows in some cell, NaN for empty cells.
        """
        if params.value is not None and params.agg != "count":
            dtype = str(source.frame[params.value].dtype)
            if dtype_kind(dtype) == "time":
                msg = f"{params.value!r} is date / time: only 'count' is supported for heatmaps"
                raise TypeError(msg)
        xg = source.groups(params.x, params.top)
        yg = source.groups(params.y, params.top)
        nx, ny = len(xg.labels), len(yg.labels)
        keep = (xg.codes >= 0) & (yg.codes >= 0)
        cells = np.full(len(keep), -1, dtype=np.int32)  # int32: 40 MB per 10M rows
        cells[keep] = yg.ranks[yg.codes[keep]] * nx + xg.ranks[xg.codes[keep]]
        flat, counts = frames.cell_aggregate(source.frame, params.value, cells, nx * ny, params.agg)
        rows = counts.reshape(ny, nx)
        used_x, used_y = rows.any(axis=0), rows.any(axis=1)
        values = flat.reshape(ny, nx)[np.ix_(used_y, used_x)]
        x_labels = [xg.labels[k] for k in np.argsort(xg.ranks)]
        y_labels = [yg.labels[k] for k in np.argsort(yg.ranks)]
        layer = MatrixLayer(
            params.value or str(_("rows")),
            tuple(label for label, used in zip(x_labels, used_x, strict=True) if used),
            tuple(label for label, used in zip(y_labels, used_y, strict=True) if used),
            values,
        )
        finite = values[np.isfinite(values)]
        note = ""
        if finite.size:
            text = _("{agg}: {low:,.4g} to {high:,.4g}")
            agg = f"{params.agg}({params.value})" if params.value else str(_("rows"))
            note = str(text).format(agg=agg, low=finite.min(), high=finite.max())
        return PlotData(
            (layer,),
            x_label=params.x,
            y_label=params.y,
            rows=source.rows,
            note=note,
            points=values.size,
        )

    @classmethod
    def to_code(cls, params: Params, var: str) -> str:
        x, y = literal(params.x), literal(params.y)
        keep = list(dict.fromkeys([params.y, params.x, *([params.value] if params.value else [])]))
        grouped = f"cells.groupby({literal([params.y, params.x])}, observed=True)"
        if params.value is None:
            table = f"{grouped}.size().unstack()"
        else:
            table = f"{grouped}[{literal(params.value)}].{params.agg}().unstack()"
        return "\n".join([
            "fig, ax = plt.subplots()",
            f"cols = {var}[{x}].value_counts().index[:{params.top}]",
            f"rows = {var}[{y}].value_counts().index[:{params.top}]",
            f"cells = {var}.loc[{var}[{x}].isin(cols) & {var}[{y}].isin(rows), {literal(keep)}]",
            f"table = {table}",
            "values = table.to_numpy(dtype=float, na_value=np.nan)",
            'image = ax.imshow(values, aspect="auto", origin="lower", interpolation="nearest")',
            "ax.set_xticks(range(len(table.columns)), [str(c) for c in table.columns])",
            "ax.set_yticks(range(len(table.index)), [str(i) for i in table.index])",
            "fig.colorbar(image, ax=ax)",
        ])

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        categories = [name for name, dtype in columns if dtype_kind(dtype) == "other"]
        found: dict[str, Any] = {}
        if len(categories) >= 2:  # noqa: PLR2004
            found = {"x": categories[0], "y": categories[1]}
        return found
