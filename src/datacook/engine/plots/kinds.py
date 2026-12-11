"""Built-in plot kinds: line, scatter, histogram, bar (entry point group `datacook.plots`).

Generated code uses the pandas plotting API (matplotlib backend), one figure per plot:

    fig, ax = plt.subplots()
    df.plot.line(x="time", y=["price"], ax=ax)

`prepare` computes what that code would draw, reduced to the view (`reduce`).
"""

from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

from pydantic import Field, model_validator
lazy import numpy as np

from datacook.engine.ops.base import format_call, literal
from datacook.engine.plots import reduce
from datacook.engine.plots.base import (
    BinsLayer,
    CategoryLayer,
    DensityLayer,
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
    MAX_UNSORTED: ClassVar[int] = 200_000
    """Unsorted x (no pixel buckets possible): at most this many points (every k-th row)."""

    class Params(PlotParams):
        y: list[str] = Field(
            min_length=1, title=N_("Values"), json_schema_extra={"widget": "columns"}
        )
        x: str | None = Field(
            None,
            title=N_("X axis (empty: row number)"),
            json_schema_extra={"widget": "column"},
        )

    @classmethod
    def prepare(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        if params.x is None:
            x, x_kind = source.row_numbers(), "number"
            x_bounds = (0.0, float(max(source.rows - 1, 0)))
        else:
            x, x_kind = source.values(params.x)
            x_bounds = source.range(params.x)
        ordered = source.is_sorted(params.x)
        layers = []
        methods = set()
        shown = 0
        for column in params.y:
            y, _kind = source.values(column)
            if ordered:
                red = reduce.minmax_line(x, y, max(view.width, 1), view.x_range)
            else:
                red = reduce.stride(x, y, cls.MAX_UNSORTED)
            methods.add(red.method)
            shown += len(red.x)
            layers.append(XYLayer(column, red.x, red.y, "line"))
        note = {
            "minmax": str(_("min / max per pixel")),
            "stride": str(_("x not sorted: every k-th row")),
        }
        return PlotData(
            tuple(layers),
            x_label=params.x or str(_("row")),
            y_label=", ".join(params.y),
            x_kind=x_kind,
            x_bounds=_expand(x_bounds),
            y_bounds=_expand(_union([source.range(c) for c in params.y])),
            rows=source.rows,
            note=", ".join(note[m] for m in sorted(methods) if m),
            points=shown,
        )

    @classmethod
    def to_code(cls, params: Params, var: str) -> str:
        # no x: `prepare` draws over the row number, not over a sorted / filtered index
        kwargs: dict[str, Any] = {} if params.x is None else {"x": params.x}
        kwargs |= {"y": list(params.y)}
        kwargs |= {"use_index": False} if params.x is None else {}
        kwargs |= {"ax": AX}
        return _figure(format_call(f"{var}.plot.line", [], kwargs))

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        x = pick(columns, "time")
        y = pick(columns, "number", prefer=selected, skip=[x] if x else ())
        return {k: v for k, v in {"x": x, "y": [y] if y else None}.items() if v is not None}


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

    @classmethod
    def prepare(cls, params: Params, source: PlotSource, view: View) -> PlotData:
        x, x_kind = source.values(params.x)
        y, _kind = source.values(params.y)
        x_bounds = _expand(source.range(params.x))
        y_bounds = _expand(source.range(params.y))
        x_range = view.x_range or x_bounds
        y_range = view.y_range or y_bounds
        whole = view.x_range is None and view.y_range is None
        visible = source.rows if whole else reduce.count_in_range(x, y, x_range, y_range)
        note = ""
        layer: XYLayer | DensityLayer
        if visible <= params.max_points:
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
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            rows=source.rows,
            note=note,
            points=points,
        )

    @classmethod
    def to_code(cls, params: Params, var: str) -> str:
        kwargs = {"x": params.x, "y": params.y, "s": 2, "ax": AX}
        return _figure(format_call(f"{var}.plot.scatter", [], kwargs))

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        y = pick(columns, "number", prefer=selected)
        x = pick(columns, "number", skip=[y] if y else ()) or pick(columns, "time")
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
        return _figure(f"{var}[{literal(params.column)}].plot.hist(bins={params.bins}, ax=ax)")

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
