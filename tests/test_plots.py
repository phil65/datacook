"""Plots in the engine: data reduction, plot kinds, generated code (Qt-free)."""

import ast
import datetime as dt
import tracemalloc
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from datacook.engine import Session, frames
from datacook.engine.ops import sources
from datacook.engine.plots import (
    BinsLayer,
    CategoryLayer,
    DensityLayer,
    PlotRecord,
    PlotSource,
    View,
    XYLayer,
    default_plots,
    dtype_kind,
    plot_code,
    plot_script,
    reduce,
)
from datacook.engine.plots.kinds import BarPlot, HistogramPlot, LinePlot, ScatterPlot
from tests import plot_backend


# --- reduce --------------------------------------------------------------------------------


def test_minmax_line_keeps_the_envelope_per_bucket() -> None:
    rng = np.random.default_rng(0)
    n, buckets = 100_000, 100
    x = np.arange(n, dtype=float)
    y = np.cumsum(rng.standard_normal(n))
    red = reduce.minmax_line(x, y, buckets)
    assert red.method == "minmax"
    assert red.source_rows == n
    assert len(red.x) <= 4 * buckets
    assert np.all(np.diff(red.x) >= 0)  # still sorted: draws as one line
    assert red.y.min() == y.min()
    assert red.y.max() == y.max()
    # each pixel column has the raw min / max of its rows
    edges = np.linspace(0, n - 1, buckets + 1)
    for b in (0, 37, buckets - 1):
        rows = (x >= edges[b]) & (x < edges[b + 1])
        drawn = (red.x >= edges[b]) & (red.x < edges[b + 1])
        assert red.y[drawn].min() == y[rows].min()
        assert red.y[drawn].max() == y[rows].max()
    # first and last point are exact
    assert (red.x[0], red.y[0]) == (x[0], y[0])
    assert (red.x[-1], red.y[-1]) == (x[-1], y[-1])


def test_minmax_line_small_or_zoomed_in_returns_the_rows() -> None:
    x = np.arange(1000, dtype=float)
    y = x * 2
    red = reduce.minmax_line(x, y, 500)
    assert red.method == ""
    assert np.array_equal(red.x, x)
    zoomed = reduce.minmax_line(x, y, 100, x_range=(100.5, 120.0))
    # rows 101..120 plus one neighbour on each side (the line leaves the view)
    assert zoomed.x[0] == 100
    assert zoomed.x[-1] == 121
    assert zoomed.method == ""


def test_minmax_line_ignores_nan_in_buckets() -> None:
    x = np.arange(10_000, dtype=float)
    y = np.ones(10_000)
    y[5000] = np.nan
    y[7000] = 9.0
    red = reduce.minmax_line(x, y, 10)
    assert np.nanmax(red.y) == 9.0
    assert not np.isnan(red.y[1::4]).any()  # bucket minima skip the NaN


def test_minmax_line_keeps_rows_outside_the_view_out_of_the_buckets() -> None:
    """The neighbours left / right of a zoomed view are drawn as they are, not bucketed."""
    # a far-away left neighbour must not draw a ledge at its y inside the view
    x = np.concatenate([[0.0], np.linspace(1500.0, 5000.0, 5000)])
    y = np.zeros(5001)
    y[0] = 100.0
    red = reduce.minmax_line(x, y, 100, x_range=(1000.0, 5000.0))
    assert red.method == "minmax"
    assert (red.x[0], red.y[0]) == (0.0, 100.0)
    assert np.all(red.y[1:] == 0.0)
    assert np.all(np.diff(red.x) >= 0)
    assert red.source_rows == 5000
    # dense rows: the neighbours' extremes are no spikes inside the view
    x = np.arange(10_000.0)
    y = np.zeros(10_000)
    y[999], y[5001] = 100.0, -100.0
    red = reduce.minmax_line(x, y, 100, x_range=(1000.0, 5000.0))
    inside = (red.x >= 1000.0) & (red.x <= 5000.0)
    assert np.all(red.y[inside] == 0.0)
    assert (red.x[0], red.y[0]) == (999.0, 100.0)
    assert (red.x[-1], red.y[-1]) == (5001.0, -100.0)


def test_minmax_line_x_stays_monotonic_with_clustered_x() -> None:
    x = np.concatenate([np.linspace(0.0, 0.2, 100), np.linspace(10.0, 1000.0, 10_000)])
    y = np.arange(len(x), dtype=float)
    red = reduce.minmax_line(x, y, 100)
    assert red.method == "minmax"
    assert np.all(np.diff(red.x) >= 0)


def test_minmax_line_with_infinite_x_keeps_the_finite_rows() -> None:
    x = np.arange(10_000, dtype=float)
    x[0], x[-1] = -np.inf, np.inf
    y = np.sin(np.arange(10_000.0))
    assert reduce.is_sorted(x)
    red = reduce.minmax_line(x, y, 100)
    assert red.method == "minmax"
    finite = np.isfinite(red.x)
    assert finite.sum() >= 4 * 90  # the line is still there
    assert red.x[finite].min() == 1.0
    assert red.x[finite].max() == 9998.0
    assert red.y[finite].min() == y[1:-1].min()
    assert red.y[finite].max() == y[1:-1].max()
    assert np.all(np.diff(red.x[finite]) >= 0)


def test_stride_keeps_row_order() -> None:
    x = np.array([3.0, 1.0, 2.0] * 10)
    red = reduce.stride(x, x, 10)
    assert red.method == "stride"
    assert len(red.x) <= 10
    assert np.array_equal(red.x, x[:: len(x) // len(red.x)])


def test_density_counts_points_in_range() -> None:
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal(50_000), rng.standard_normal(50_000)
    y[0] = np.nan
    grid = reduce.density(x, y, 40, 30, (-1.0, 1.0), (-2.0, 2.0))
    assert grid.counts.shape == (30, 40)
    inside = (abs(x) <= 1) & (abs(y) <= 2)
    assert grid.counts.sum() == inside.sum() == grid.source_rows
    # row 0 is the lowest y
    low = (abs(x) <= 1) & (y >= -2) & (y < -2 + 4 / 30)
    assert grid.counts[0].sum() == low.sum()


def _peak_mb(func: Any) -> float:
    tracemalloc.start()
    try:
        func()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


def test_density_and_scatter_zoom_work_in_chunks() -> None:
    """No full-length temporaries: 2M points (16 MB per column) stay far below 2x16 MB."""
    rng = np.random.default_rng(4)
    n = 2_000_000
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    ranges = ((-3.0, 3.0), (-3.0, 3.0))
    grid = None

    def run() -> None:
        nonlocal grid
        grid = reduce.density(x, y, 400, 300, *ranges)

    assert _peak_mb(run) < 16
    assert grid is not None
    inside = (abs(x) <= 3) & (abs(y) <= 3)
    assert grid.counts.sum() == inside.sum() == grid.source_rows
    assert reduce.count_in_range(x, y, *ranges) == inside.sum()
    source = PlotSource(pd.DataFrame({"x": x, "y": y}))
    source.values("x"), source.values("y")  # the columns are not what is measured
    view = View(400, 300, *ranges)
    params = ScatterPlot.Params(x="x", y="y")
    assert _peak_mb(lambda: ScatterPlot.prepare(params, source, view)) < 16


@pytest.mark.parametrize("bins", [1, 7, 50])
def test_histogram_matches_numpy(bins: int) -> None:
    rng = np.random.default_rng(2)
    values = np.concatenate([rng.standard_normal(20_000), [np.nan, 0.0, 1.0]])
    finite = values[np.isfinite(values)]
    expected_counts, expected_edges = np.histogram(finite, bins=bins)
    # values exactly on inner edges
    values = np.concatenate([values, expected_edges[1:-1]])
    finite = values[np.isfinite(values)]
    expected_counts, expected_edges = np.histogram(finite, bins=bins)
    edges, counts = reduce.histogram(values, bins)
    assert np.array_equal(edges, expected_edges)
    assert np.array_equal(counts, expected_counts)


def test_histogram_of_constant_and_empty_columns() -> None:
    edges, counts = reduce.histogram(np.full(5, 3.0), 4)
    assert counts.sum() == 5
    assert edges[0] < 3 < edges[-1]
    edges, counts = reduce.histogram(np.array([np.nan]), 4)
    assert counts.sum() == 0
    assert len(edges) == 5


def test_finite_range() -> None:
    assert reduce.finite_range(np.array([np.nan, 2.0, -1.0])) == (-1.0, 2.0)
    assert reduce.finite_range(np.array([np.inf, 2.0])) == (2.0, 2.0)
    assert reduce.finite_range(np.array([np.nan])) is None
    assert reduce.finite_range(np.array([])) is None


# --- frames.plot_values --------------------------------------------------------------------


def test_plot_values_arrow_numbers_without_copy() -> None:
    frame = pd.DataFrame({"a": [1.5, 2.5, 3.5]}).convert_dtypes(dtype_backend="pyarrow")
    values, kind = frames.plot_values(frame, "a")
    assert kind == "number"
    assert values.dtype == np.float64
    buffer = frame["a"].array._pa_array.chunk(0).buffers()[1]
    assert values.ctypes.data == buffer.address  # zero-copy


def test_plot_values_nulls_bools_ints() -> None:
    frame = pd.DataFrame({
        "i": pd.array([1, None, 3], dtype="int64[pyarrow]"),
        "b": pd.array([True, False, None], dtype="bool[pyarrow]"),
        "n": np.array([1, 2, 3], dtype=np.int32),
        "m": pd.array([1, None, 2], dtype="Int64"),
    })
    np.testing.assert_array_equal(frames.plot_values(frame, "i")[0], [1, np.nan, 3])
    np.testing.assert_array_equal(frames.plot_values(frame, "b")[0], [1, 0, np.nan])
    np.testing.assert_array_equal(frames.plot_values(frame, "n")[0], [1, 2, 3])
    np.testing.assert_array_equal(frames.plot_values(frame, "m")[0], [1, np.nan, 2])


def test_plot_values_dates_are_epoch_seconds() -> None:
    stamps = pd.Series(pd.to_datetime(["1970-01-01 00:00:10", None, "1970-01-02 00:00:00"]))
    frame = pd.DataFrame({
        "np": stamps,
        "arrow": stamps.astype("timestamp[ms][pyarrow]"),
        "tz": stamps.dt.tz_localize("Europe/Berlin"),
        "date": pd.array([dt.date(1970, 1, 2), None, None], dtype="date32[pyarrow]"),
    })
    expected = [10.0, np.nan, 86400.0]
    for column in ("np", "arrow"):
        values, kind = frames.plot_values(frame, column)
        assert kind == "time"
        np.testing.assert_array_equal(values, expected)
    tz_values, _ = frames.plot_values(frame, "tz")
    np.testing.assert_array_equal(tz_values, [10.0 - 3600, np.nan, 86400.0 - 3600])
    np.testing.assert_array_equal(frames.plot_values(frame, "date")[0], [86400.0, np.nan, np.nan])


def test_plot_values_dates_outside_the_nanosecond_range() -> None:
    """Datetimes keep their unit: no overflow through datetime64[ns]."""
    stamps = pd.to_datetime(["1500-01-01", "2500-01-01", None]).as_unit("us")
    for unit in ("s", "ms", "us"):
        frame = pd.DataFrame({"t": stamps.as_unit(unit)})
        values, kind = frames.plot_values(frame, "t")
        assert kind == "time"
        expected = [
            (dt.datetime(year, 1, 1) - dt.datetime(1970, 1, 1)).total_seconds()
            for year in (1500, 2500)
        ]
        np.testing.assert_array_equal(values, [*expected, np.nan])


def test_plot_values_rejects_text() -> None:
    frame = pd.DataFrame({"s": ["a"], "c": pd.Categorical(["x"])})
    for column in ("s", "c"):
        with pytest.raises(TypeError, match="not numeric"):
            frames.plot_values(frame, column)


def test_plot_source_keeps_only_the_columns_of_the_last_plots() -> None:
    frame = pd.DataFrame({c: np.arange(10) for c in "abc"})
    source = PlotSource(frame)
    a = source.values("a")[0]
    source.row_numbers()
    source.sweep()  # a new prepare starts: what the last one used stays
    assert source.values("a")[0] is a
    source.sweep()
    source.values("b")
    source.sweep()  # "a" and the row numbers were not used by the last prepare
    assert set(source.cached()) == {"b"}
    assert source.values("a")[0] is not a


def test_dtype_kind() -> None:
    assert dtype_kind("double[pyarrow]") == "number"
    assert dtype_kind("int64[pyarrow]") == "number"
    assert dtype_kind("Int64") == "number"
    assert dtype_kind("bool[pyarrow]") == "number"
    assert dtype_kind("timestamp[ns][pyarrow]") == "time"
    assert dtype_kind("date32[day][pyarrow]") == "time"
    assert dtype_kind("datetime64[us, UTC]") == "time"
    assert dtype_kind("string[pyarrow]") == "other"
    assert dtype_kind("category") == "other"
    assert dtype_kind("interval[int64, right]") == "other"


# --- plot kinds ----------------------------------------------------------------------------


def _frame(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({
        "t": pd.date_range("2024-01-01", periods=n, freq="s"),
        "v": np.cumsum(rng.standard_normal(n)),
        "w": rng.standard_normal(n),
        "g": rng.choice(["a", "b", "c"], n),
    })
    frame.loc[5, "w"] = np.nan
    return frame.convert_dtypes(dtype_backend="pyarrow")


def test_registry_has_the_builtins() -> None:
    registry = default_plots()
    assert {"line", "scatter", "histogram", "bar"} <= set(registry.ids())
    for kind in registry:
        assert str(kind.title)
        assert kind.primary in kind.Params.model_fields


def test_record_json_round_trip() -> None:
    record = BarPlot.record(x="g", y="v", agg="mean", top=5)
    data = record.to_json()
    assert data == {
        "plot": "bar",
        "params": {"x": "g", "y": "v", "agg": "mean", "top": 5, "order": "value"},
    }
    assert PlotRecord.from_json(data) == record


def test_bar_needs_values_for_aggregates() -> None:
    with pytest.raises(ValueError, match="value column"):
        BarPlot.Params(x="g", agg="mean")


def test_line_small_frame_is_drawn_as_is() -> None:
    frame = _frame(100)
    data = LinePlot.prepare(LinePlot.Params(x="t", y=["v", "w"]), PlotSource(frame), View())
    assert data.x_kind == "time"
    assert [layer.name for layer in data.layers] == ["v", "w"]
    layer = data.layers[0]
    assert isinstance(layer, XYLayer)
    assert len(layer.x) == 100
    assert layer.x[1] - layer.x[0] == 1.0  # seconds
    assert data.note == ""
    assert data.points == 200


def test_line_large_frame_is_reduced_and_zoom_refines() -> None:
    frame = pd.DataFrame({"v": np.arange(1_000_000, dtype=float)})
    source = PlotSource(frame)
    params = LinePlot.Params(y=["v"])
    data = LinePlot.prepare(params, source, View(width=200))
    assert data.points <= 800
    assert data.note
    assert data.x_bounds == (0.0, 999_999.0)
    zoomed = LinePlot.prepare(params, source, View(width=200, x_range=(1000.0, 1100.0)))
    layer = zoomed.layers[0]
    assert isinstance(layer, XYLayer)
    assert len(layer.x) == 103  # every row in view, plus the neighbours
    assert zoomed.note == ""


def test_line_unsorted_x_uses_stride() -> None:
    frame = pd.DataFrame({"x": np.tile([2.0, 1.0], 300_000), "y": np.arange(600_000.0)})
    data = LinePlot.prepare(LinePlot.Params(x="x", y=["y"]), PlotSource(frame), View())
    assert data.points == LinePlot.MAX_UNSORTED == 20_000
    # the hint says how much is drawn and how to get the whole line
    assert data.note == "x is not sorted: 20,000 of 600,000 rows drawn, sort by x for the full line"


def test_scatter_switches_to_density() -> None:
    frame = _frame(5000)
    source = PlotSource(frame)
    few = ScatterPlot.prepare(ScatterPlot.Params(x="v", y="w"), source, View())
    assert isinstance(few.layers[0], XYLayer)
    assert few.layers[0].style == "markers"
    many = ScatterPlot.prepare(
        ScatterPlot.Params(x="v", y="w", max_points=100), source, View(width=50, height=40)
    )
    layer = many.layers[0]
    assert isinstance(layer, DensityLayer)
    assert layer.counts.shape == (40, 50)
    assert layer.counts.sum() == 4999  # the NaN row is not drawn
    # zoomed in far enough, the points come back
    x_lo, x_hi = few.x_bounds or (0, 0)
    view = View(width=50, height=40, x_range=(x_lo, x_lo + (x_hi - x_lo) / 100))
    zoomed = ScatterPlot.prepare(ScatterPlot.Params(x="v", y="w", max_points=100), source, view)
    assert isinstance(zoomed.layers[0], XYLayer)


def test_histogram_and_bar() -> None:
    frame = _frame()
    hist = HistogramPlot.prepare(
        HistogramPlot.Params(column="w", bins=20), PlotSource(frame), View()
    )
    layer = hist.layers[0]
    assert isinstance(layer, BinsLayer)
    assert layer.heights.sum() == 999
    assert len(layer.edges) == 21
    bar = BarPlot.prepare(BarPlot.Params(x="g"), PlotSource(frame), View())
    cats = bar.layers[0]
    assert isinstance(cats, CategoryLayer)
    assert sorted(cats.labels) == ["a", "b", "c"]
    assert cats.heights.sum() == 1000
    assert list(cats.heights) == sorted(cats.heights, reverse=True)


def test_bar_bounds_ignore_non_finite_heights() -> None:
    frame = pd.DataFrame({"g": ["a", "b", "c", "d"], "v": [1.0, np.inf, np.nan, -2.0]})
    data = BarPlot.prepare(BarPlot.Params(x="g", y="v", agg="max"), PlotSource(frame), View())
    assert data.y_bounds == (-2.0, 1.0)
    layer = data.layers[0]
    assert isinstance(layer, CategoryLayer)
    assert dict(zip(layer.labels, layer.heights, strict=True))["b"] == np.inf  # data as is


# --- generated code ----------------------------------------------------------------------

GOLDEN = [
    (LinePlot.record(y=["v"]), 'df.plot.line(y=["v"], use_index=False, ax=ax)'),
    (LinePlot.record(x="t", y=["v", "w"]), 'df.plot.line(x="t", y=["v", "w"], ax=ax)'),
    (
        LinePlot.record(x="v", y=["v", "w"]),
        'df.set_index("v", drop=False).plot.line(y=["v", "w"], ax=ax)',
    ),
    (ScatterPlot.record(x="v", y="w"), 'df.plot.scatter(x="v", y="w", s=2, ax=ax)'),
    (HistogramPlot.record(column="w", bins=20), 'ax.hist(df["w"].dropna(), bins=20)'),
    (BarPlot.record(x="g"), 'df["g"].value_counts().head(30).plot.bar(ax=ax)'),
    (
        BarPlot.record(x="g", y="v", agg="mean", top=2, order="label"),
        (
            'df.groupby("g", observed=True)["v"].mean().sort_values(ascending=False)'
            ".head(2).sort_index().plot.bar(ax=ax)"
        ),
    ),
]


@pytest.mark.parametrize(("record", "line"), GOLDEN, ids=[r.plot_id for r, _ in GOLDEN])
def test_golden_code(record: PlotRecord, line: str) -> None:
    code = plot_code(record, "df")
    assert code.splitlines() == [
        f"# Plot: {default_plots()[record.plot_id].title}",
        "fig, ax = plt.subplots()",
        line,
    ]


def _run_code(record: PlotRecord, frame: pd.DataFrame) -> tuple[Any, str, dict[str, Any]]:
    """Exec the plot code with a recording pandas backend; the one plot call it made."""
    plot_backend.CALLS.clear()
    fake_plt = SimpleNamespace(subplots=lambda: (None, "ax"))
    with pd.option_context("plotting.backend", "tests.plot_backend"):
        exec(plot_code(record, "df"), {"df": frame, "plt": fake_plt})
    [call] = plot_backend.CALLS
    return call


@pytest.mark.parametrize(
    "record",
    [
        BarPlot.record(x="g"),
        BarPlot.record(x="g", y="w", agg="max", top=2),
        BarPlot.record(x="g", y="v", agg="sum", order="label"),
    ],
    ids=lambda r: r.plot_id,
)
def test_code_draws_what_prepare_computes(record: PlotRecord) -> None:
    """Like ops (apply == exec of the code): the code's data is the prepared data."""
    frame = _frame()
    data, kind, kwargs = _run_code(record, frame)
    prepared = default_plots()[record.plot_id].prepare(record.params, PlotSource(frame), View())
    layer = prepared.layers[0]
    assert kwargs["ax"] == "ax"
    assert isinstance(layer, CategoryLayer)
    assert kind == "bar"
    assert layer.labels == tuple(str(v) for v in data.index)
    np.testing.assert_allclose(layer.heights, data.to_numpy(float))


def test_histogram_code_draws_what_prepare_computes() -> None:
    """Histogram code calls `ax.hist` on the dropped-null series with the same bins."""
    frame = _frame()
    record = HistogramPlot.record(column="w", bins=13)
    hist_calls: list[tuple[Any, dict[str, Any]]] = []
    fake_ax = SimpleNamespace(hist=lambda data, **kw: hist_calls.append((data, kw)))
    fake_plt = SimpleNamespace(subplots=lambda: (None, fake_ax))
    exec(plot_code(record, "df"), {"df": frame, "plt": fake_plt})
    [(data, kwargs)] = hist_calls
    prepared = HistogramPlot.prepare(record.params, PlotSource(frame), View())
    layer = prepared.layers[0]
    assert isinstance(layer, BinsLayer)
    counts, edges = np.histogram(data.to_numpy(float), bins=kwargs["bins"])
    np.testing.assert_array_equal(layer.edges, edges)
    np.testing.assert_array_equal(layer.heights, counts)


def test_line_and_scatter_code_plot_the_frame_columns() -> None:
    frame = _frame(50)
    data, kind, kwargs = _run_code(LinePlot.record(x="t", y=["v"]), frame)
    assert (kind, kwargs["x"], kwargs["y"]) == ("line", "t", ["v"])
    assert data is frame
    data, kind, kwargs = _run_code(ScatterPlot.record(x="v", y="w"), frame)
    assert (kind, kwargs["x"], kwargs["y"]) == ("scatter", "v", "w")


def test_line_code_without_x_plots_over_the_row_number() -> None:
    """The dock draws over 0..n-1, so the code must not use a sorted / filtered index."""
    frame = _frame(50).sort_values("v")
    data, kind, kwargs = _run_code(LinePlot.record(y=["v"]), frame)
    assert kind == "line"
    assert kwargs["use_index"] is False  # pandas: x = range(len(df))
    prepared = LinePlot.prepare(LinePlot.Params(y=["v"]), PlotSource(frame), View())
    layer = prepared.layers[0]
    assert isinstance(layer, XYLayer)
    np.testing.assert_array_equal(layer.x, np.arange(len(frame)))
    np.testing.assert_array_equal(layer.y, data["v"].to_numpy(float))


@pytest.mark.parametrize(
    ("y", "color"), [(["v"], None), (["v", "w"], None), (["t"], None), (["v"], "g"), (["t"], "g")]
)
def test_line_code_with_the_x_column_as_a_value(
    monkeypatch: pytest.MonkeyPatch, y: list[str], color: str | None
) -> None:
    """The script draws what the dock shows (pandas fails: x is no column any more)."""
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    monkeypatch.setenv("MPLBACKEND", "Agg")
    frame = _frame(12)
    record = LinePlot.record(x=y[0], y=y, color=color)
    figure = Figure()
    axes = figure.subplots()
    fake_plt = SimpleNamespace(subplots=lambda: (figure, axes))
    exec(plot_code(record, "df"), {"df": frame, "plt": fake_plt})
    layers = LinePlot.prepare(record.params, PlotSource(frame), View()).layers
    assert axes.get_xlabel() == y[0]
    assert [line.get_label() for line in axes.lines] == [layer.name for layer in layers]
    for line, layer in zip(axes.lines, layers, strict=True):
        assert isinstance(layer, XYLayer)
        days = 86_400 if y == ["t"] else 1  # matplotlib counts days
        np.testing.assert_allclose(line.get_xdata(orig=False), layer.x / days)
        np.testing.assert_allclose(line.get_ydata(orig=False), layer.y / days)


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (pd.array([True, False, None], dtype="bool[pyarrow]"), TypeError),
        (np.array([True, False, True]), TypeError),
        (np.array([1.0, np.inf, 2.0]), ValueError),
        (np.array([1.0, -np.inf, np.nan]), ValueError),
    ],
)
def test_histogram_rejects_what_pandas_hist_cannot_draw(values: Any, error: type) -> None:
    """`Series.plot.hist` fails on booleans and +-inf: prepare says so instead of drawing."""
    frame = pd.DataFrame({"c": values})
    with pytest.raises(error, match="'c'"):
        HistogramPlot.prepare(HistogramPlot.Params(column="c"), PlotSource(frame), View())


def test_histogram_defaults_skip_booleans() -> None:
    columns = [("flag", "bool[pyarrow]"), ("v", "double[pyarrow]")]
    assert HistogramPlot.defaults(columns, "flag") == {"column": "v"}
    assert not HistogramPlot.accepts("bool")
    assert HistogramPlot.accepts("timestamp[us][pyarrow]")
    assert not HistogramPlot.accepts("string[pyarrow]")
    assert BarPlot.accepts("string[pyarrow]")


def test_plot_script_follows_the_node_variable() -> None:
    session = Session()
    root = session.add(sources.InlineData.record(data={"a": [1, 2], "b": [3, 4]}), name="raw")
    script = session.render_code([root.id])
    text = plot_script(script, root.id, HistogramPlot.record(column="a"))
    ast.parse(text)
    lines = text.splitlines()
    assert "import matplotlib.pyplot as plt" in lines[: lines.index("") + 1]
    var = script.variables[root.id]
    assert f'ax.hist({var}["a"].dropna(), bins=50)' in lines
    assert lines[-1] == "plt.show()"


# --- regression tests (#146, #147) -------------------------------------------------------


def test_exported_plot_code_matches_prepare_for_dates_and_decimals() -> None:
    """#146: histogram of dates/decimals and box plot of decimals run and draw bars/boxes."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import decimal

    from matplotlib import pyplot as plt
    import pyarrow as pa

    from datacook.engine.plots.kinds import BoxPlot

    df = pd.DataFrame({
        "time": pd.array(
            pd.date_range("2024-01-01", periods=40, freq="h"), dtype="timestamp[us][pyarrow]"
        ),
        "day": pd.array(
            pd.date_range("2024-01-01", periods=40, freq="D").date, dtype=pd.ArrowDtype(pa.date32())
        ),
        "price": pd.array(
            [decimal.Decimal(i) / 4 for i in range(40)], dtype=pd.ArrowDtype(pa.decimal128(10, 2))
        ),
        "g": pd.array(["a", "b"] * 20, dtype="string[pyarrow]"),
    })
    for col in ("time", "day", "price"):
        record = HistogramPlot.record(column=col, bins=10)
        ns: dict[str, Any] = {"df": df, "plt": plt}
        exec(plot_code(record, "df"), ns)
        try:
            assert sum(p.get_height() for p in ns["ax"].patches) == 40
        finally:
            plt.close(ns["fig"])

    for record in (BoxPlot.record(column="price"), BoxPlot.record(column="price", by="g")):
        ns = {"df": df, "plt": plt}
        exec(plot_code(record, "df"), ns)
        try:
            assert len(ns["ax"].lines) > 0
        finally:
            plt.close(ns["fig"])


def test_plots_reject_boolean_columns_where_exported_code_fails() -> None:
    """#146: line, scatter, and bar(min/max) reject booleans like histogram and box."""
    df = pd.DataFrame({
        "flag": pd.array([True, False, True, False], dtype="bool[pyarrow]"),
        "num": pd.array([1, 2, 3, 4], dtype="int64[pyarrow]"),
        "g": pd.array(["a", "a", "b", "b"], dtype="string[pyarrow]"),
    })
    src = PlotSource(df)
    with pytest.raises(TypeError, match="'flag'"):
        LinePlot.prepare(LinePlot.Params(y=["flag"]), src, View())
    with pytest.raises(TypeError, match="'flag'"):
        ScatterPlot.prepare(ScatterPlot.Params(x="flag", y="num"), src, View())
    with pytest.raises(TypeError, match="'flag'"):
        ScatterPlot.prepare(ScatterPlot.Params(x="num", y="flag"), src, View())
    for agg in ("min", "max"):
        with pytest.raises(TypeError, match="'flag'"):
            BarPlot.prepare(BarPlot.Params(x="g", y="flag", agg=agg), src, View())
    # count / sum / mean on boolean work in both prepare and generated code
    for agg in ("count", "sum", "mean"):
        data = BarPlot.prepare(BarPlot.Params(x="g", y="flag", agg=agg), src, View())
        assert data.layers
    assert not LinePlot.accepts("bool[pyarrow]")
    assert not ScatterPlot.accepts("bool[pyarrow]")
    cols = [("flag", "bool[pyarrow]"), ("v", "double[pyarrow]")]
    assert LinePlot.defaults(cols, "flag") == {"y": ["v"]}
    assert ScatterPlot.defaults(cols, "flag") == {"y": "v"}


def test_time_on_y_axis_sets_y_kind_and_rejects_invalid_combinations() -> None:
    """#147: line/scatter set y_kind='time'; mixed line y and non-count bar/heatmap raise."""
    import pyarrow as pa

    from datacook.engine.plots import image
    from datacook.engine.plots.kinds import HeatmapPlot

    t = pd.date_range("2024-01-01", periods=10, freq="D")
    df = pd.DataFrame({
        "row": pd.array(range(10), dtype="int64[pyarrow]"),
        "ordered": pd.array(t, dtype="timestamp[us][pyarrow]"),
        "day": pd.array(t.date, dtype=pd.ArrowDtype(pa.date32())),
        "g": pd.array(["a", "b"] * 5, dtype="string[pyarrow]"),
        "h": pd.array(["x", "y"] * 5, dtype="string[pyarrow]"),
    })
    src = PlotSource(df)

    line = LinePlot.prepare(LinePlot.Params(y=["ordered"]), src, View())
    assert line.x_kind == "number"
    assert line.y_kind == "time"

    grouped_line = LinePlot.prepare(LinePlot.Params(y=["ordered"], color="g"), src, View())
    assert grouped_line.y_kind == "time"

    scatter = ScatterPlot.prepare(ScatterPlot.Params(x="row", y="day"), src, View())
    assert scatter.x_kind == "number"
    assert scatter.y_kind == "time"

    grouped_scatter = ScatterPlot.prepare(
        ScatterPlot.Params(x="row", y="ordered", color="g"), src, View()
    )
    assert grouped_scatter.y_kind == "time"

    with pytest.raises(TypeError, match="cannot combine"):
        LinePlot.prepare(LinePlot.Params(y=["row", "ordered"]), src, View())

    for col in ("ordered", "day"):
        with pytest.raises(TypeError, match="only 'count'"):
            BarPlot.prepare(BarPlot.Params(x="g", y=col, agg="max"), src, View())
        with pytest.raises(TypeError, match="only 'count'"):
            HeatmapPlot.prepare(HeatmapPlot.Params(x="g", y="h", value=col, agg="max"), src, View())
        # count of a time column is valid
        assert BarPlot.prepare(BarPlot.Params(x="g", y=col, agg="count"), src, View()).layers
        assert HeatmapPlot.prepare(
            HeatmapPlot.Params(x="g", y="h", value=col, agg="count"), src, View()
        ).layers

    # headless matplotlib renderer formats y_kind='time' as dates, not epoch seconds
    if image.available():
        from matplotlib import dates
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=(8, 4))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        image._draw(fig, ax, line)
        assert isinstance(ax.yaxis.get_major_formatter(), dates.ConciseDateFormatter)
        lo, hi = ax.get_ylim()
        assert 19_000 < lo < hi < 21_000  # matplotlib date days around 2024, not ~1.7e9 seconds
