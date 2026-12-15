"""Full-resolution plot data for a GPU renderer (`View.raw_points`, `PlotData.exact`)."""

import numpy as np
import pandas as pd

from datacook.engine.plots import DensityLayer, PlotSource, View, XYLayer
from datacook.engine.plots.kinds import HistogramPlot, LinePlot, ScatterPlot


def _source(n: int = 50_000) -> PlotSource:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "t": pd.date_range("2024-01-01", periods=n, freq="s"),
        "v": np.cumsum(rng.standard_normal(n)),
        "w": rng.standard_normal(n),
        "g": rng.choice(["a", "b", "c"], n),
    }).convert_dtypes(dtype_backend="pyarrow")
    return PlotSource(frame)


def test_line_hands_over_every_row_up_to_raw_points() -> None:
    source = _source()
    params = LinePlot.Params(y=["v"])
    data = LinePlot.prepare(params, source, View(800, 400, raw_points=50_000))
    [layer] = data.layers
    assert isinstance(layer, XYLayer)
    assert data.exact
    assert data.points == source.rows == len(layer.y)
    values, _kind = source.values("v")
    assert np.shares_memory(layer.y, values)  # the memoized column, no copy
    assert "GPU" in data.note
    reduced = LinePlot.prepare(params, source, View(800, 400, raw_points=49_999))
    assert not reduced.exact
    assert reduced.points < 5_000
    assert not LinePlot.prepare(params, source, View(800, 400)).exact  # 0: always reduce


def test_line_raw_points_count_every_value_column() -> None:
    source = _source()
    params = LinePlot.Params(x="t", y=["v", "w"])
    assert not LinePlot.prepare(params, source, View(800, 400, raw_points=60_000)).exact
    data = LinePlot.prepare(params, source, View(800, 400, raw_points=100_000))
    assert data.exact
    assert data.points == 100_000
    assert data.x_kind == "time"


def test_coloured_line_raw_gives_each_group_all_its_rows() -> None:
    source = _source()
    params = LinePlot.Params(x="t", y=["v"], color="g")
    data = LinePlot.prepare(params, source, View(800, 400, raw_points=source.rows))
    assert data.exact
    assert sum(len(layer.x) for layer in data.layers) == source.rows


def test_scatter_raw_is_markers_of_every_row_also_zoomed() -> None:
    source = _source()
    params = ScatterPlot.Params(x="v", y="w")
    assert isinstance(ScatterPlot.prepare(params, source, View()).layers[0], DensityLayer)
    zoomed = View(800, 400, (0.0, 1.0), (0.0, 1.0), raw_points=source.rows)
    data = ScatterPlot.prepare(params, source, zoomed)
    [layer] = data.layers
    assert isinstance(layer, XYLayer)
    assert layer.style == "markers"
    assert data.exact
    assert len(layer.x) == source.rows


def test_scatter_over_raw_points_uses_them_as_marker_limit_when_zoomed() -> None:
    source = _source()
    params = ScatterPlot.Params(x="v", y="w", max_points=10)
    whole = ScatterPlot.prepare(params, source, View(800, 400, raw_points=40_000))
    assert isinstance(whole.layers[0], DensityLayer)
    assert not whole.exact
    x_range = (float(np.nanmin(source.values("v")[0])), 0.0)  # about half the rows
    zoomed = ScatterPlot.prepare(params, source, View(800, 400, x_range, None, raw_points=40_000))
    assert isinstance(zoomed.layers[0], XYLayer)
    assert not zoomed.exact


def test_coloured_scatter_raw_has_markers_per_group() -> None:
    source = _source()
    params = ScatterPlot.Params(x="v", y="w", color="g")
    data = ScatterPlot.prepare(params, source, View(800, 400, raw_points=source.rows))
    assert data.exact
    assert all(isinstance(layer, XYLayer) for layer in data.layers)
    assert sum(len(layer.x) for layer in data.layers) == source.rows


def test_other_kinds_ignore_raw_points() -> None:
    source = _source()
    data = HistogramPlot.prepare(HistogramPlot.Params(column="w"), source, View(raw_points=10**9))
    assert not data.exact
    assert data.points == 50
