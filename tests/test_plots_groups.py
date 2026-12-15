"""Colour by category (line / scatter `color`): groups, reduction per group, generated code."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from datacook.engine import frames
from datacook.engine.plots import (
    GroupDensityLayer,
    PlotRecord,
    PlotSource,
    View,
    XYLayer,
    default_plots,
    plot_code,
    reduce,
)
from datacook.engine.plots.kinds import OTHER, LinePlot, ScatterPlot
from tests import plot_backend


def _long(n: int = 600, groups: int = 5, seed: int = 0) -> pd.DataFrame:
    """Long data: a time column, a value and a group column with uneven group sizes."""
    rng = np.random.default_rng(seed)
    names = np.array([f"s{i}" for i in range(groups)])
    weights = np.arange(groups, 0, -1, dtype=float)
    frame = pd.DataFrame({
        "t": np.arange(n, dtype=float),
        "v": np.cumsum(rng.standard_normal(n)),
        "w": rng.standard_normal(n),
        "g": names[rng.choice(groups, n, p=weights / weights.sum())],
    })
    frame.loc[[3, 10], "g"] = None
    return frame.convert_dtypes(dtype_backend="pyarrow")


def _calls(record: PlotRecord, frame: pd.DataFrame) -> list[tuple[Any, str, dict[str, Any]]]:
    plot_backend.CALLS.clear()
    fake_plt = SimpleNamespace(subplots=lambda: (None, "ax"))
    with pd.option_context("plotting.backend", "tests.plot_backend"):
        exec(plot_code(record, "df"), {"df": frame, "plt": fake_plt})
    return list(plot_backend.CALLS)


# --- groups --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        pd.array(["b", "a", None, "b", "c", "b", "a"], dtype="string[pyarrow]"),
        pd.array([2, 1, None, 2, 3, 2, 1], dtype="int64[pyarrow]"),
        np.array([2.0, 1.0, np.nan, 2.0, 3.0, 2.0, 1.0]),
        pd.Categorical(["b", "a", None, "b", "c", "b", "a"]),
        np.array(["b", "a", None, "b", "c", "b", "a"], dtype=object),
        # a Categorical read back from Parquet: groupby keeps unused dictionary values
        pd.array(
            pa.array(["b", "a", None, "b", "c", "b", "a"]).dictionary_encode(),
            dtype=pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string())),
        ),
    ],
    ids=["arrow-str", "arrow-int", "float", "categorical", "object", "arrow-dictionary"],
)
def test_category_codes_match_value_counts_and_isin(values: Any) -> None:
    frame = pd.DataFrame({"g": values})
    labels, codes, ranks = frames.category_codes(frame, "g", 2)
    assert [labels[k] for k in np.argsort(ranks)] == sorted(labels)
    top = frame["g"].value_counts().index[:2]
    assert labels == [str(v) for v in top]
    assert codes.dtype == np.int16
    column = frame["g"].astype(object)  # pandas' isin fails on arrow dictionary columns
    for k, value in enumerate(top):
        np.testing.assert_array_equal(codes == k, column.isin([value]).to_numpy(bool))
    np.testing.assert_array_equal(codes < 0, (~column.isin(list(top))).to_numpy(bool))


def test_plot_source_groups_are_memoized_and_swept() -> None:
    frame = _long()
    source = PlotSource(frame)
    groups = source.groups("g", 3)
    assert source.groups("g", 3) is groups
    rows = source.group_rows("g", 3)
    assert source.group_rows("g", 3) is rows
    assert rows.members[0].dtype == np.int32
    assert sum(len(m) for m in rows.members) + len(rows.other) == len(frame)
    assert 3 in rows.other  # the nulls are "other"
    source.sweep()  # used since the last sweep: kept
    assert source.groups("g", 3) is groups
    source.sweep()
    source.sweep()  # not used by the last prepare: dropped
    assert source.groups("g", 3) is not groups


def test_group_density_counts_each_group() -> None:
    rng = np.random.default_rng(1)
    n = 50_000
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    codes = rng.integers(-1, 3, n).astype(np.int16)
    x[7] = np.nan
    counts = reduce.group_density(x, y, codes, 3, 40, 30, (-2.0, 2.0), (-2.0, 2.0))
    assert counts.shape == (4, 30, 40)
    for k in range(3):
        grid = reduce.density(x[codes == k], y[codes == k], 40, 30, (-2.0, 2.0), (-2.0, 2.0))
        np.testing.assert_array_equal(counts[k], grid.counts)
    rest = reduce.density(x[codes < 0], y[codes < 0], 40, 30, (-2.0, 2.0), (-2.0, 2.0))
    np.testing.assert_array_equal(counts[3], rest.counts)


def test_colour_needs_one_value_column() -> None:
    with pytest.raises(ValueError, match="exactly one value column"):
        LinePlot.Params(y=["v", "w"], color="g")
    assert LinePlot.Params(y=["v"], color="").color is None  # empty chooser: not set


# --- scatter -------------------------------------------------------------------------------


def test_scatter_by_group_draws_what_the_code_plots() -> None:
    frame = _long()
    record = ScatterPlot.record(x="v", y="w", color="g", groups=3)
    data = ScatterPlot.prepare(record.params, PlotSource(frame), View())
    layers = data.layers
    assert all(isinstance(layer, XYLayer) for layer in layers)
    assert [layer.name for layer in layers][-1] == OTHER
    assert [layer.muted for layer in layers] == [False, False, False, True]
    calls = _calls(record, frame)
    assert len(calls) == len(layers)
    for layer, (rows, kind, kwargs) in zip(layers, calls, strict=True):
        assert isinstance(layer, XYLayer)
        assert kind == "scatter"
        assert kwargs["label"] == layer.name or str(kwargs["label"]) == layer.name
        np.testing.assert_array_equal(layer.x, rows["v"].to_numpy(float, na_value=np.nan))
        np.testing.assert_array_equal(layer.y, rows["w"].to_numpy(float, na_value=np.nan))
    assert [c[2]["color"] for c in calls] == ["C0", "C1", "C2", "0.6"]


def test_scatter_by_group_without_other_has_no_grey_layer() -> None:
    frame = _long().dropna(subset=["g"])
    record = ScatterPlot.record(x="v", y="w", color="g", groups=10)
    data = ScatterPlot.prepare(record.params, PlotSource(frame), View())
    assert OTHER not in [layer.name for layer in data.layers]
    assert len(_calls(record, frame)) == len(data.layers)


def test_large_scatter_by_group_is_a_coloured_density() -> None:
    frame = _long(30_000)
    params = ScatterPlot.Params(x="v", y="w", color="g", groups=2, max_points=1000)
    source = PlotSource(frame)
    data = ScatterPlot.prepare(params, source, View(200, 100))
    [layer] = data.layers
    assert isinstance(layer, GroupDensityLayer)
    assert layer.other
    assert layer.counts.shape == (3, 100, 200)
    groups = source.groups("g", 2)
    assert layer.names == (*groups.labels, OTHER)
    assert int(layer.counts[0].sum()) == len(source.group_rows("g", 2).members[0])
    assert int(layer.counts.sum()) == len(frame)  # nulls count as other
    zoomed = ScatterPlot.prepare(params, source, View(200, 100, (-0.05, 0.05), (-0.05, 0.05)))
    assert all(isinstance(layer, XYLayer) for layer in zoomed.layers)  # few points: markers


# --- line ----------------------------------------------------------------------------------


@pytest.mark.parametrize("x", ["t", None])
def test_line_by_group_draws_what_the_code_plots(x: str | None) -> None:
    frame = _long().sort_values("w")  # an index that is not the row number
    if x is not None:
        frame = frame.sort_values("t")
    record = LinePlot.record(x=x, y=["v"], color="g", groups=3)
    data = LinePlot.prepare(record.params, PlotSource(frame), View())
    assert [layer.name for layer in data.layers] == [
        str(v) for v in frame["g"].value_counts().index[:3]
    ]
    assert "not drawn" in data.note  # the rest is no line
    calls = _calls(record, frame)
    assert len(calls) == 3
    for layer, (rows, kind, kwargs) in zip(data.layers, calls, strict=True):
        assert isinstance(layer, XYLayer)
        assert kind == "line"
        assert kwargs["y"] == "v"
        xs = rows.index.to_numpy(float) if x is None else rows["t"].to_numpy(float)
        np.testing.assert_array_equal(layer.x, xs)
        np.testing.assert_array_equal(layer.y, rows["v"].to_numpy(float))


def test_large_line_by_group_is_reduced_per_group_and_zoom_gathers_the_view() -> None:
    n = 400_000
    frame = _long(n, groups=4)
    params = LinePlot.Params(x="t", y=["v"], color="g", groups=4)
    source = PlotSource(frame)
    data = LinePlot.prepare(params, source, View(500, 300))
    assert "min / max per pixel" in data.note
    assert all(len(layer.x) <= 4 * 500 for layer in data.layers)
    y = frame["v"].to_numpy(float)
    codes = source.groups("g", 4).codes
    for k, layer in enumerate(data.layers):
        assert isinstance(layer, XYLayer)
        assert layer.y.max() == y[codes == k].max()  # spikes of each group survive
    zoomed = LinePlot.prepare(params, source, View(500, 300, (1000.0, 1100.0)))
    for k, layer in enumerate(zoomed.layers):
        rows = np.flatnonzero(codes == k)
        inside = rows[(rows >= 1000) & (rows <= 1100)]
        assert isinstance(layer, XYLayer)
        # the group's rows in view plus its neighbours on each side, unreduced
        assert layer.x[0] < 1000 <= inside[0]
        assert layer.x[-1] > 1100 >= inside[-1]
        np.testing.assert_array_equal(layer.x[1:-1], inside.astype(float))


def test_line_by_group_with_x_sorted_per_group_only_uses_min_max() -> None:
    """Long data sorted by group, then time: x is unsorted overall, sorted per group."""
    n = 100_000
    frame = _long(n, groups=3).dropna(subset=["g"]).sort_values(["g", "t"])
    frame = frame.reset_index(drop=True)
    params = LinePlot.Params(x="t", y=["v"], color="g")
    source = PlotSource(frame)
    assert not source.is_sorted("t")
    data = LinePlot.prepare(params, source, View(300, 200))
    assert data.note == "min / max per pixel"
    for layer in data.layers:
        assert isinstance(layer, XYLayer)
        assert np.all(np.diff(layer.x) >= 0)


# --- review findings (PR #62) --------------------------------------------------------------


@pytest.mark.parametrize("kind", ["line", "scatter"])
def test_grouped_code_with_braces_in_column_names(kind: str) -> None:
    frame = _long().rename(columns={"v": "price {USD}", "g": "group {"})
    if kind == "line":
        record = LinePlot.record(y=["price {USD}"], color="group {", groups=2)
    else:
        record = ScatterPlot.record(x="price {USD}", y="w", color="group {", groups=2)
    calls = _calls(record, frame)
    assert len(calls) == (2 if kind == "line" else 3)
    assert calls[0][2]["y" if kind == "line" else "x"] == "price {USD}"


@pytest.mark.parametrize(
    "record",
    [
        LinePlot.record(y=["v"], color="g"),
        ScatterPlot.record(x="v", y="w", color="g"),
    ],
    ids=["line", "scatter"],
)
def test_colour_by_a_column_of_mixed_types(record: PlotRecord) -> None:
    """`value_counts` + `isin` work on unorderable values: so does the dock."""
    frame = pd.DataFrame({
        "v": np.arange(8.0),
        "w": np.arange(8.0)[::-1],
        "g": np.array(["A", 1, "B", 2, "A", 1, "A", "B"], dtype=object),
    })
    kind = default_plots()[record.plot_id]
    data = kind.prepare(record.params, PlotSource(frame), View())
    assert [layer.name for layer in data.layers] == [
        str(v) for v in frame["g"].value_counts().index
    ]
    assert len(_calls(record, frame)) == 4
