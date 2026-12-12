"""Box plot and heatmap kinds: statistics, reduction and their generated matplotlib code."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from datacook.engine.plots import (
    BoxLayer,
    MatrixLayer,
    PlotRecord,
    PlotSource,
    View,
    plot_code,
    reduce,
)
from datacook.engine.plots.kinds import BoxPlot, HeatmapPlot


def _mpl_box_stats(x: np.ndarray) -> dict[str, Any]:
    """`matplotlib.cbook.boxplot_stats(x, whis=1.5)` (matplotlib 3.10), for comparison."""
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    loval, hival = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    wiskhi = x[x <= hival]
    whishi = q3 if len(wiskhi) == 0 or np.max(wiskhi) < q3 else np.max(wiskhi)
    wisklo = x[x >= loval]
    whislo = q1 if len(wisklo) == 0 or np.min(wisklo) > q1 else np.min(wisklo)
    fliers = np.concatenate([x[x < whislo], x[x > whishi]])
    return {"q1": q1, "med": med, "q3": q3, "whislo": whislo, "whishi": whishi, "fliers": fliers}


class _Axes:
    """Records the matplotlib `Axes` calls of generated code."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Any:
        def record(*args: Any, **kwargs: Any) -> str:
            self.calls.append((name, args, kwargs))
            return name

        return record

    def call(self, name: str) -> tuple[tuple[Any, ...], dict[str, Any]]:
        [found] = [(a, k) for n, a, k in self.calls if n == name]
        return found


def _run(record: PlotRecord, frame: pd.DataFrame) -> _Axes:
    ax = _Axes()
    fig = SimpleNamespace(colorbar=lambda *a, **k: None)
    plt = SimpleNamespace(subplots=lambda: (fig, ax))
    exec(plot_code(record, "df"), {"df": frame, "plt": plt, "np": np})
    return ax


def _frame(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    v[rng.integers(0, n, 30)] *= 8  # outliers
    frame = pd.DataFrame({
        "v": v,
        "g": rng.choice(["a", "b", "c", "d"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "h": rng.choice(["x", "y", "z"], n),
        "k": rng.integers(0, 5, n),
    })
    frame.loc[[1, 2], "v"] = None
    frame.loc[[5], "g"] = None
    frame = frame.convert_dtypes(dtype_backend="pyarrow")
    frame["c"] = pd.Categorical(rng.choice(["lo", "mid", "hi"], n), ["lo", "mid", "hi"])
    frame.loc[frame["g"].eq("d") & frame["h"].eq("x"), "v"] = None  # an all-null cell
    return frame


# --- box statistics ------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_box_stats_match_matplotlib(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.standard_normal(5000), rng.standard_normal(40) * 10, [np.nan]])
    stats = reduce.box_stats(x)
    ref = _mpl_box_stats(x[~np.isnan(x)])
    assert stats.exact
    assert stats.count == 5040
    assert (stats.q1, stats.median, stats.q3) == (ref["q1"], ref["med"], ref["q3"])
    assert (stats.low, stats.high) == (ref["whislo"], ref["whishi"])
    assert stats.outliers == len(ref["fliers"])
    np.testing.assert_array_equal(np.sort(stats.fliers), np.sort(ref["fliers"]))


def test_box_stats_edge_cases() -> None:
    empty = reduce.box_stats(np.array([np.nan, np.nan]))
    assert empty.count == 0
    assert np.isnan(empty.median)
    constant = reduce.box_stats(np.full(10, 3.0))
    assert (constant.q1, constant.low, constant.high, constant.outliers) == (3.0, 3.0, 3.0, 0)
    # no value inside the upper fence above q3: the whisker ends at q3 (matplotlib rule)
    gap = reduce.box_stats(np.array([0.0, 0.0, 0.0, 1.0, 100.0]))
    ref = _mpl_box_stats(np.array([0.0, 0.0, 0.0, 1.0, 100.0]))
    assert (gap.low, gap.high) == (ref["whislo"], ref["whishi"])


def test_box_stats_sample_above_the_limit() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal(200_000)
    stats = reduce.box_stats(x, exact_limit=20_000)
    ref = _mpl_box_stats(x)
    assert not stats.exact
    # quartiles from 20k samples: within a few thousandths of a standard deviation
    for got, want in ((stats.q1, ref["q1"]), (stats.median, ref["med"]), (stats.q3, ref["q3"])):
        assert abs(got - want) < 0.03
    # whiskers and outliers still come from every value (for the sampled fences)
    assert stats.outliers == int(((x < stats.low) | (x > stats.high)).sum())
    assert stats.count == len(x)


def test_box_stats_draw_only_the_most_extreme_outliers() -> None:
    rng = np.random.default_rng(6)
    x = np.concatenate([rng.standard_normal(10_000), rng.standard_normal(3000) * 50])
    stats = reduce.box_stats(x, max_fliers=100)
    assert stats.outliers > 100
    assert len(stats.fliers) == 100
    assert stats.fliers.min() == x.min()
    assert stats.fliers.max() == x.max()


# --- box plot ------------------------------------------------------------------------------


@pytest.mark.parametrize("by", [None, "g"])
def test_box_plot_draws_what_the_code_plots(by: str | None) -> None:
    frame = _frame()
    record = BoxPlot.record(column="v", by=by, groups=3)
    data = BoxPlot.prepare(record.params, PlotSource(frame), View())
    [layer] = data.layers
    assert isinstance(layer, BoxLayer)
    args, kwargs = _run(record, frame).call("boxplot")
    boxes = args[0]
    assert list(layer.labels) == [str(label) for label in kwargs["tick_labels"]]
    assert len(boxes) == len(layer.labels) == (1 if by is None else 3)
    for i, values in enumerate(boxes):
        ref = _mpl_box_stats(np.asarray(values, dtype=float))
        assert (layer.q1[i], layer.median[i], layer.q3[i]) == (ref["q1"], ref["med"], ref["q3"])
        assert (layer.low[i], layer.high[i]) == (ref["whislo"], ref["whishi"])
        np.testing.assert_array_equal(np.sort(layer.fliers[i]), np.sort(ref["fliers"]))
        assert layer.counts[i] == len(values)
    if by is not None:
        assert "other groups not drawn" in data.note  # group "d" and the null


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (np.array([1.0, np.inf, 2.0]), ValueError),
        (np.array([True, False, True]), TypeError),
        (pd.date_range("2024-01-01", periods=3), TypeError),
    ],
)
def test_box_plot_rejects_what_has_no_quartiles(values: Any, error: type) -> None:
    frame = pd.DataFrame({"c": values})
    with pytest.raises(error, match="'c'"):
        BoxPlot.prepare(BoxPlot.Params(column="c"), PlotSource(frame), View())


def test_box_plot_with_an_all_missing_group() -> None:
    frame = pd.DataFrame({"v": [1.0, 2.0, 3.0, None, None], "g": ["a", "a", "a", "b", "b"]})
    data = BoxPlot.prepare(BoxPlot.Params(column="v", by="g"), PlotSource(frame), View())
    [layer] = data.layers
    assert isinstance(layer, BoxLayer)
    assert layer.labels == ("a", "b")
    assert np.isnan(layer.median[1])
    assert layer.counts.tolist() == [3, 0]
    assert data.y_bounds is not None
    assert np.isfinite(data.y_bounds).all()


def test_box_defaults_and_accepts() -> None:
    columns = [("flag", "bool"), ("t", "timestamp[us][pyarrow]"), ("v", "double[pyarrow]")]
    assert BoxPlot.defaults(columns, "flag") == {"column": "v"}
    assert not BoxPlot.accepts("timestamp[us][pyarrow]")
    assert not BoxPlot.accepts("bool")


# --- heatmap -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "record",
    [
        HeatmapPlot.record(x="g", y="h"),
        HeatmapPlot.record(x="g", y="k", value="v", agg="mean", top=3),
        HeatmapPlot.record(x="k", y="h", value="v", agg="max"),
        HeatmapPlot.record(x="g", y="h", value="v", agg="sum"),
        HeatmapPlot.record(x="g", y="h", value="v", agg="count"),
        HeatmapPlot.record(x="c", y="g", value="v", agg="median", top=2),
    ],
    ids=["count", "mean-top", "max", "sum-null-cell", "count-values", "categorical-median"],
)
def test_heatmap_draws_what_the_code_plots(record: PlotRecord) -> None:
    frame = _frame()
    data = HeatmapPlot.prepare(record.params, PlotSource(frame), View())
    [layer] = data.layers
    assert isinstance(layer, MatrixLayer)
    ax = _run(record, frame)
    (image,), kwargs = ax.call("imshow")
    assert kwargs["origin"] == "lower"  # row 0 at the bottom, like the dock
    np.testing.assert_array_equal(layer.values, image)
    (_positions, x_labels), _kw = ax.call("set_xticks")
    (_positions, y_labels), _kw = ax.call("set_yticks")
    assert list(layer.x_labels) == x_labels
    assert list(layer.y_labels) == y_labels
    assert data.note


def test_heatmap_counts_and_empty_cells() -> None:
    frame = pd.DataFrame({"a": ["p", "p", "q", "q", "q"], "b": ["u", "v", "u", "u", None]})
    data = HeatmapPlot.prepare(HeatmapPlot.Params(x="a", y="b"), PlotSource(frame), View())
    [layer] = data.layers
    assert isinstance(layer, MatrixLayer)
    assert (layer.x_labels, layer.y_labels) == (("p", "q"), ("u", "v"))
    np.testing.assert_array_equal(layer.values, [[1.0, 2.0], [1.0, np.nan]])


def test_heatmap_params() -> None:
    with pytest.raises(ValueError, match="value column"):
        HeatmapPlot.Params(x="a", y="b", agg="mean")
    with pytest.raises(ValueError, match="two different"):
        HeatmapPlot.Params(x="a", y="a")
    columns = [("v", "double[pyarrow]"), ("a", "string[pyarrow]"), ("b", "category")]
    assert HeatmapPlot.defaults(columns, None) == {"x": "a", "y": "b"}


# --- review findings (PR #62) --------------------------------------------------------------


def test_box_stats_keep_the_most_extreme_outlier_of_a_small_tail() -> None:
    """Proportional split of the drawn outliers: a one-outlier tail still gets its one."""
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.random(10_000), -10 - rng.random(2000), [1e6]])  # 2000 low, 1 high
    stats = reduce.box_stats(x, max_fliers=1000)
    assert stats.outliers == 2001
    assert len(stats.fliers) == 1000
    assert stats.fliers.max() == 1e6
    assert stats.fliers.min() == x.min()
    frame = pd.DataFrame({"v": x})
    data = BoxPlot.prepare(BoxPlot.Params(column="v"), PlotSource(frame), View())
    assert data.y_bounds is not None
    assert data.y_bounds[1] == 1e6


def test_heatmap_code_with_braces_in_column_names() -> None:
    frame = _frame().rename(columns={"v": "price {USD}"})
    record = HeatmapPlot.record(x="g", y="h", value="price {USD}", agg="mean")
    data = HeatmapPlot.prepare(record.params, PlotSource(frame), View())
    [layer] = data.layers
    assert isinstance(layer, MatrixLayer)
    (image,), _kwargs = _run(record, frame).call("imshow")
    np.testing.assert_array_equal(layer.values, image)


@pytest.mark.parametrize("by", ["g", "h"])
def test_box_and_heatmap_on_a_column_of_mixed_types(by: str) -> None:
    """Unorderable values (an object column of str and int): `groupby` still sorts them."""
    frame = pd.DataFrame({
        "v": np.arange(8.0),
        "g": np.array(["A", 1, "B", 2, "A", 1, "A", "B"], dtype=object),
        "h": np.array(["x", "y", 3, "y", "x", "y", "x", "y"], dtype=object),
    })
    box = BoxPlot.record(column="v", by=by)
    [layer] = BoxPlot.prepare(box.params, PlotSource(frame), View()).layers
    assert isinstance(layer, BoxLayer)
    _args, kwargs = _run(box, frame).call("boxplot")
    assert list(layer.labels) == kwargs["tick_labels"]
    heatmap = HeatmapPlot.record(x="g", y="h", value="v", agg="sum")
    [matrix] = HeatmapPlot.prepare(heatmap.params, PlotSource(frame), View()).layers
    assert isinstance(matrix, MatrixLayer)
    ax = _run(heatmap, frame)
    (image,), _kwargs = ax.call("imshow")
    np.testing.assert_array_equal(matrix.values, image)
    (_positions, x_labels), _kw = ax.call("set_xticks")
    (_positions, y_labels), _kw = ax.call("set_yticks")
    assert (list(matrix.x_labels), list(matrix.y_labels)) == (x_labels, y_labels)
