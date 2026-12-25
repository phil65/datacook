"""Plot dock (WP5.1): follows the displayed frame and column, draws reduced data, copies code."""

import ast
import threading

import numpy as np
import pandas as pd
import pytest

from datacook.app.docks import plots
from datacook.app.mainwindow import MainWindow
from datacook.engine.ops import sources
from datacook.engine.plots import (
    BinsLayer,
    BoxLayer,
    CategoryLayer,
    DensityLayer,
    GroupDensityLayer,
    MatrixLayer,
    XYLayer,
)
from tests.app.conftest import check_invariant, drain


pytest.importorskip("pyqtgraph")


def _frame(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "t": pd.date_range("2024-01-01", periods=n, freq="min"),
        "v": np.cumsum(rng.standard_normal(n)),
        "w": rng.standard_normal(n),
        "g": rng.choice(["a", "b", "c"], n),
    }).convert_dtypes(dtype_backend="pyarrow")


def _root(app, fake, frame: pd.DataFrame | None = None) -> str:
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}), name="raw")
    fake.put(root, _frame() if frame is None else frame)
    drain(app)
    return root


def _wait(qtbot, app, condition) -> None:
    def check() -> bool:
        drain(app)
        return bool(condition())

    qtbot.waitUntil(check, timeout=5000)


@pytest.fixture
def dock(qtbot, app) -> plots.PlotDock:
    widget = plots.PlotDock(app)
    qtbot.addWidget(widget)
    widget.resize(900, 400)
    widget.show()
    return widget


def _layer(dock: plots.PlotDock):
    assert dock.view is not None
    data = dock.view.data
    assert data is not None
    return data.layers[0]


def test_dock_plots_the_current_node_and_follows_the_column(qtbot, app, fake, dock) -> None:
    assert dock.record is None  # nothing selected
    app.state.current = _root(app, fake)
    _wait(qtbot, app, lambda: dock.view.data is not None)
    # default kind: histogram of the first numeric column
    assert dock.record is not None
    assert dock.record.plot_id == "histogram"
    assert dock.record.params.column == "v"
    layer = _layer(dock)
    assert isinstance(layer, BinsLayer)
    assert layer.heights.sum() == 500
    assert "500 rows" in dock.status.text()
    app.state.column = "w"
    _wait(qtbot, app, lambda: _layer(dock).name == "w")
    app.state.column = "g"  # text: the histogram keeps its column
    drain(app)
    assert dock.record.params.column == "w"
    check_invariant(app)


@pytest.mark.parametrize(
    ("kind", "params", "layer_type"),
    [
        ("line", {"x": "t", "y": ["v", "w"]}, XYLayer),
        ("scatter", {"x": "v", "y": "w"}, XYLayer),
        ("scatter", {"x": "v", "y": "w", "max_points": 10}, DensityLayer),
        ("bar", {"x": "g"}, CategoryLayer),
        ("line", {"x": "t", "y": ["v"], "color": "g"}, XYLayer),
        ("scatter", {"x": "v", "y": "w", "color": "g"}, XYLayer),
        ("scatter", {"x": "v", "y": "w", "color": "g", "max_points": 10}, GroupDensityLayer),
        ("box", {"column": "v", "by": "g"}, BoxLayer),
        ("box", {"column": "w"}, BoxLayer),
        ("heatmap", {"x": "g", "y": "v", "top": 5}, MatrixLayer),
        ("heatmap", {"x": "g", "y": "v", "value": "w", "agg": "mean"}, MatrixLayer),
    ],
)
def test_kinds_draw_their_layers(qtbot, app, fake, dock, kind, params, layer_type) -> None:
    app.state.current = _root(app, fake)
    dock.set_kind(kind)
    dock.set_params(**params)
    _wait(qtbot, app, lambda: dock.view.data is not None and isinstance(_layer(dock), layer_type))
    assert dock.view.items()
    if kind == "line":
        assert dock.view.data.x_kind == "time"
        assert len(dock.view.data.layers) == (3 if "color" in params else 2)
    if "color" in params:  # one legend entry per group
        assert len(dock.view.legend.items) == 3
    dock.view.plot.grab()  # paints (coloured density, boxes, matrix + colour bar)
    if kind == "heatmap":  # the colour bar goes with the next plot
        assert dock.view._colorbar is not None
        dock.set_kind("histogram")
        _wait(qtbot, app, lambda: dock.view.data is not None and dock.view._colorbar is None)


def test_large_line_is_reduced_and_zoom_refines(qtbot, app, fake, dock) -> None:
    frame = pd.DataFrame({"v": np.cumsum(np.random.default_rng(1).standard_normal(400_000))})
    app.state.current = _root(app, fake, frame)
    dock.set_kind("line")
    dock.set_params(y=["v"])
    _wait(qtbot, app, lambda: dock.view.data is not None and dock.view.data.note)
    assert dock.view.data.points < 20_000  # min / max per pixel, not 400k points
    dock.view.view_box.setXRange(1000, 1200, padding=0)  # zoom in: all rows of the range
    _wait(qtbot, app, lambda: dock.view.data is not None and not dock.view.data.note)
    assert 200 <= len(_layer(dock).x) <= 210


def test_new_frame_replaces_the_source_and_bad_columns_show_an_error(
    qtbot, app, fake, dock
) -> None:
    root = _root(app, fake)
    app.state.current = root
    _wait(qtbot, app, lambda: dock.view.data is not None)
    old = dock.source
    dock.set_kind("histogram")
    dock.set_params(column="g")  # text column
    _wait(qtbot, app, lambda: "Cannot plot" in dock.status.text())
    app.state.current = None
    drain(app)
    assert dock.source is None  # no frame kept once nothing is shown
    assert old is not None
    check_invariant(app)


def test_copy_code_is_a_script_for_the_node(qtbot, app, fake, dock) -> None:
    app.state.current = _root(app, fake)
    _wait(qtbot, app, lambda: dock.view.data is not None)
    dock.set_kind("bar")
    dock.set_params(x="g")
    dock.copy_code()
    tree = ast.parse(dock.last_code)
    assert tree.body
    assert "import matplotlib.pyplot as plt" in dock.last_code
    assert '["g"].value_counts().head(30).plot.bar(ax=ax)' in dock.last_code
    assert dock.last_code.rstrip().endswith("plt.show()")


def test_hidden_dock_does_no_work_until_shown(qtbot, app, fake) -> None:
    window = MainWindow(app, modules=("datacook.app.docks.code", "datacook.app.docks.plots"))
    qtbot.addWidget(window)
    window.show()
    dock = window.widgets["plots"]
    assert isinstance(dock, plots.PlotDock)
    app.state.current = _root(app, fake)  # the dock is a tab behind Code
    drain(app)
    assert dock.view is None  # nothing prepared, the renderer (pyqtgraph) not even created
    window.docks["plots"].raise_()
    _wait(qtbot, app, lambda: dock.view.data is not None)


def test_without_pyqtgraph_the_dock_still_gives_the_code(qtbot, app, fake, monkeypatch) -> None:
    monkeypatch.setattr(plots, "plot_view_class", lambda *_a: None)
    dock = plots.PlotDock(app)
    qtbot.addWidget(dock)
    dock.show()
    app.state.current = _root(app, fake)
    drain(app)
    assert dock.view is None
    assert "plots" in dock.placeholder.text()
    assert dock.record is not None
    dock.copy_code()
    assert 'ax.hist(df["v"].dropna(), bins=50)' in dock.last_code


def test_bars_with_infinite_or_missing_heights_draw(qtbot, app, fake, dock) -> None:
    frame = pd.DataFrame({"g": ["a", "b", "c", "d"], "v": [1.0, np.inf, np.nan, -2.0]})
    app.state.current = _root(app, fake, frame)
    dock.set_kind("bar")
    dock.set_params(x="g", y="v", agg="max")
    _wait(
        qtbot, app, lambda: dock.view.data is not None and isinstance(_layer(dock), CategoryLayer)
    )
    dock.view.plot.grab()  # paints
    [item] = dock.view.items()
    rect = item.boundingRect()
    assert np.isfinite([rect.top(), rect.bottom(), rect.left(), rect.right()]).all()
    (_x0, _x1), (y0, y1) = dock.view.view_box.viewRange()
    assert y0 < -2.0
    assert 1.0 < y1 < 10.0


def test_fit_resets_the_zoom_of_any_kind(qtbot, app, fake, dock) -> None:
    app.state.current = _root(app, fake)  # histogram: not zoomable, nothing re-prepared
    _wait(qtbot, app, lambda: dock.view.data is not None)
    qtbot.wait(200)  # first layout settled
    dock.fit_button.click()
    _wait(qtbot, app, lambda: "Preparing" not in dock.status.text())
    fitted = dock.view.view_box.viewRange()
    for _ in range(2):
        dock.view.view_box.setXRange(0, 1, padding=0)
        qtbot.wait(150)  # past the view debounce
        drain(app)
        assert dock.view.view_box.viewRange()[0] == [0.0, 1.0]
        dock.fit_button.click()
        _wait(qtbot, app, lambda: dock.view.view_box.viewRange() == fitted)


def test_a_new_frame_without_the_plotted_column_gets_defaults(qtbot, app, fake, dock) -> None:
    app.state.current = _root(app, fake)
    _wait(qtbot, app, lambda: dock.view.data is not None)
    assert dock.record.params.column == "v"
    other = app.commands.add_node(sources.InlineData.record(data={"b": [1]}), name="other")
    fake.put(other, pd.DataFrame({"x": np.arange(10.0), "y": np.arange(10.0)}))
    drain(app)
    app.state.current = other
    _wait(qtbot, app, lambda: _layer(dock).name == "x")
    assert dock.record.params.column == "x"
    assert "Cannot plot" not in dock.status.text()


def test_a_frame_change_while_hidden_drops_the_running_job(
    qtbot, app, fake, dock, monkeypatch
) -> None:
    release, finished = threading.Event(), threading.Event()
    prepare = plots._prepare

    def slow(*args):
        release.wait(5)
        try:
            return prepare(*args)
        finally:
            finished.set()

    monkeypatch.setattr(plots, "_prepare", slow)
    app.state.current = _root(app, fake)
    _wait(qtbot, app, lambda: dock.view is not None)  # the job runs
    dock.set_shown(False)  # tab hidden
    app.state.current = None  # then the frame goes away
    drain(app)
    release.set()
    assert finished.wait(5)
    qtbot.wait(50)
    drain(app)
    assert dock.view.data is None  # the old frame's plot is not drawn


def test_the_old_form_of_another_kind_no_longer_reaches_the_dock(qtbot, app, fake, dock) -> None:
    app.state.current = _root(app, fake)
    _wait(qtbot, app, lambda: dock.view.data is not None)
    old = dock.form
    assert old is not None
    params = old.get_value()
    dock.set_kind("scatter")
    old.value_changed.emit(params)  # a debounce firing before deleteLater ran
    assert dock.kind.id == "scatter"
    assert dock.record is None or type(dock.record.params) is dock.kind.Params


def test_a_preview_plot_says_it_shows_only_the_first_rows(qtbot, app, fake, dock) -> None:
    app.preview.slot.show(None, _frame(10))
    app.state.display = "preview"
    _wait(qtbot, app, lambda: dock.view is not None and dock.view.data is not None)
    assert "preview: first 10 rows" in dock.status.text()
    app.state.display = "node"
    app.state.current = _root(app, fake)
    _wait(qtbot, app, lambda: "500 rows" in dock.status.text())
    assert "preview" not in dock.status.text()


@pytest.mark.parametrize(
    ("kind", "params", "frame"),
    [
        ("box", {"column": "v", "by": "g"}, pd.DataFrame({"v": [1.0, 2.0], "g": [None, None]})),
        ("box", {"column": "v", "by": "g"}, pd.DataFrame({"v": [], "g": []}, dtype=float)),
        (  # all-null colour column, x all NaN: no group and no "other" in the density
            "scatter",
            {"x": "v", "y": "w", "color": "g", "max_points": 2},
            pd.DataFrame({"v": [np.nan] * 5, "w": [1.0] * 5, "g": [None] * 5}),
        ),
    ],
    ids=["box-null-groups", "box-empty-frame", "group-density-no-groups"],
)
def test_plots_without_any_group_draw(qtbot, kind, params, frame) -> None:
    from datacook.app.widgets.plotview import PlotView
    from datacook.engine.plots import PlotSource, View, default_plots

    plot_kind = default_plots()[kind]
    data = plot_kind.prepare(plot_kind.Params(**params), PlotSource(frame), View(200, 100))
    view = PlotView()
    qtbot.addWidget(view)
    view.show_data(data, fit=True)
    assert view.data is data
    view.plot.grab()
