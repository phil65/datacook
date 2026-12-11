"""Plot dock (WP5.1): follows the displayed frame and column, draws reduced data, copies code."""

import ast

import numpy as np
import pandas as pd
import pytest

from datacook.app.docks import plots
from datacook.app.mainwindow import MainWindow
from datacook.engine.ops import sources
from datacook.engine.plots import BinsLayer, CategoryLayer, DensityLayer, XYLayer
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
        assert len(dock.view.data.layers) == 2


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
    monkeypatch.setattr(plots, "plot_view_class", lambda: None)
    dock = plots.PlotDock(app)
    qtbot.addWidget(dock)
    dock.show()
    app.state.current = _root(app, fake)
    drain(app)
    assert dock.view is None
    assert "plots" in dock.placeholder.text()
    assert dock.record is not None
    dock.copy_code()
    assert '["v"].plot.hist(bins=50, ax=ax)' in dock.last_code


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
