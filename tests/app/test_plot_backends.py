"""Plot renderers: the `PlotCanvas` interface on both backends, choosing one in the dock.

fastplotlib tests need a GPU adapter (a software one like lavapipe is fine) and skip
without one or without the `gpuplots` extra.
"""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from datacook.app.docks import plots
from datacook.app.widgets import plotbackends
from datacook.engine.plots import PlotSource, View, default_plots
from tests.app.conftest import drain


pytest.importorskip("pyqtgraph")


def _frame(n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "t": pd.date_range("2024-01-01", periods=n, freq="min"),
        "v": np.cumsum(rng.standard_normal(n)) + 1e6,  # an offset float32 would round
        "w": rng.standard_normal(n),
        "g": rng.choice(["a", "b", "c"], n),
        "h": rng.choice(["x", "y"], n),
    }).convert_dtypes(dtype_backend="pyarrow")


CASES = {
    "line": ("line", {"x": "t", "y": ["v"]}),
    "line-groups": ("line", {"x": "t", "y": ["v"], "color": "g"}),
    "scatter": ("scatter", {"x": "v", "y": "w", "max_points": 100}),
    "scatter-markers": ("scatter", {"x": "v", "y": "w"}),
    "scatter-groups": ("scatter", {"x": "v", "y": "w", "color": "g", "max_points": 100}),
    "histogram": ("histogram", {"column": "w"}),
    "bar": ("bar", {"x": "g"}),
    "box": ("box", {"column": "w", "by": "g"}),
    "heatmap": ("heatmap", {"x": "g", "y": "h"}),
}


@pytest.fixture(scope="module")
def gpu() -> plotbackends.GpuAdapter:
    if not plotbackends.FASTPLOTLIB.installed():
        pytest.skip("the gpuplots extra is not installed")
    try:
        return plotbackends.probe_gpu()
    except plotbackends.GpuUnavailableError as e:
        pytest.skip(f"no GPU adapter: {e}")


@pytest.fixture(params=["pyqtgraph", "fastplotlib"])
def canvas(request, qtbot):
    backend = plotbackends.BACKENDS[request.param]
    if backend.gpu:
        request.getfixturevalue("gpu")
    widget = backend.canvas_class()()
    qtbot.addWidget(widget)
    widget.resize(700, 400)
    widget.show()
    return widget


def _prepare(case: str, view: View) -> object:
    kind_id, params = CASES[case]
    kind = default_plots()[kind_id]
    return kind.prepare(kind.Params(**params), PlotSource(_frame()), view)


@pytest.mark.parametrize("case", list(CASES))
def test_canvas_draws_every_kind_and_fits(canvas, case) -> None:
    data = _prepare(case, canvas.view(ranges=False))
    assert plotbackends.can_draw(canvas, data)
    canvas.show_data(data, fit=True)
    assert canvas.data is data
    assert canvas.items()
    image = canvas.grab_image()
    assert not image.isNull()
    assert image.width() > 100
    view = canvas.view()
    assert view.width > 50
    assert view.height > 50
    assert view.x_range is not None
    assert view.y_range is not None
    if data.x_bounds is not None and case.startswith(("line", "scatter")):
        (x0, x1), (lo, hi) = view.x_range, data.x_bounds
        span = hi - lo
        assert x0 <= lo + 1e-6 * span
        assert x1 >= hi - 1e-6 * span
        assert x1 - x0 < 1.2 * span  # and not much more
    if hasattr(canvas, "figure"):  # fastplotlib: settled, rulers meet in a corner
        assert canvas._margins == canvas._measured_margins()
        axes = canvas.subplot.axes
        assert np.isclose(axes.x.start_pos[0], axes.y.start_pos[0])
        assert np.isclose(axes.y.start_pos[1], axes.x.start_pos[1])
    canvas.clear()
    assert canvas.data is None


@pytest.mark.parametrize("case", ["line", "scatter", "heatmap"])
def test_canvas_draws_no_rows(canvas, case) -> None:
    """A filter that leaves no rows (wgpu takes no zero-size buffer, an image needs cells)."""
    kind_id, params = CASES[case]
    kind = default_plots()[kind_id]
    empty = _frame().iloc[:0]
    data = kind.prepare(kind.Params(**params), PlotSource(empty), canvas.view(ranges=False))
    canvas.show_data(data, fit=True)
    assert not canvas.grab_image().isNull()
    assert canvas.data is data


def test_zoom_into_an_empty_region(canvas) -> None:
    kind = default_plots()["scatter"]
    params = kind.Params(x="v", y="w", max_points=100)
    source = PlotSource(_frame())
    canvas.show_data(kind.prepare(params, source, canvas.view(ranges=False)), fit=True)
    far = View(600, 300, (1e9, 2e9), (1e9, 2e9))
    data = kind.prepare(params, source, far)
    assert data.points == 0
    canvas.show_data(data, fit=False)
    assert not canvas.grab_image().isNull()


def test_a_dock_smaller_than_its_labels_keeps_ranges_ordered(canvas) -> None:
    canvas.show_data(_prepare("line", canvas.view(ranges=False)), fit=True)
    canvas.grab_image()
    canvas.resize(90, 30)
    canvas.grab_image()
    canvas.fit()
    view = canvas.view()
    assert view.x_range[0] < view.x_range[1]
    assert view.y_range[0] < view.y_range[1]


def test_the_gpu_view_does_not_draw_when_idle(gpu, qtbot) -> None:
    """A frame asks for no next one (fastplotlib's own draw function does: continuous)."""
    import time

    from datacook.app.widgets.gpuplotview import GpuPlotView

    widget = GpuPlotView()
    qtbot.addWidget(widget)
    widget.resize(600, 300)
    widget.show()
    frames = [0]
    widget.figure.add_animations(lambda: frames.__setitem__(0, frames[0] + 1))
    widget.show_data(_prepare("line", widget.view(ranges=False)), fit=True)
    widget.grab_image()  # renders until the rulers settled
    assert widget._settle == 0
    widget.canvas.force_draw()
    scheduler = widget.canvas._BaseRenderCanvas__scheduler
    assert not scheduler._draw_requested
    drawn = frames[0]
    end = time.perf_counter() + 0.5
    while time.perf_counter() < end:
        qtbot.wait(20)
    assert frames[0] == drawn


def test_closing_the_gpu_view_closes_its_canvas(gpu, qtbot) -> None:
    from datacook.app.widgets.gpuplotview import GpuPlotView

    widget = GpuPlotView()
    qtbot.addWidget(widget)
    widget.show_data(_prepare("line", widget.view(ranges=False)), fit=True)
    widget.close()
    assert widget.canvas.get_closed()
    assert not widget.items()


def test_fastplotlib_draws_relative_to_an_origin(canvas) -> None:
    """Positions are float32: large values (epoch seconds, 1e6 + noise) stay exact."""
    if not hasattr(canvas, "figure"):
        pytest.skip("fastplotlib only")
    data = _prepare("line", canvas.view(ranges=False))
    canvas.show_data(data, fit=True)
    [graphic] = canvas.items()
    positions = graphic.data.value
    assert positions.dtype == np.float32
    assert float(np.nanmax(np.abs(positions[:, 0]))) < 1e6  # not 1.7e9 seconds


def test_time_axis_labels() -> None:
    from datacook.app.widgets.gpuplotview import time_format

    pytest.importorskip("fastplotlib")
    t = pd.Timestamp("2024-03-05 06:07:08").timestamp()
    assert time_format(t, t, t + 3 * 365 * 86400) == "2024-03"
    assert time_format(t, t, t + 30 * 86400) == "2024-03-05"
    assert time_format(t, t, t + 3600) == "06:07:08"


@pytest.mark.parametrize(
    ("low", "high", "ticks"),
    [
        (0, 10, ["0", "2.5", "5", "10"]),
        (123_400, 123_460, ["123400", "123410", "123460"]),
        (1_000_000, 1_000_500, ["1000000", "1000100", "1000500"]),
        (0, 2_000_000, ["0", "500000", "2000000"]),
        (48.13, 48.142, ["48.13", "48.132", "48.1325"]),
        (-0.004, 0.004, ["-0.002", "0", "0.0025"]),
        (1_700_000_000, 1_700_000_005, ["1700000001", "1700000002.5"]),
        (0, 5e12, ["0", "2.5e+12", "5e+12"]),
        (0, 5e-6, ["0", "2.5e-06", "5e-06"]),
        (2e18, 2.0001e18, ["2.00002e+18", "2.00004e+18"]),
    ],
)
def test_number_axis_labels(low: float, high: float, ticks: list[str]) -> None:
    """The labels have all digits of the ticks, also with the rounding errors of their sums."""
    pytest.importorskip("fastplotlib")
    from datacook.app.widgets.gpuplotview import number_format

    error = (high - low) * 1e-12
    assert [number_format(float(text) + error, low, high) for text in ticks] == ticks
    assert [number_format(float(text) - error, low, high) for text in ticks] == ticks


def test_number_axis_labels_without_a_span() -> None:
    pytest.importorskip("fastplotlib")
    from datacook.app.widgets.gpuplotview import number_format

    assert number_format(12345.5, 12345.5, 12345.5) == "12345.5"
    assert number_format(1.0, 0.0, float("inf")) == "1"


def test_zoomed_number_axis_has_a_label_per_tick(canvas) -> None:
    if not hasattr(canvas, "figure"):
        pytest.skip("fastplotlib only")
    table = pd.DataFrame({"v": np.arange(200_000) % 7 + 1e6})
    kind = default_plots()["line"]
    data = kind.prepare(kind.Params(y=["v"]), PlotSource(table), View(700, 400))
    canvas.show_data(data, fit=True)
    canvas.set_ranges((123_400, 123_460), (1e6, 1e6 + 6))
    canvas.grab_image()
    axis = canvas.subplot.axes.x
    step = axis._calculate_tick_step()
    labels = axis._get_ticks_dict(step)
    assert len(labels) > 3
    assert [float(text) for text in labels.values()] == pytest.approx(list(labels))
    assert axis.min_tick_distance >= 6 * len("123400")  # they do not overlap


# --- the dock ------------------------------------------------------------------------------


def _wait(qtbot, app, condition) -> None:
    def check() -> bool:
        drain(app)
        return bool(condition())

    qtbot.waitUntil(check, timeout=20_000)


def _drawn(qtbot, app, dock: plots.PlotDock, backend: str) -> None:
    """Wait until `backend`'s renderer shows the current plot (no prepare running)."""

    def done() -> bool:
        view = dock.views.get(backend)
        return (
            view is not None
            and dock.view is view
            and view.data is not None
            and not app.jobs.is_running(plots.PLOT_SLOT)
            and not app.jobs.is_running(plots.PROBE_SLOT)
        )

    _wait(qtbot, app, done)


@pytest.fixture
def dock(qtbot, app, fake) -> plots.PlotDock:
    widget = plots.PlotDock(app)
    qtbot.addWidget(widget)
    widget.resize(900, 400)
    widget.show()
    from datacook.engine.ops import sources

    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}), name="raw")
    fake.put(root, _frame(50_000))
    drain(app)
    app.state.current = root
    widget.set_kind("line")
    widget.set_params(x="t", y=["v"])
    return widget


def test_dock_starts_with_pyqtgraph_and_lists_both_renderers(qtbot, app, dock) -> None:
    _drawn(qtbot, app, dock, "pyqtgraph")
    assert dock.active_backend() is plotbackends.PYQTGRAPH
    assert not dock.view.data.exact  # reduced to the pixels
    ids = [dock.backend_combo.itemData(i) for i in range(dock.backend_combo.count())]
    assert ids == ["pyqtgraph", "fastplotlib"]


def test_choosing_the_gpu_renderer_draws_every_row_and_is_kept(qtbot, app, dock, gpu) -> None:
    dock.set_backend("fastplotlib")
    assert app.state.settings.plot_backend == "fastplotlib"
    _drawn(qtbot, app, dock, "fastplotlib")
    assert dock.view.data.exact
    assert dock.view.data.points == 50_000
    assert "GPU" in dock.status.text()
    tooltip = dock.backend_combo.itemData(1, plots.QtCore.Qt.ItemDataRole.ToolTipRole)
    assert gpu.name in tooltip
    # a zoom of exact data needs no new prepare
    x0, x1 = dock.view.data.x_bounds
    dock.view.set_ranges((x0, x0 + (x1 - x0) / 10), dock.view.data.y_bounds)
    dock.view.grab_image()  # a frame: the camera change starts the debounce
    qtbot.wait(150)
    drain(app)
    assert not app.jobs.is_running(plots.PLOT_SLOT)
    # back to pyqtgraph: reduced again
    dock.set_backend("pyqtgraph")
    _drawn(qtbot, app, dock, "pyqtgraph")
    assert not dock.view.data.exact
    assert dock.views["fastplotlib"].data is None  # cleared: no GPU memory held


def test_over_the_limit_the_gpu_renderer_gets_reduced_data(qtbot, app, dock, gpu) -> None:
    app.state.update_settings(gpu_plot_points=1000)
    dock.set_backend("fastplotlib")
    _drawn(qtbot, app, dock, "fastplotlib")
    assert not dock.view.data.exact
    assert dock.view.data.points < 50_000


def test_no_gpu_falls_back_to_pyqtgraph_with_a_message(qtbot, app, dock, monkeypatch) -> None:
    def no_gpu() -> plotbackends.GpuAdapter:
        msg = "no adapter found"
        raise plotbackends.GpuUnavailableError(msg)

    monkeypatch.setattr(plotbackends, "probe_gpu", no_gpu)
    monkeypatch.setattr(plotbackends.Backend, "installed", lambda _self: True)
    dock.set_backend("fastplotlib")
    _wait(qtbot, app, lambda: dock.gpu_error is not None)
    _drawn(qtbot, app, dock, "pyqtgraph")
    assert "no adapter found" in dock.status.text()
    assert dock.backend_combo.currentData() == "pyqtgraph"
    assert not dock.backend_combo.model().item(1).isEnabled()
    assert app.state.settings.plot_backend == "fastplotlib"  # the next start tries again


def test_back_to_pyqtgraph_during_the_gpu_check(qtbot, app, dock, monkeypatch) -> None:
    """The check finishing later neither refits pyqtgraph nor says "Loading" in its status."""
    import threading

    release = threading.Event()

    def slow_probe() -> plotbackends.GpuAdapter:
        release.wait(20)
        return plotbackends.GpuAdapter("Test GPU", "DiscreteGPU", "Vulkan")

    monkeypatch.setattr(plotbackends, "probe_gpu", slow_probe)
    monkeypatch.setattr(plotbackends.Backend, "installed", lambda _self: True)
    _drawn(qtbot, app, dock, "pyqtgraph")
    dock.set_backend("fastplotlib")
    assert "Loading" in dock.status.text()
    dock.set_backend("pyqtgraph")
    _wait(qtbot, app, lambda: dock.view.data is not None and "Loading" not in dock.status.text())
    key = dock._key
    release.set()
    _wait(qtbot, app, lambda: dock.gpu is not None)
    assert dock._key == key  # no new prepare: a zoom of pyqtgraph would be kept
    assert "Loading" not in dock.status.text()
    assert "fastplotlib" not in dock.views


def test_a_plot_the_gpu_renderer_fails_on_goes_to_pyqtgraph(
    qtbot, app, dock, gpu, monkeypatch
) -> None:
    from datacook.app.widgets.gpuplotview import GpuPlotView

    original = GpuPlotView.show_data

    def broken(self, data, *, fit, **kwargs) -> None:
        if data.y_label == "w":
            msg = "cannot draw this"
            raise RuntimeError(msg)
        original(self, data, fit=fit, **kwargs)

    monkeypatch.setattr(GpuPlotView, "show_data", broken)
    dock.set_backend("fastplotlib")
    _drawn(qtbot, app, dock, "fastplotlib")
    dock.set_params(y=["w"])
    _drawn(qtbot, app, dock, "pyqtgraph")
    assert not dock.view.data.exact  # re-prepared for pyqtgraph, not handed all rows
    assert "cannot draw this" in dock.status.text()
    assert dock.gpu_error is None
    dock.set_params(y=["v"])  # another plot: the GPU again
    _drawn(qtbot, app, dock, "fastplotlib")
    assert dock.view.data.exact


def test_a_gpu_renderer_that_cannot_be_made_is_dropped(qtbot, app, dock, gpu, monkeypatch) -> None:
    from datacook.app.widgets.plotview import PlotView

    def broken() -> None:
        msg = "device lost"
        raise RuntimeError(msg)

    def view_class(backend: plotbackends.Backend = plotbackends.FALLBACK) -> object:
        return broken if backend.gpu else PlotView

    monkeypatch.setattr(plots, "plot_view_class", view_class)
    dock.set_backend("fastplotlib")
    _wait(qtbot, app, lambda: dock.gpu_error is not None)
    _drawn(qtbot, app, dock, "pyqtgraph")
    assert "device lost" in dock.status.text()
    assert "fastplotlib" not in dock.views


def test_a_gpu_renderer_that_cannot_be_imported_falls_back(
    qtbot, app, dock, gpu, monkeypatch
) -> None:
    from datacook.app.widgets.plotview import PlotView

    def view_class(backend: plotbackends.Backend = plotbackends.FALLBACK) -> object:
        return None if backend.gpu else PlotView  # an ImportError inside fastplotlib

    monkeypatch.setattr(plots, "plot_view_class", view_class)
    dock.set_backend("fastplotlib")
    _wait(qtbot, app, lambda: dock.gpu_error is not None)
    _drawn(qtbot, app, dock, "pyqtgraph")
    assert not dock.view.data.exact
    assert "cannot be imported" in dock.status.text()


def test_the_gpu_renderer_needs_pyqtgraph_as_its_fallback(monkeypatch) -> None:
    import importlib.util

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "pyqtgraph" else find_spec(name)
    )
    assert not plotbackends.FASTPLOTLIB.installed()


def test_an_uninstalled_renderer_is_disabled(qtbot, app, dock, monkeypatch) -> None:
    monkeypatch.setattr(plotbackends.Backend, "installed", lambda self: self.id != "fastplotlib")
    dock.retranslate()
    item = dock.backend_combo.model().item(1)
    assert not item.isEnabled()
    assert "gpuplots" in dock.backend_combo.itemData(1, plots.QtCore.Qt.ItemDataRole.ToolTipRole)


def test_the_app_does_not_import_the_gpu_stack_until_asked() -> None:
    """rendercanvas.qt moves the app to XWayland if imported before the QApplication."""
    code = (
        "import os, sys\n"
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
        "from prettyqt.qt import QtWidgets\n"
        "app = QtWidgets.QApplication([])\n"
        "from datacook.app.controllers import AppController\n"
        "from datacook.app.mainwindow import MainWindow\n"
        "from datacook.app.testing import FakeSession\n"
        "from datacook.app.settings import AppSettings\n"
        "c = AppController(FakeSession(), AppSettings(plot_backend='fastplotlib'))\n"
        "w = MainWindow(c)\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('rendercanvas', 'fastplotlib', 'pygfx', 'wgpu')]\n"
        "print(','.join(bad))\n"
        "w.close(); c.close()\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    ).stdout.strip()
    assert out.splitlines()[-1:] in ([], [""])


def test_software_adapters_get_few_points_unreduced(app, dock) -> None:
    assert dock._raw_points(plotbackends.PYQTGRAPH) == 0
    dock.gpu = plotbackends.GpuAdapter("AMD Radeon", "IntegratedGPU", "Vulkan")
    assert dock._raw_points(plotbackends.FASTPLOTLIB) == app.state.settings.gpu_plot_points
    dock.gpu = plotbackends.GpuAdapter("llvmpipe (LLVM 22)", "CPU", "Vulkan")
    assert dock.gpu.software
    assert "software rendering" in dock.gpu.label()
    assert dock._raw_points(plotbackends.FASTPLOTLIB) == plotbackends.SOFTWARE_RAW_POINTS
