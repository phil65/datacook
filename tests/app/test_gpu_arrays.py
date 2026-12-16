"""The GPU renderer's arrays (`gpuarrays`, built in the prepare job) and its shader warm-up.

The array tests need no GPU (images need `cmap`, from the `gpuplots` extra); the drawing
tests need an adapter and skip like `test_plot_backends.py`.
"""

import pathlib
import subprocess
import sys

import numpy as np
import pytest

from datacook.app.docks import plots
from datacook.app.widgets import gpuarrays, plotbackends
from datacook.engine.plots import (
    BinsLayer,
    BoxLayer,
    CategoryLayer,
    DensityLayer,
    GroupDensityLayer,
    MatrixLayer,
    PlotSource,
    View,
    XYLayer,
    default_plots,
)
from tests.app.test_plot_backends import CASES, _frame


pytest.importorskip("cmap")

ROOT = pathlib.Path(__file__).parents[2]


def _data(case: str, rows: int = 2000) -> object:
    kind_id, params = CASES[case]
    kind = default_plots()[kind_id]
    return kind.prepare(kind.Params(**params), PlotSource(_frame(rows)), View(700, 400))


def test_positions_are_float32_xyz_relative_to_the_origin() -> None:
    t0 = 1.7e9  # epoch seconds: float32 would round them to minutes
    x = np.array([t0, t0 + 1.5, t0 + 3.25])
    y = np.array([1e6 + 0.125, 1e6, np.nan])
    pos = gpuarrays.positions(x, y, (t0, 1e6))
    assert pos.dtype == np.float32
    assert pos.shape == (3, 3)
    assert pos.flags.c_contiguous
    np.testing.assert_array_equal(pos[:, 0], [0.0, 1.5, 3.25])
    np.testing.assert_array_equal(pos[:2, 1], [0.125, 0.0])
    assert np.isnan(pos[2, 1])  # a gap stays a gap
    assert not pos[:, 2].any()


@pytest.mark.parametrize("case", list(CASES))
def test_arrays_of_every_kind(case) -> None:
    data = _data(case)
    arrays = gpuarrays.build(data)
    assert arrays.data is data
    assert len(arrays.layers) == len(data.layers)
    first = data.layers[0]
    ox, oy = arrays.origin
    if isinstance(first, MatrixLayer):
        assert (ox, oy) == (0.0, 0.0)
    elif isinstance(first, CategoryLayer | BoxLayer):
        assert (ox, oy) == (0.0, data.y_bounds[0])
    else:
        assert (ox, oy) == (data.x_bounds[0], data.y_bounds[0])
    for layer, parts in zip(data.layers, arrays.layers, strict=True):
        assert parts is not None
        match layer:
            case XYLayer():
                pos = parts.positions
                assert pos.dtype == np.float32
                assert pos.shape == (len(layer.x), 3)
                assert pos.flags.c_contiguous
                span = data.x_bounds[1] - data.x_bounds[0]
                assert np.allclose(pos[:, 0].astype(float) + ox, layer.x, rtol=0, atol=span * 1e-6)
                assert float(np.nanmin(pos[:, 0])) >= 0.0  # from the lower bound on
            case BinsLayer() | CategoryLayer():
                bars = len(layer.heights)
                rects = parts.rects
                assert rects.vertices.shape == (bars * 4, 3)
                assert rects.vertices.dtype == np.float32
                assert rects.triangles.shape == (bars * 2, 3)
                assert rects.triangles.dtype == np.int32
                assert rects.triangles.max() == bars * 4 - 1
                assert (rects.outline is not None) == isinstance(layer, BinsLayer)
                if isinstance(layer, BinsLayer):
                    left = rects.vertices[0::4, 0].astype(float) + ox
                    span = layer.edges[-1] - layer.edges[0]
                    np.testing.assert_allclose(left, layer.edges[:-1], rtol=0, atol=span * 1e-6)
            case BoxLayer():
                boxes = int(np.isfinite(layer.q1).sum())
                assert parts.rects.vertices.shape == (boxes * 4, 3)
                assert parts.lines.dtype == np.float32
                assert parts.lines.shape == (boxes * 9 * 3, 3)  # 9 NaN-separated segments each
                fliers = sum(len(f) for f in layer.fliers)
                assert (0 if parts.points is None else len(parts.points)) == fliers
            case DensityLayer() | GroupDensityLayer() | MatrixLayer():
                image = parts.image
                assert image.rgba.dtype == np.uint8
                assert image.rgba.shape[2] == 4
                counts = layer.values if isinstance(layer, MatrixLayer) else layer.counts
                assert image.rgba.shape[:2] == counts.shape[-2:]
                assert (image.value_range is not None) == isinstance(layer, MatrixLayer)


def test_a_layer_without_rows_has_no_arrays() -> None:
    kind = default_plots()["line"]
    data = kind.prepare(kind.Params(x="t", y=["v"]), PlotSource(_frame().iloc[:0]), View())
    assert gpuarrays.build(data).layers == (None,)


def test_the_prepare_job_builds_the_arrays_for_the_gpu_only() -> None:
    kind = default_plots()["line"]
    params = kind.Params(x="t", y=["v"])
    source = PlotSource(_frame())
    for_cpu = plots._prepare(kind, params, source, View(), False)
    assert for_cpu.arrays is None
    for_gpu = plots._prepare(kind, params, source, View(raw_points=10_000), True)
    assert for_gpu.arrays is not None
    assert for_gpu.arrays.data is for_gpu.data
    assert for_gpu.data.exact


# --- drawing (GPU) -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gpu() -> plotbackends.GpuAdapter:
    if not plotbackends.FASTPLOTLIB.installed():
        pytest.skip("the gpuplots extra is not installed")
    try:
        return plotbackends.probe_gpu()
    except plotbackends.GpuUnavailableError as e:
        pytest.skip(f"no GPU adapter: {e}")


@pytest.fixture
def view(gpu, qtbot):
    from datacook.app.widgets.gpuplotview import GpuPlotView

    widget = GpuPlotView()
    qtbot.addWidget(widget)
    widget.resize(700, 400)
    widget.show()
    return widget


def _uploaded(widget) -> list[np.ndarray]:
    """The arrays of the shown graphics, as fastplotlib holds them."""
    out = []
    for graphic in widget.items():
        if hasattr(graphic, "positions"):  # mesh
            out += [graphic.positions.value, graphic.indices.value]
        else:
            out.append(np.asarray(graphic.data.value))
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_the_view_draws_the_arrays_it_is_given(view, case) -> None:
    data = _data(case)
    view.show_data(data, fit=True)  # builds them on the GUI thread
    own = _uploaded(view)
    origin = view._origin
    arrays = gpuarrays.build(data)  # as the prepare job does
    view.show_data(data, fit=True, arrays=arrays)
    assert view._origin == origin
    given = _uploaded(view)
    assert len(given) == len(own)
    for a, b in zip(given, own, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not view.grab_image().isNull()
    if case == "line":  # handed over as they are, not copied (10M points: 120 MB)
        [graphic] = view.items()
        assert graphic.data.value is arrays.layers[0].positions


def test_a_palette_change_draws_the_same_arrays(view) -> None:
    data = _data("line")
    arrays = gpuarrays.build(data)
    view.show_data(data, fit=True, arrays=arrays)
    view.show_data(data, fit=False)  # what `changeEvent` does
    [graphic] = view.items()
    assert graphic.data.value is arrays.layers[0].positions


def test_meshes_add_no_lights(view) -> None:
    """A light pair per mesh (fastplotlib) would compile every shader again."""
    import pygfx

    def lights() -> int:
        found: list[object] = []
        view.subplot.scene.traverse(lambda ob: isinstance(ob, pygfx.Light) and found.append(ob))
        return len(found)

    before = lights()
    for case in ("histogram", "bar", "box", "histogram"):
        view.show_data(_data(case), fit=True)
        view.grab_image()
    assert lights() == before == 2  # one ambient, one directional


def test_the_warm_up_compiles_the_shaders_of_the_view(gpu) -> None:
    """After the probe (with the app), drawing any plot kind compiles no shader."""
    code = (
        "import os, threading\n"
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
        "from prettyqt.qt import QtWidgets\n"
        "app = QtWidgets.QApplication([])\n"
        "from datacook.app.widgets import plotbackends\n"
        "probe = threading.Thread(target=plotbackends.probe_gpu)\n"  # as the dock: a worker
        "probe.start(); probe.join()\n"
        "from pygfx.renderers.wgpu.engine.utils import gpu_caches\n"
        "from datacook.app.widgets.gpuplotview import GpuPlotView\n"
        "from tests.app.test_gpu_arrays import CASES, _data\n"
        "before = gpu_caches.shader_modules.get_stats()[2]\n"
        "view = GpuPlotView(); view.resize(700, 400); view.show()\n"
        "for case in CASES:\n"
        "    view.show_data(_data(case), fit=True); view.grab_image()\n"
        "print('compiled', gpu_caches.shader_modules.get_stats()[2] - before)\n"
        "view.close()\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
        cwd=ROOT,
    ).stdout
    assert "compiled 0" in out.splitlines()[-1:][0]


def test_a_probe_before_the_app_warms_up_later(gpu) -> None:
    """No fastplotlib (`rendercanvas.qt`) before the app; the next probe after it warms up."""
    code = (
        "import os, sys\n"
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
        "from datacook.app.widgets import plotbackends\n"
        "plotbackends.probe_gpu()\n"
        "print('before app', plotbackends._warmed, 'rendercanvas.qt' in sys.modules)\n"
        "from prettyqt.qt import QtWidgets\n"
        "app = QtWidgets.QApplication([])\n"
        "plotbackends.probe_gpu()\n"
        "print('after app', plotbackends._warmed)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
        cwd=ROOT,
    ).stdout.splitlines()
    assert "before app False False" in out
    assert "after app True" in out
