"""Plot renderers of the Plot dock: the interface a renderer offers, and the backends.

A renderer is a `QWidget` that draws the engine's `PlotData` (`PlotCanvas`); the dock
knows nothing else about it. Two backends, chosen in the dock (persisted in
`AppSettings.plot_backend`):

- `pyqtgraph` (extra `plots`, `widgets/plotview.py`): QPainter, CPU. Always the fallback.
- `fastplotlib` (extra `gpuplots`, `widgets/gpuplotview.py`): wgpu (Vulkan / Metal / DX12)
  through pygfx. Takes full-resolution lines and scatters up to
  `AppSettings.gpu_plot_points` points (`View.raw_points`): the GPU draws every row, and
  zooming needs no new reduction. Above that it gets the same reduced data as pyqtgraph.

Nothing here imports pyqtgraph, wgpu or fastplotlib at module level: importing
`rendercanvas.qt` before the `QApplication` exists can move the app to XWayland, and the
GPU stack costs about 2 s to import. `probe_gpu()` (any thread; the dock runs it on the
view pool) imports wgpu + pygfx, finds the adapter and creates the device; only after it
succeeded does the dock import fastplotlib (about 0.3 s more) on the GUI thread.
"""

from dataclasses import dataclass
import importlib.util
import logging
import threading
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

from datacook.i18n import _


if TYPE_CHECKING:
    from prettyqt.qt import QtGui

    from datacook.engine.plots import Layer, PlotData, View
    from datacook.i18n import LazyText


logger = logging.getLogger(__name__)


class PlotCanvas(Protocol):
    """What the Plot dock needs from a renderer widget (a `QWidget` subclass)."""

    LAYERS: ClassVar[tuple[type[Layer], ...]]
    """Layer types it draws; data with other layers goes to the fallback renderer."""

    view_changed: Any
    """Signal(View): the user panned / zoomed (debounced); not for ranges set by `fit`."""

    @property
    def data(self) -> PlotData | None:
        """The shown data (None: nothing shown)."""
        ...

    def view(self, *, ranges: bool = True) -> View:
        """Size of the data area in device pixels and (with `ranges`) the visible ranges."""
        ...

    def show_data(self, data: PlotData, *, fit: bool) -> None:
        """Replace what is drawn; `fit`: ranges to the data bounds."""
        ...

    def fit(self) -> None:
        """Ranges to the data bounds (category axes: all bars)."""
        ...

    def clear(self) -> None: ...

    def grab_image(self) -> QtGui.QImage:
        """The plot as drawn now (screenshots, export)."""
        ...

    def setVisible(self, visible: bool, /) -> None:  # noqa: N802  (QWidget)
        ...


def can_draw(canvas: type[PlotCanvas] | PlotCanvas, data: PlotData) -> bool:
    """Does `canvas` draw every layer of `data`?"""
    return all(isinstance(layer, canvas.LAYERS) for layer in data.layers)


@dataclass(frozen=True, slots=True)
class Backend:
    """A renderer the dock can use."""

    id: str
    title: LazyText
    module: str
    """Import name that must be installed."""
    extra: str
    """The package extra that installs it."""
    gpu: bool = False
    """Needs a GPU adapter (`probe_gpu`) before its canvas is created."""

    def installed(self) -> bool:
        """Its extra is installed (a GPU renderer also needs pyqtgraph, its fallback)."""
        modules = (self.module, PYQTGRAPH.module) if self.gpu else (self.module,)
        return all(importlib.util.find_spec(m) is not None for m in modules)

    def canvas_class(self) -> type[PlotCanvas]:
        """The widget class (imports the backend: GUI thread, after the QApplication)."""
        if self.id == FASTPLOTLIB.id:
            from datacook.app.widgets.gpuplotview import GpuPlotView

            return GpuPlotView
        from datacook.app.widgets.plotview import PlotView

        return PlotView


PYQTGRAPH = Backend("pyqtgraph", _("pyqtgraph (CPU)"), "pyqtgraph", "plots")
FASTPLOTLIB = Backend("fastplotlib", _("fastplotlib (GPU)"), "fastplotlib", "gpuplots", gpu=True)
BACKENDS: dict[str, Backend] = {b.id: b for b in (PYQTGRAPH, FASTPLOTLIB)}
FALLBACK = PYQTGRAPH

SOFTWARE_RAW_POINTS = 200_000
"""Most points drawn unreduced on a software adapter (lavapipe: 10M line points take 30 s
for the first frame and 7 s per frame; 1M still 0.4 s per frame)."""


# --- GPU adapter ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GpuAdapter:
    """The adapter wgpu (pygfx) renders with."""

    name: str
    adapter_type: str
    """wgpu's `adapter_type`: `"DiscreteGPU"`, `"IntegratedGPU"`, `"CPU"`, `"Unknown"`."""
    api: str
    """`"Vulkan"`, `"Metal"`, `"D3D12"`, `"OpenGL"`."""

    @property
    def software(self) -> bool:
        """Rendered on the CPU (lavapipe / llvmpipe, WARP): works, but slowly."""
        return self.adapter_type == "CPU"

    def label(self) -> str:
        text = f"{self.name} ({self.api})"
        if self.software:
            text = str(_("{adapter}, software rendering")).format(adapter=text)
        return text


class GpuUnavailableError(RuntimeError):
    """No usable GPU adapter (or the GPU stack failed to load)."""


_probe_lock = threading.Lock()
_probed: GpuAdapter | GpuUnavailableError | None = None


def _probe() -> GpuAdapter:
    import pygfx  # noqa: F401  (the heavy imports, here and not on the GUI thread)
    from pygfx.renderers.wgpu import get_shared
    import wgpu

    wgpu.gpu.enumerate_adapters_sync()  # fastplotlib's import does this again (cached)
    shared = get_shared()  # the adapter + device every pygfx renderer uses
    _warm_up()
    info = shared.adapter.info
    return GpuAdapter(
        name=str(info.get("device") or info.get("description") or "?"),
        adapter_type=str(info.get("adapter_type", "Unknown")),
        api=str(info.get("backend_type", "?")),
    )


def _warm_up() -> None:
    """Render lines, points, a mesh, an image and text once, off screen.

    The first frame of a process costs about 2 s, mostly cffi parsing wgpu-native's C
    struct declarations on their first use (pycparser), plus shader compilation. Both are
    process-wide caches: paying them here keeps them off the GUI thread.
    """
    import numpy as np
    import pygfx
    import wgpu

    usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
    target = pygfx.Texture(dim=2, size=(64, 64, 1), format="rgba8unorm", usage=usage)
    renderer = pygfx.renderers.WgpuRenderer(target)
    xyz = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 0]], dtype=np.float32)
    scene = pygfx.Scene()
    scene.add(
        pygfx.Background.from_color("#fff"),
        pygfx.Line(pygfx.Geometry(positions=xyz), pygfx.LineMaterial(thickness=1.5)),
        pygfx.Points(pygfx.Geometry(positions=xyz), pygfx.PointsMarkerMaterial(size=4)),
        pygfx.Mesh(
            pygfx.Geometry(positions=xyz, indices=np.array([[0, 1, 2]], dtype=np.int32)),
            pygfx.MeshBasicMaterial(),
        ),
        pygfx.Image(
            pygfx.Geometry(grid=pygfx.Texture(np.zeros((4, 4, 4), np.uint8), dim=2)),
            pygfx.ImageBasicMaterial(clim=(0, 255)),
        ),
        pygfx.Text(text="0.5", material=pygfx.TextMaterial()),
    )
    camera = pygfx.OrthographicCamera(2, 2)
    renderer.render(scene, camera)
    renderer.snapshot()


def probe_gpu() -> GpuAdapter:
    """Import the GPU stack and find its adapter (any thread; memoized, also failures).

    Raises `GpuUnavailableError` when there is no adapter or the stack cannot load.
    """
    global _probed
    with _probe_lock:
        if _probed is None:
            try:
                _probed = _probe()
            except Exception as e:  # an ImportError, no adapter, a driver failure
                logger.warning("GPU plots unavailable", exc_info=True)
                _probed = GpuUnavailableError(str(e) or type(e).__name__)
        if isinstance(_probed, GpuUnavailableError):
            raise GpuUnavailableError(str(_probed))
        return _probed


def gpu_probed() -> GpuAdapter | GpuUnavailableError | None:
    """The result of `probe_gpu` if it already ran (no work, any thread)."""
    return _probed
