"""fastplotlib graphics of the GPU plot renderer, and the shader warm-up (no Qt).

`GpuPlotView` (the Qt widget) and `warm_up` build the figure and every graphic with the
functions here, so the warm-up compiles the very shader variants the view uses: pygfx
compiles a shader per variant (material options such as colour mode, alpha mode and
anti-aliasing, the scene's lights, the pick output), each 5-40 ms of jinja2 templating plus
the driver's compile, the first time it is drawn. A warm-up with plain pygfx objects
compiled other variants (no directional light, other alpha modes) and saved nothing.

The scene's lights are part of every shader (also of unlit ones), and fastplotlib 0.7 adds
an ambient + directional light pair with every `MeshGraphic` and never removes it: each
histogram, bar or box plot recompiled every shader of the plot (0.3-0.5 s on the GUI
thread), and the lights piled up. `make_figure` gives the scene its one pair from the
start and `add` drops the pairs meshes bring, so the light set never changes (none of our
materials is lit: nothing looks different). Reported upstream:
https://github.com/fastplotlib/fastplotlib/issues/1111 (drop the workaround once fixed).

Importing this module imports fastplotlib, which imports `rendercanvas.qt` (its GUI
backend is chosen at import): only after the `QApplication` exists (see `plotbackends`).
Any thread then: nothing here creates a Qt object; `warm_up` renders to rendercanvas'
offscreen canvas.
"""

from typing import TYPE_CHECKING, Any

import fastplotlib as fpl
from fastplotlib.graphics.features import VertexPositions
import numpy as np
import pygfx


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.app.widgets.gpuarrays import Image, Rects


type Rgba = tuple[float, float, float, float]

FIGURE_SIZE = (640, 400)
FONT_SIZE = 11.0
LABEL_SIZE = 12.0
LINE_WIDTH = 1.5
OUTLINE_WIDTH = 1.0
POINT_SIZE = 4
POINT_ALPHA = 0.55
FLIER_SIZE = 6


def make_figure(canvas: Any) -> fpl.Figure:
    """A one-subplot figure on `canvas`, set up like the plot view (no toolbar, free aspect)."""
    figure = fpl.Figure(canvas=canvas, size=FIGURE_SIZE, names=[[""]])
    subplot: Any = figure[0, 0]
    subplot.camera.maintain_aspect = False
    subplot.toolbar = False
    subplot.frame.title_graphic.visible = False
    _clip_rulers(subplot.axes)
    # the light pair fastplotlib adds with the first mesh, from the start (module docstring)
    subplot.scene.add(pygfx.AmbientLight())
    subplot.scene.add(subplot.camera.add(pygfx.DirectionalLight()))
    return figure


def add(subplot: Any, graphic: Any) -> None:
    """Add `graphic` to the subplot (camera untouched), keeping the scene's lights as they are.

    fastplotlib adds a light pair with every mesh (module docstring): removed again.
    """
    before = _lights(subplot)
    subplot.add_graphic(graphic, center=False)
    for light in _lights(subplot) - before:
        if light.parent is not None:
            light.parent.remove(light)


def _lights(subplot: Any) -> set[Any]:
    lights: set[Any] = set()
    subplot.scene.traverse(lambda ob: lights.add(ob) if isinstance(ob, pygfx.Light) else None)
    return lights


def _clip_rulers(axes: Any) -> None:
    """Rulers from their crossing on, like a plot frame.

    fastplotlib draws them across the whole viewport, crossing at the label margins:
    ticks below / left of the data, labels over each other.
    """
    update = axes.update

    def clipped(bbox: np.ndarray, intersection: Sequence[float]) -> None:
        bbox = np.array(bbox, dtype=float)
        # (the camera is never flipped here; a viewport smaller than the label margins
        # puts the crossing past its edge: no ruler rather than an inverted one)
        bbox[0, 0] = min(max(bbox[0, 0], intersection[0]), bbox[1, 0])
        bbox[0, 1] = min(max(bbox[0, 1], intersection[1]), bbox[1, 1])
        update(bbox, intersection)

    axes.update = clipped


def style(subplot: Any, base: Rgba, text: Rgba) -> None:
    """Background, rulers and grid in these colours (the Qt palette's base / text)."""
    subplot.background_color = base
    subplot.frame.plane.material.color = base
    subplot.frame.title_graphic.visible = False
    axes = subplot.axes
    for ruler in (axes.x, axes.y):
        ruler.color = text
        ruler.text.font_size = FONT_SIZE
        ruler.label.font_size = LABEL_SIZE
        ruler.line_width = 1.0
        ruler.tick_size = 5.0
        ruler.min_tick_distance = 40
        ruler.text.material.outline_thickness = 0.0
    if axes.grids:
        grid = axes.grids.xy
        grid.major_color = (*text[:3], 0.15)
        grid.minor_color = (*text[:3], 0.0)
        grid.axis_color = (*text[:3], 0.0)
        grid.major_thickness = 1.0
        grid.minor_thickness = 0.0


# --- graphics ------------------------------------------------------------------------------
class _Positions(VertexPositions):
    """Vertex positions that keep a ready `pygfx.Buffer` (fastplotlib copies arrays)."""

    def _fix_data(self, data: Any) -> Any:
        if isinstance(data, pygfx.Buffer):
            return data  # `BufferManager` takes a buffer as it is
        return super()._fix_data(data)


def vertices(positions: np.ndarray) -> VertexPositions:
    """The positions feature of fastplotlib on `positions` itself, without its copy.

    `gpuarrays` builds them as fastplotlib needs them (C-contiguous float32 (n, 3)), off
    the GUI thread; the copy fastplotlib makes of any array it is given (120 MB at 10M
    points) would be GUI-thread work again. Other arrays are copied as usual. Upstream:
    https://github.com/fastplotlib/fastplotlib/issues/1017#issuecomment-7787135096
    """
    ready = (
        positions.dtype == np.float32
        and positions.ndim == 2  # noqa: PLR2004
        and positions.shape[1] == 3  # noqa: PLR2004
        and positions.flags.c_contiguous
    )
    return _Positions(pygfx.Buffer(positions)) if ready else VertexPositions(positions)


def line(positions: np.ndarray, color: str | Rgba, *, thickness: float = LINE_WIDTH) -> Any:
    """A line through the points; NaN = a gap."""
    return fpl.LineGraphic(vertices(positions), thickness=thickness, colors=color)


def scatter(positions: np.ndarray, color: Rgba) -> Any:
    """Filled points without an edge, blended."""
    return fpl.ScatterGraphic(
        vertices(positions),
        colors=color,
        sizes=POINT_SIZE,
        edge_colors=None,
        edge_width=0.0,
        alpha_mode="blend",
    )


def rings(positions: np.ndarray, color: str) -> Any:
    """Unfilled circles (box plot outliers)."""
    return fpl.ScatterGraphic(
        vertices(positions),
        colors=(0.0, 0.0, 0.0, 0.0),
        edge_colors=color,
        edge_width=1.0,
        sizes=FLIER_SIZE,
        alpha_mode="blend",
    )


def mesh(rects: Rects, color: Rgba) -> Any:
    """Flat rectangles (bars, boxes)."""
    return fpl.MeshGraphic(
        rects.vertices, rects.triangles, mode="basic", colors=color, alpha_mode="blend"
    )


def image(img: Image, origin: tuple[float, float]) -> Any:
    """An RGBA image over its data ranges, relative to `origin`."""
    rows, cols = img.rgba.shape[:2]
    graphic = fpl.ImageGraphic(img.rgba, vmin=0, vmax=255)
    sx = (img.x_range[1] - img.x_range[0]) / cols
    sy = (img.y_range[1] - img.y_range[0]) / rows
    graphic.scale = (sx, sy, 1.0)
    ox, oy = origin
    graphic.offset = (img.x_range[0] - ox + sx / 2, img.y_range[0] - oy + sy / 2, -1.0)
    return graphic


# --- warm-up -------------------------------------------------------------------------------
def warm_up() -> None:
    """Draw every graphic kind of the view once, off screen (any thread, after the app).

    Compiles their shaders (pygfx keeps them in a process-wide cache) and pays wgpu's
    first-use costs, so the first line / scatter / histogram / heatmap the user sees does
    not compile on the GUI thread.
    """
    from datacook.app.widgets import gpuarrays

    figure = make_figure("offscreen")
    try:
        subplot: Any = figure[0, 0]
        style(subplot, (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 1.0))
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 0.5])
        pos = gpuarrays.positions(x, y, (0.0, 0.0))
        vertices_, triangles = gpuarrays.rect_mesh(x[:2], x[1:], np.zeros(2), y[1:])
        rects = gpuarrays.Rects(vertices_, triangles, gpuarrays.BAR_ALPHA)
        rgba = np.zeros((2, 2, 4), dtype=np.uint8)
        img = gpuarrays.Image(rgba, (0.0, 2.0), (0.0, 1.0))
        graphics = [
            line(pos, "#1f77b4"),
            line(pos, "#1f77b4", thickness=OUTLINE_WIDTH),
            scatter(pos, (0.1, 0.4, 0.7, POINT_ALPHA)),
            rings(pos, "#1f77b4"),
            mesh(rects, (0.1, 0.4, 0.7, rects.alpha)),
            image(img, (0.0, 0.0)),
        ]
        for graphic in graphics:
            add(subplot, graphic)
        if subplot.axes.grids:
            subplot.axes.grids.xy.visible = True  # as `GpuPlotView.show_data` shows them
        figure.show(autoscale=True, maintain_aspect=False)
        figure.canvas.request_draw(lambda: figure._render(draw=False))
        for _ in range(2):  # the rulers lay their labels out in the first frame
            figure.canvas.force_draw()
    finally:
        figure.canvas.close()
