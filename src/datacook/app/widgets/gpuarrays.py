"""What the GPU plot renderer uploads, built off the GUI thread (numpy only, any thread).

`build(data)` turns the engine's `PlotData` into the arrays fastplotlib's graphics take as
they are: float32 (n, 3) vertex positions, rectangle meshes, NaN-separated line segments,
RGBA images. The Plot dock runs it in its prepare job on the view pool when the GPU
renderer draws (`PlotDock.refresh`), so the GUI thread only creates the graphics and
uploads the buffers (`GpuPlotView.show_data(data, fit=..., arrays=...)`); 10M points are
~1 s of array work. pyqtgraph never gets them: the dock builds them only for the GPU.
`GpuPlotView.show_data` without `arrays` (a palette change keeps the last ones; tests)
builds them on the GUI thread.

The origin: positions are float32 on the GPU, so every graphic is drawn relative to an
origin and the rulers add it back (`gpuplotview`). The origin is the lower data bound
(`PlotData.x_bounds` / `y_bounds`, 0 on a category / matrix axis): it depends on the data
only, never on the view (`x_bounds` is the full range also when a zoom re-prepares), so
it is computed here with the arrays. What depends on the view, the camera, stays on the
GUI thread: `fit` sets it to the data bounds; without `fit` the view moves the camera
by the change of origin so the same data ranges stay in view.

Nothing here imports Qt or the GPU stack; images need `cmap` (with the `gpuplots` extra).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from datacook.engine.plots import (
    BinsLayer,
    BoxLayer,
    CategoryLayer,
    DensityLayer,
    GroupDensityLayer,
    MatrixLayer,
    XYLayer,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.plots import Layer, PlotData


BAR_ALPHA = 0.8
"""Histogram bars (they have outlines)."""
CATEGORY_ALPHA = 1.0
BOX_ALPHA = 0.6


@dataclass(frozen=True, slots=True)
class Rects:
    """Axis-aligned rectangles as one flat mesh, plus their outlines (histogram)."""

    vertices: np.ndarray
    """(n * 4, 3) float32, origin-relative."""
    triangles: np.ndarray
    """(n * 2, 3) int32 (two triangles per rectangle)."""
    alpha: float
    outline: np.ndarray | None = None
    """(m, 3) float32 NaN-separated segments (left and top edges, the last right edge)."""


@dataclass(frozen=True, slots=True)
class Image:
    """An RGBA image whose cell (row 0, col 0) is the lower left of the data ranges."""

    rgba: np.ndarray
    """(rows, cols, 4) uint8."""
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    value_range: tuple[float, float] | None = None
    """The values the colours span (heatmap colour bar)."""


@dataclass(frozen=True, slots=True)
class LayerArrays:
    """The arrays of one layer; which fields are set depends on the layer type."""

    positions: np.ndarray | None = None
    """`XYLayer`: (n, 3) float32 points / line vertices."""
    rects: Rects | None = None
    """Bars and boxes."""
    lines: np.ndarray | None = None
    """`BoxLayer`: quartile, median and whisker segments, (m, 3) float32 NaN-separated."""
    points: np.ndarray | None = None
    """`BoxLayer`: outliers, (n, 3) float32."""
    image: Image | None = None
    """Densities and heatmaps."""


@dataclass(frozen=True, slots=True)
class GpuArrays:
    """Everything `GpuPlotView` uploads for one `PlotData`."""

    data: PlotData
    """What they were built from (the view uses them only for this very object)."""
    origin: tuple[float, float]
    layers: tuple[LayerArrays | None, ...]
    """One per layer of `data`; None: nothing to draw (no rows, or none in view)."""


def origin(data: PlotData) -> tuple[float, float]:
    """The point the graphics are drawn relative to: the lower data bounds (module docstring)."""
    first = data.layers[0] if data.layers else None
    categorical = isinstance(first, CategoryLayer | BoxLayer | MatrixLayer)
    ox = 0.0 if categorical or data.x_bounds is None else float(data.x_bounds[0])
    oy = 0.0 if isinstance(first, MatrixLayer) or data.y_bounds is None else float(data.y_bounds[0])
    return ox, oy


def build(data: PlotData) -> GpuArrays:
    """The arrays of every layer of `data` (any thread)."""
    at = origin(data)
    return GpuArrays(data, at, tuple(_layer(layer, data, at) for layer in data.layers))


def _layer(  # noqa: PLR0911  (one return per layer type)
    layer: Layer, data: PlotData, at: tuple[float, float]
) -> LayerArrays | None:
    ox, oy = at
    if empty(layer):
        return None  # wgpu takes no zero-size buffer
    match layer:
        case XYLayer():
            return LayerArrays(positions=positions(layer.x, layer.y, at))
        case BinsLayer():
            edges = layer.edges - ox
            heights = np.nan_to_num(layer.heights) - oy
            low = np.full(len(heights), -oy)
            return LayerArrays(rects=rects(edges[:-1], edges[1:], low, heights, BAR_ALPHA, True))
        case CategoryLayer():
            x = np.arange(len(layer.labels), dtype=float)
            low, high = data.y_bounds or (0.0, 1.0)
            heights = np.nan_to_num(layer.heights, nan=0.0, posinf=high, neginf=low)
            bottom = np.zeros(len(heights)) - oy
            return LayerArrays(rects=rects(x - 0.4, x + 0.4, bottom, heights - oy, CATEGORY_ALPHA))
        case BoxLayer():
            return _boxes(layer, oy)
        case DensityLayer():
            return LayerArrays(image=_density(layer))
        case GroupDensityLayer():
            return LayerArrays(image=_group_density(layer))
        case MatrixLayer():
            return LayerArrays(image=_matrix(layer))
    return None  # a layer type of another renderer (the dock checks `can_draw` first)


def empty(layer: Layer) -> bool:
    """Nothing to draw (no rows, or none in view)."""
    match layer:
        case XYLayer():
            return not len(layer.x)
        case MatrixLayer():
            return not layer.values.size
        case DensityLayer() | GroupDensityLayer():
            return not layer.counts.size
    return False


def positions(x: np.ndarray, y: np.ndarray, at: tuple[float, float]) -> np.ndarray:
    """(n, 3) float32 xyz relative to `at`: the one array the GPU upload needs.

    The subtraction runs in float64 inside the ufunc (buffered), so no full-length float64
    temporary. `gpugraphics` hands it to fastplotlib without a copy.
    """
    pos = np.zeros((len(x), 3), dtype=np.float32)
    np.subtract(x, at[0], out=pos[:, 0], casting="same_kind")
    np.subtract(y, at[1], out=pos[:, 1], casting="same_kind")
    return pos


def segments(lines: Sequence[tuple[float, float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """X / y of NaN-separated line segments (one `LineGraphic` for all of them)."""
    xs = np.full(len(lines) * 3, np.nan)
    ys = np.full(len(lines) * 3, np.nan)
    if lines:
        arr = np.asarray(lines, dtype=float)
        xs[0::3], ys[0::3], xs[1::3], ys[1::3] = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    return xs, ys


def rect_mesh(
    x0: np.ndarray, x1: np.ndarray, y0: np.ndarray, y1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n * 4, 3) and triangles (n * 2, 3) of axis-aligned rectangles."""
    n = len(x0)
    pos = np.zeros((n * 4, 3), dtype=np.float32)
    pos[0::4, 0], pos[0::4, 1] = x0, y0
    pos[1::4, 0], pos[1::4, 1] = x1, y0
    pos[2::4, 0], pos[2::4, 1] = x1, y1
    pos[3::4, 0], pos[3::4, 1] = x0, y1
    base = np.arange(n, dtype=np.int32)[:, None] * 4
    corners = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)  # two triangles per rectangle
    tris = (base[:, None, :] + corners[None]).reshape(-1, 3)
    return pos, tris.astype(np.int32)


def rects(
    x0: np.ndarray,
    x1: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    alpha: float,
    outline: bool = False,
) -> Rects | None:
    """Rectangles from origin-relative corners; `outline`: also their edges."""
    if not len(x0):
        return None
    vertices, triangles = rect_mesh(x0, x1, y0, y1)
    edges = None
    if outline:
        lines = [(a, lo, a, hi) for a, lo, hi in zip(x0, y0, y1, strict=True)] + [
            (a, hi, b, hi) for a, b, hi in zip(x0, x1, y1, strict=True)
        ]
        lines.append((float(x1[-1]), float(y0[-1]), float(x1[-1]), float(y1[-1])))
        xs, ys = segments(lines)
        edges = positions(xs, ys, (0.0, 0.0))
    return Rects(vertices, triangles, alpha, edges)


def _boxes(layer: BoxLayer, oy: float) -> LayerArrays:
    """Box (q1 to q3), median line, whiskers with caps, outliers; box i at x = i."""
    x = np.arange(len(layer.labels), dtype=float)
    drawn = np.isfinite(layer.q1)  # an empty group has no box
    boxes = rects(
        x[drawn] - 0.3, x[drawn] + 0.3, layer.q1[drawn] - oy, layer.q3[drawn] - oy, BOX_ALPHA
    )
    half, cap = 0.3, 0.15
    lines: list[tuple[float, float, float, float]] = []
    for i in np.flatnonzero(drawn):
        q1, q3, low, high = layer.q1[i], layer.q3[i], layer.low[i], layer.high[i]
        med = layer.median[i]
        lines += [
            (x[i] - half, q1, x[i] + half, q1),
            (x[i] - half, q3, x[i] + half, q3),
            (x[i] - half, q1, x[i] - half, q3),
            (x[i] + half, q1, x[i] + half, q3),
            (x[i] - half, med, x[i] + half, med),
            (x[i], q3, x[i], high),
            (x[i], q1, x[i], low),
            (x[i] - cap, high, x[i] + cap, high),
            (x[i] - cap, low, x[i] + cap, low),
        ]
    whiskers = None
    if lines:
        xs, ys = segments(lines)
        whiskers = positions(xs, ys, (0.0, oy))
    fliers_x = np.concatenate(
        [np.empty(0)] + [np.full(len(f), x[i]) for i, f in enumerate(layer.fliers)]
    )
    fliers_y = np.concatenate([np.empty(0), *layer.fliers])
    fliers = positions(fliers_x, fliers_y, (0.0, oy)) if len(fliers_y) else None
    return LayerArrays(rects=boxes, lines=whiskers, points=fliers)


def _viridis(values: np.ndarray) -> np.ndarray:
    """RGBA uint8 of values in [0, 1]."""
    import cmap as cmap_lib  # comes with fastplotlib (extra `gpuplots`)

    return cmap_lib.Colormap("viridis")(values, bytes=True)


def _density(layer: DensityLayer) -> Image:
    counts = layer.counts.astype(np.float32)
    image = np.log1p(counts)
    top = float(image.max()) if image.size else 1.0
    rgba = _viridis(image / max(top, 1e-9))
    rgba[counts == 0, 3] = 0  # empty cells transparent
    return Image(rgba, layer.x_range, layer.y_range)


def hex_rgb(color: str) -> tuple[int, int, int]:
    """`"#1f77b4"` -> (31, 119, 180) (the renderers' palette, `COLORS` / `MUTED`)."""
    text = color.lstrip("#")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _group_density(layer: GroupDensityLayer) -> Image:
    counts = layer.counts.astype(np.float32)  # (groups, rows, cols)
    total = counts.sum(axis=0)
    palette = np.array([hex_rgb(c) for c in layer.colors()], dtype=np.float32).reshape(-1, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = np.tensordot(counts, palette, axes=(0, 0)) / total[..., None]
    level = np.log1p(total) / max(float(np.log1p(total.max(initial=0))), 1e-9)
    rgba = np.empty((*total.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.nan_to_num(rgb).clip(0, 255)
    rgba[..., 3] = np.where(total > 0, 90 + 165 * level, 0)
    return Image(rgba, layer.x_range, layer.y_range)


def _matrix(layer: MatrixLayer) -> Image:
    values = layer.values.astype(np.float32)
    finite = values[np.isfinite(values)]
    low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    if low == high:
        low, high = low - 0.5, high + 0.5
    rgba = _viridis((values - low) / (high - low))
    rgba[~np.isfinite(values), 3] = 0  # no rows in the cell: empty
    rows, cols = values.shape
    return Image(rgba, (-0.5, cols - 0.5), (-0.5, rows - 0.5), (low, high))
