"""Plot renderer on fastplotlib (GPU: wgpu through pygfx), optional `gpuplots` extra.

Same contract as the pyqtgraph `PlotView` (`plotbackends.PlotCanvas`): draws the engine's
`PlotData` layers, emits `view_changed(View)` after a pan / zoom (debounced). Import it
only on the GUI thread, after `plotbackends.probe_gpu()` succeeded (see there).

How the layers map to fastplotlib graphics (0.7 has no bar or box graphic):

- `XYLayer`: `LineGraphic` (NaN = a gap, like pyqtgraph's `connect="finite"`) or
  `ScatterGraphic`.
- `BinsLayer`, `CategoryLayer`, `BoxLayer`: rectangles as one flat `MeshGraphic` each
  (two triangles per bar / box), plus a `LineGraphic` of NaN-separated segments for
  outlines, medians and whiskers, and a `ScatterGraphic` for outliers.
- `DensityLayer`, `GroupDensityLayer`, `MatrixLayer`: `ImageGraphic` (viridis, log scale
  for densities; RGBA for groups), scaled and offset onto the data ranges.
- Category labels: explicit ticks of fastplotlib's rulers; a time x axis: a tick formatter
  (UTC, like the naive timestamps it shows). Legend and colour bar are Qt widgets over /
  next to the canvas (fastplotlib 0.7 has neither).

Positions are float32 on the GPU: every graphic is drawn relative to an origin (the lower
data bound) and the rulers add it back (`Axes.offset`), else a time axis in epoch seconds
would be rounded to about two minutes.

Colours follow the Qt palette (light / dark) when the data is shown and on a palette
change; GPU-rendered text does not see the palette by itself.
"""

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

import cmap as cmap_lib
import fastplotlib as fpl
import numpy as np
from prettyqt.qt import QtCore, QtGui, QtWidgets
from rendercanvas.qt import QRenderWidget

from datacook.engine.plots import (
    COLORS,
    MUTED,
    BinsLayer,
    BoxLayer,
    CategoryLayer,
    DensityLayer,
    GroupDensityLayer,
    MatrixLayer,
    View,
    XYLayer,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.plots import Layer, PlotData


VIEW_DEBOUNCE_MS = 80
MARGINS = (40, 34, 14, 10)
"""Least room for the rulers and their labels in logical pixels (left, bottom, right,
top); `fit` keeps the data out of it. More when the labels need it (`_margins`)."""

MIN_CANVAS = (100, 80)
"""Least canvas size in logical pixels (see `GpuPlotView.__init__`)."""

SETTLE_FRAMES = 2
"""Frames after new data (or new margins) that check the rulers' label margins: the labels
of a frame are laid out while it is drawn, so their size is known in the frame after."""

FONT_SIZE = 11.0
LABEL_SIZE = 12.0


def _rgba(color: str | QtGui.QColor, alpha: float = 1.0) -> tuple[float, float, float, float]:
    c = QtGui.QColor(color)
    return (c.redF(), c.greenF(), c.blueF(), alpha)


def _positions(x: np.ndarray, y: np.ndarray, origin: tuple[float, float]) -> np.ndarray:
    """(n, 3) float32 xyz relative to `origin`: the one copy the GPU upload needs.

    The subtraction runs in float64 inside the ufunc (buffered), so no full-length float64
    temporary; fastplotlib takes a C-contiguous float32 (n, 3) array without copying it.
    """
    pos = np.zeros((len(x), 3), dtype=np.float32)
    np.subtract(x, origin[0], out=pos[:, 0], casting="same_kind")
    np.subtract(y, origin[1], out=pos[:, 1], casting="same_kind")
    return pos


def _empty(layer: Layer) -> bool:
    """Nothing to draw (no rows, or none in view)."""
    match layer:
        case XYLayer():
            return not len(layer.x)
        case MatrixLayer():
            return not layer.values.size
        case DensityLayer() | GroupDensityLayer():
            return not layer.counts.size
    return False


def _segments(lines: Sequence[tuple[float, float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """X / y of NaN-separated line segments (one `LineGraphic` for all of them)."""
    xs = np.full(len(lines) * 3, np.nan)
    ys = np.full(len(lines) * 3, np.nan)
    if lines:
        arr = np.asarray(lines, dtype=float)
        xs[0::3], ys[0::3], xs[1::3], ys[1::3] = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    return xs, ys


def _rect_mesh(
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


DAY = 86400
MINUTE = 60


def time_format(value: float, low: float, high: float) -> str:
    """Tick label of epoch seconds, precision by the visible span (UTC)."""
    try:
        moment = datetime.fromtimestamp(value, UTC)
    except OverflowError, OSError, ValueError:
        return ""
    span = abs(high - low)
    if span > 2 * 365 * DAY:
        return moment.strftime("%Y-%m")
    if span > 20 * DAY:
        return moment.strftime("%Y-%m-%d")
    if span > DAY:
        return moment.strftime("%m-%d %H:%M")
    if span > MINUTE:
        return moment.strftime("%H:%M:%S")
    return moment.strftime("%H:%M:%S.%f")[:-3]


class _ColorBar(QtWidgets.QWidget):
    """Viridis gradient with its value range (heatmap)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("plot-colorbar")
        self.low = 0.0
        self.high = 1.0
        lut = cmap_lib.Colormap("viridis").lut(256)
        self._gradient = QtGui.QLinearGradient(0, 1, 0, 0)
        self._gradient.setCoordinateMode(QtGui.QGradient.CoordinateMode.ObjectMode)
        for i in range(0, 256, 16):
            r, g, b, _a = lut[i]
            self._gradient.setColorAt(i / 255, QtGui.QColor.fromRgbF(r, g, b))
        self.setFixedWidth(72)

    def set_range(self, low: float, high: float) -> None:
        self.low, self.high = low, high
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        metrics = painter.fontMetrics()
        top, bottom = metrics.height(), self.height() - metrics.height()
        bar = QtCore.QRectF(4, top, 12, max(bottom - top, 1))
        painter.fillRect(bar, self._gradient)
        painter.setPen(self.palette().color(QtGui.QPalette.ColorRole.WindowText))
        for i in range(5):
            value = self.low + (self.high - self.low) * i / 4
            y = bottom - (bottom - top) * i / 4
            painter.drawText(QtCore.QPointF(20, y + metrics.ascent() / 2), f"{value:.4g}")
        painter.end()


class GpuPlotView(QtWidgets.QWidget):
    """A fastplotlib figure (one subplot) fed with `PlotData`."""

    LAYERS: ClassVar[tuple[type[Layer], ...]] = (
        XYLayer,
        BinsLayer,
        CategoryLayer,
        DensityLayer,
        GroupDensityLayer,
        BoxLayer,
        MatrixLayer,
    )
    view_changed = QtCore.Signal(object)
    """(View) after the user panned / zoomed (debounced)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.canvas = QRenderWidget(self, update_mode="ondemand")
        self.canvas.setObjectName("plot-canvas")
        # fastplotlib lays a subplot out with a negative size below about 40 px (its title row
        # and frame; wgpu then rejects every frame)
        self.canvas.setMinimumSize(*MIN_CANVAS)
        self.figure = fpl.Figure(canvas=self.canvas, size=(640, 400), names=[[""]])
        self.subplot: Any = self.figure[0, 0]
        self.subplot.camera.maintain_aspect = False
        self.subplot.toolbar = False
        self._clip_rulers()
        self.legend = QtWidgets.QLabel(self.canvas)
        self.legend.setObjectName("plot-legend")
        self.legend.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.legend.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.legend.hide()
        self.canvas.installEventFilter(self)
        self.colorbar = _ColorBar()
        self.colorbar.hide()
        self._graphics: list[Any] = []
        self._data: PlotData | None = None
        self._origin = (0.0, 0.0)
        self._fitting = False
        self._camera_state: tuple[float, ...] = ()
        self._settle = 0
        """Frames still to check the rulers' label margins after new data (`SETTLE_FRAMES`)."""
        self._refits = 0
        """Refits left for this data (labels that change width with every fit end there)."""
        self._refit = False
        """Fit again in a settle frame: the label margins are known only after a draw."""
        self._margins = MARGINS
        """Room for the rulers now (`_measured_margins`)."""
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(VIEW_DEBOUNCE_MS)
        self._timer.timeout.connect(self._emit_view)
        self.figure.add_animations(self._before_render)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.colorbar)
        self._apply_palette()
        self.figure.show(autoscale=False)
        # fastplotlib's draw function asks for the next frame at its end: a figure renders
        # (and is read back) continuously, also when idle or hidden. Draw on request only:
        # Qt paint / resize, `request_draw`, and the controllers' pan / zoom
        self.canvas.request_draw(self._draw)

    def _clip_rulers(self) -> None:
        """Rulers from their crossing on, like a plot frame.

        fastplotlib draws them across the whole viewport, crossing at the label margins:
        ticks below / left of the data, labels over each other.
        """
        axes = self.subplot.axes
        update = axes.update

        def clipped(bbox: np.ndarray, intersection: Sequence[float]) -> None:
            bbox = np.array(bbox, dtype=float)
            # (the camera is never flipped here; a viewport smaller than the label margins
            # puts the crossing past its edge: no ruler rather than an inverted one)
            bbox[0, 0] = min(max(bbox[0, 0], intersection[0]), bbox[1, 0])
            bbox[0, 1] = min(max(bbox[0, 1], intersection[1]), bbox[1, 1])
            update(bbox, intersection)

        axes.update = clipped

    @property
    def data(self) -> PlotData | None:
        return self._data

    def items(self) -> list[Any]:
        """The fastplotlib graphics of the shown layers (tests, inspection)."""
        return list(self._graphics)

    # --- theme -------------------------------------------------------------------------------
    def _apply_palette(self) -> None:
        palette = self.palette()
        base = palette.color(QtGui.QPalette.ColorRole.Base)
        text = palette.color(QtGui.QPalette.ColorRole.WindowText)
        self._text = text
        subplot = self.subplot
        subplot.background_color = _rgba(base)
        plane = subplot.frame.plane.material
        plane.color = _rgba(base)
        subplot.frame.title_graphic.visible = False
        axes = subplot.axes
        for ruler in (axes.x, axes.y):
            ruler.color = _rgba(text)
            ruler.text.font_size = FONT_SIZE
            ruler.label.font_size = LABEL_SIZE
            ruler.line_width = 1.0
            ruler.tick_size = 5.0
            ruler.min_tick_distance = 40
            ruler.text.material.outline_thickness = 0.0
        if axes.grids:
            grid = axes.grids.xy
            grid.major_color = _rgba(text, 0.15)
            grid.minor_color = _rgba(text, 0.0)
            grid.axis_color = _rgba(text, 0.0)
            grid.major_thickness = 1.0
            grid.minor_thickness = 0.0
        swatch_text = text.name()
        self.legend.setStyleSheet(
            f"QLabel#plot-legend {{ color: {swatch_text}; background: "
            f"rgba({base.red()}, {base.green()}, {base.blue()}, 200); padding: 4px; }}"
        )
        self.canvas.request_draw()

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "legend"):
            self._apply_palette()
            if (data := getattr(self, "_data", None)) is not None:
                self.show_data(data, fit=False)  # box lines take the text colour

    # --- view ----------------------------------------------------------------------------
    def _viewport(self) -> tuple[float, float, float, float]:
        """The subplot's rect in logical pixels, for the canvas size of now.

        fastplotlib lays the subplot out on the canvas' resize event, which only reaches
        it at the next draw: lay it out here, so `fit` right after a resize is right.
        """
        self.figure._fpl_reset_layout()
        x, y, w, h = self.subplot.viewport.rect
        return float(x), float(y), float(max(w, 1)), float(max(h, 1))

    def view(self, *, ranges: bool = True) -> View:
        """Size of the data area in device pixels and (with `ranges`) the visible ranges."""
        _x, _y, w, h = self._viewport()
        left, bottom, right, top = self._margins
        ratio = self.devicePixelRatioF()
        width = max(int((w - left - right) * ratio), 50)
        height = max(int((h - bottom - top) * ratio), 50)
        if not ranges:
            return View(width, height)
        (x0, x1), (y0, y1) = self.visible_ranges()
        return View(width, height, (x0, x1), (y0, y1))

    def visible_ranges(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Data ranges of the area inside the margins (in data units, origin added)."""
        cam = self.subplot.camera
        _x, _y, w, h = self._viewport()
        left, bottom, _right, _top = self._margins
        inner_w, inner_h = self._inner(w, h)
        cx, cy = float(cam.local.position[0]), float(cam.local.position[1])
        sx = cam.width / cam.zoom / w  # world units per logical pixel
        sy = cam.height / cam.zoom / h
        x0 = cx - cam.width / cam.zoom / 2 + left * sx
        x1 = x0 + inner_w * sx
        y0 = cy - cam.height / cam.zoom / 2 + bottom * sy
        y1 = y0 + inner_h * sy
        ox, oy = self._origin
        return (x0 + ox, x1 + ox), (y0 + oy, y1 + oy)

    def set_ranges(self, x: tuple[float, float], y: tuple[float, float]) -> None:
        """Show these data ranges inside the margins (emits `view_changed` like a zoom)."""
        ox, oy = self._origin
        (x0, x1), (y0, y1) = (x[0] - ox, x[1] - ox), (y[0] - oy, y[1] - oy)
        cam = self.subplot.camera
        _x, _y, w, h = self._viewport()
        left, bottom, _right, _top = self._margins
        inner_w, inner_h = self._inner(w, h)
        sx = (x1 - x0) / inner_w
        sy = (y1 - y0) / inner_h
        cam.zoom = 1.0
        cam.width = max(w * sx, 1e-12)
        cam.height = max(h * sy, 1e-12)
        cx = x0 - left * sx + cam.width / 2
        cy = y0 - bottom * sy + cam.height / 2
        cam.local.position = (cx, cy, float(cam.local.position[2]))
        self.canvas.request_draw()

    def _inner(self, w: float, h: float) -> tuple[float, float]:
        """Size of the data area inside the margins in logical pixels.

        At least 1: a dock smaller than its ruler labels must not invert the ranges.
        """
        left, bottom, right, top = self._margins
        return max(w - left - right, 1.0), max(h - bottom - top, 1.0)

    def _state(self) -> tuple[float, ...]:
        cam = self.subplot.camera
        return (*map(float, cam.local.position[:2]), cam.width, cam.height, cam.zoom)

    def _draw(self) -> None:
        self.figure._render(draw=False)  # fastplotlib 0.7 has no public hook for this

    def _before_render(self, _figure: object = None) -> None:
        """Every frame (GUI thread): a camera change starts the view debounce."""
        if self._settle > 0:
            self._settle -= 1
            margins = self._measured_margins()
            if margins != self._margins:
                self._margins = margins
                if self._refit and self._refits > 0:
                    self._refits -= 1
                    self.fit()
                # the rulers lay out their labels for this in the next frame: measure again
                self._settle = max(self._settle, SETTLE_FRAMES - 1)
            if self._settle > 0:
                self.canvas.request_draw()
        state = self._state()
        if state != self._camera_state:
            self._camera_state = state
            if not self._fitting and self._data is not None:
                self._timer.start()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        if watched is self.canvas and event.type() == QtCore.QEvent.Type.Resize:
            self._place_legend()  # the canvas' size of now (not yet in our resizeEvent)
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._data is not None and not self._fitting:
            self._timer.start()  # more pixels: more detail

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        """Free the GPU buffers and close the canvas.

        rendercanvas keeps an open canvas registered with its loop (and drawing) until it is
        closed.
        """
        self._timer.stop()
        self._settle = 0
        if self._graphics:
            self.clear()
        self.canvas.close()
        super().closeEvent(event)

    def _emit_view(self) -> None:
        self.view_changed.emit(self.view())

    # --- data ----------------------------------------------------------------------------
    def clear(self) -> None:
        self._timer.stop()
        for graphic in self._graphics:
            self.subplot.delete_graphic(graphic)
        self._graphics.clear()
        self.legend.hide()
        self.colorbar.hide()
        self._data = None
        self.canvas.request_draw()

    def _add(self, graphic: Any) -> Any:
        self.subplot.add_graphic(graphic, center=False)
        self._graphics.append(graphic)
        return graphic

    def show_data(self, data: PlotData, *, fit: bool) -> None:
        """Replace the drawn layers; `fit`: set the ranges to the data bounds."""
        self.clear()
        self._data = data
        first = data.layers[0] if data.layers else None
        categorical = isinstance(first, CategoryLayer | BoxLayer | MatrixLayer)
        ox = 0.0 if categorical or data.x_bounds is None else data.x_bounds[0]
        oy = 0.0 if isinstance(first, MatrixLayer) or data.y_bounds is None else data.y_bounds[0]
        if not fit and (ox, oy) != self._origin:  # the same data ranges in the new origin
            cam = self.subplot.camera
            x, y, z = map(float, cam.local.position)
            cam.local.position = (x + self._origin[0] - ox, y + self._origin[1] - oy, z)
            self._camera_state = self._state()  # not a user zoom
        self._origin = (ox, oy)
        axes = self.subplot.axes
        axes.offset = np.array([-ox, -oy, 0.0])
        axes.x.ticks = None
        axes.y.ticks = None
        axes.x.tick_format = time_format if data.x_kind == "time" else "0.4g"
        axes.y.tick_format = "0.4g"
        axes.x.label.set_text(data.x_label)
        axes.y.label.set_text(data.y_label)
        if axes.grids:
            axes.grids.xy.visible = not isinstance(first, MatrixLayer)
        legend: list[tuple[str, str]] = []
        for i, layer in enumerate(data.layers):
            muted = isinstance(layer, XYLayer) and layer.muted
            color = MUTED if muted else COLORS[i % len(COLORS)]
            if len(data.layers) > 1 and isinstance(layer, XYLayer):
                legend.append((layer.name, color))
            if _empty(layer):
                continue  # no rows (in view): wgpu takes no zero-size buffer
            match layer:
                case XYLayer(style="line"):
                    pos = _positions(layer.x, layer.y, self._origin)
                    self._add(fpl.LineGraphic(pos, thickness=1.5, colors=color))
                case XYLayer():
                    pos = _positions(layer.x, layer.y, self._origin)
                    self._add(
                        fpl.ScatterGraphic(
                            pos,
                            colors=_rgba(color, 0.55),
                            sizes=4,
                            edge_colors=None,
                            edge_width=0.0,
                            alpha_mode="blend",
                        )
                    )
                case BinsLayer():
                    edges = layer.edges - ox
                    heights = np.nan_to_num(layer.heights) - oy
                    self._rects(edges[:-1], edges[1:], np.full(len(heights), -oy), heights, color)
                case CategoryLayer():
                    positions = np.arange(len(layer.labels), dtype=float)
                    low, high = data.y_bounds or (0.0, 1.0)
                    heights = np.nan_to_num(layer.heights, nan=0.0, posinf=high, neginf=low)
                    self._rects(
                        positions - 0.4, positions + 0.4, np.zeros(len(heights)) - oy, heights - oy,
                        color, outline=False, alpha=1.0,
                    )  # fmt: skip
                    axes.x.ticks = dict(enumerate(layer.labels))
                case DensityLayer():
                    self._density(layer)
                case GroupDensityLayer():
                    self._group_density(layer)
                    legend += list(zip(layer.names, layer.colors(), strict=True))
                case BoxLayer():
                    self._boxes(layer, color)
                    axes.x.ticks = dict(enumerate(layer.labels))
                case MatrixLayer():
                    self._matrix(layer)
                    axes.x.ticks = dict(enumerate(layer.x_labels))
                    axes.y.ticks = dict(enumerate(layer.y_labels))
        self._set_legend(legend)
        if fit:
            self.fit()
        self._settle = SETTLE_FRAMES
        self._refit = fit
        self._refits = 3
        self.canvas.request_draw()

    def _measured_margins(self) -> tuple[int, int, int, int]:
        """Room the rulers' tick and axis labels take (fastplotlib places the rulers so)."""
        left, bottom, right, top = MARGINS
        try:
            x_margin, y_margin = self.subplot.axes._get_label_margins()
        except Exception:  # noqa: BLE001  (a private helper of fastplotlib 0.7)
            return self._margins
        return (max(left, int(y_margin) + 8), max(bottom, int(x_margin) + 8), right, top)

    def fit(self) -> None:
        """Ranges to the data bounds (category axes: all bars)."""
        data = self._data
        if data is None:
            return
        self._timer.stop()  # a pan / zoom still waiting for its debounce is overridden
        self._fitting = True
        try:
            layer = data.layers[0] if data.layers else None
            x = data.x_bounds or (0.0, 1.0)
            y = data.y_bounds or (0.0, 1.0)
            if isinstance(layer, CategoryLayer | BoxLayer):
                x = (-0.6, len(layer.labels) - 0.4)
            elif isinstance(layer, MatrixLayer):
                x = (-0.5, len(layer.x_labels) - 0.5)
                y = (-0.5, len(layer.y_labels) - 0.5)
            elif data.x_bounds is not None:
                pad = (x[1] - x[0]) * 0.02
                x = (x[0] - pad, x[1] + pad)
            if data.y_bounds is not None and not isinstance(layer, MatrixLayer):
                pad = (y[1] - y[0]) * 0.05
                y = (y[0] - pad, y[1] + pad)
            self.set_ranges(x, y)
            self._camera_state = self._state()  # not a user zoom
        finally:
            self._fitting = False

    def grab_image(self) -> QtGui.QImage:
        """Render now and return the widget as drawn (canvas, legend, colour bar)."""
        self.canvas.force_draw()
        for _ in range(3 * SETTLE_FRAMES):  # see `_settle`
            if self._settle <= 0:
                break
            self.canvas.force_draw()
        return self.grab().toImage()

    # --- graphics ------------------------------------------------------------------------
    def _rects(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        y0: np.ndarray,
        y1: np.ndarray,
        color: str,
        *,
        outline: bool = True,
        alpha: float = 0.8,
    ) -> None:
        if not len(x0):
            return
        pos, tris = _rect_mesh(x0, x1, y0, y1)
        self._add(
            fpl.MeshGraphic(pos, tris, mode="basic", colors=_rgba(color, alpha), alpha_mode="blend")
        )
        if outline:
            lines = [(a, lo, a, hi) for a, lo, hi in zip(x0, y0, y1, strict=True)] + [
                (a, hi, b, hi) for a, b, hi in zip(x0, x1, y1, strict=True)
            ]
            lines.append((float(x1[-1]), float(y0[-1]), float(x1[-1]), float(y1[-1])))
            xs, ys = _segments(lines)
            self._add(fpl.LineGraphic(_positions(xs, ys, (0.0, 0.0)), thickness=1.0, colors=color))

    def _image(
        self,
        image: np.ndarray,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        **kwargs: Any,
    ) -> None:
        """An image whose cell (row 0, col 0) is the lower left of the given data ranges."""
        rows, cols = image.shape[:2]
        graphic = fpl.ImageGraphic(image, **kwargs)
        sx = (x_range[1] - x_range[0]) / cols
        sy = (y_range[1] - y_range[0]) / rows
        graphic.scale = (sx, sy, 1.0)
        ox, oy = self._origin
        graphic.offset = (x_range[0] - ox + sx / 2, y_range[0] - oy + sy / 2, -1.0)
        self._add(graphic)

    def _density(self, layer: DensityLayer) -> None:
        counts = layer.counts.astype(np.float32)
        image = np.log1p(counts)
        top = float(image.max()) if image.size else 1.0
        rgba = cmap_lib.Colormap("viridis")(image / max(top, 1e-9), bytes=True)
        rgba[counts == 0, 3] = 0  # empty cells transparent
        self._image(rgba, layer.x_range, layer.y_range, vmin=0, vmax=255)

    def _group_density(self, layer: GroupDensityLayer) -> None:
        counts = layer.counts.astype(np.float32)  # (groups, rows, cols)
        total = counts.sum(axis=0)
        palette = np.array(
            [[c.red(), c.green(), c.blue()] for c in map(QtGui.QColor, layer.colors())],
            dtype=np.float32,
        ).reshape(-1, 3)
        with np.errstate(invalid="ignore", divide="ignore"):
            rgb = np.tensordot(counts, palette, axes=(0, 0)) / total[..., None]
        level = np.log1p(total) / max(float(np.log1p(total.max(initial=0))), 1e-9)
        rgba = np.empty((*total.shape, 4), dtype=np.uint8)
        rgba[..., :3] = np.nan_to_num(rgb).clip(0, 255)
        rgba[..., 3] = np.where(total > 0, 90 + 165 * level, 0)
        self._image(rgba, layer.x_range, layer.y_range, vmin=0, vmax=255)

    def _matrix(self, layer: MatrixLayer) -> None:
        values = layer.values.astype(np.float32)
        finite = values[np.isfinite(values)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        if low == high:
            low, high = low - 0.5, high + 0.5
        rgba = cmap_lib.Colormap("viridis")((values - low) / (high - low), bytes=True)
        rgba[~np.isfinite(values), 3] = 0  # no rows in the cell: empty
        rows, cols = values.shape
        self._image(rgba, (-0.5, cols - 0.5), (-0.5, rows - 0.5), vmin=0, vmax=255)
        self.colorbar.set_range(low, high)
        self.colorbar.show()

    def _boxes(self, layer: BoxLayer, color: str) -> None:
        """Box (q1 to q3), median line, whiskers with caps, outliers; box i at x = i."""
        oy = self._origin[1]
        x = np.arange(len(layer.labels), dtype=float)
        drawn = np.isfinite(layer.q1)  # an empty group has no box
        self._rects(
            x[drawn] - 0.3, x[drawn] + 0.3, layer.q1[drawn] - oy, layer.q3[drawn] - oy,
            color, outline=False, alpha=0.6,
        )  # fmt: skip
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
        if lines:
            xs, ys = _segments(lines)
            self._add(
                fpl.LineGraphic(
                    _positions(xs, ys, (0.0, oy)), thickness=1.0, colors=_rgba(self._text)
                )
            )
        fliers_x = np.concatenate(
            [np.empty(0)] + [np.full(len(f), x[i]) for i, f in enumerate(layer.fliers)]
        )
        fliers_y = np.concatenate([np.empty(0), *layer.fliers])
        if len(fliers_y):
            self._add(
                fpl.ScatterGraphic(
                    _positions(fliers_x, fliers_y, (0.0, oy)),
                    colors=_rgba(color, 0.0),
                    edge_colors=color,
                    edge_width=1.0,
                    sizes=6,
                    alpha_mode="blend",
                )
            )

    # --- legend --------------------------------------------------------------------------
    def _set_legend(self, entries: list[tuple[str, str]]) -> None:
        if not entries:
            self.legend.hide()
            return
        rows = "".join(
            f'<tr><td style="color:{color}">&#9632;</td><td>&nbsp;{_escape(name)}</td></tr>'
            for name, color in entries
        )
        self.legend.setText(f"<table cellspacing=0>{rows}</table>")
        self.legend.adjustSize()
        self._place_legend()
        self.legend.show()
        self.legend.raise_()

    def _place_legend(self) -> None:
        self.legend.move(max(self.canvas.width() - self.legend.width() - 12, 0), 10)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
