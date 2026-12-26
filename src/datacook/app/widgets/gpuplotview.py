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
  (UTC, like the naive timestamps it shows); number axes: another (`number_format`, digits
  by the visible span). Legend and colour bar are Qt widgets over / next to the canvas
  (fastplotlib 0.7 has neither).

Positions are float32 on the GPU: every graphic is drawn relative to an origin (the lower
data bound) and the rulers add it back (`Axes.offset`), else a time axis in epoch seconds
would be rounded to about two minutes.

The arrays (positions, meshes, images) come from `gpuarrays.build`, which the Plot dock
runs on the view pool; the graphics from `gpugraphics`, which the shader warm-up after the
GPU probe uses too. Here, on the GUI thread: the graphics, the camera, rulers and legend.

Colours follow the Qt palette (light / dark) when the data is shown and on a palette
change; GPU-rendered text does not see the palette by itself.
"""

from datetime import UTC, datetime
import math
from typing import TYPE_CHECKING, Any, ClassVar

import cmap as cmap_lib
import numpy as np
from prettyqt.qt import QtCore, QtGui, QtWidgets
from rendercanvas.qt import QRenderWidget

from datacook.app.widgets import gpuarrays, gpugraphics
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
    from datacook.app.widgets.gpuarrays import GpuArrays, LayerArrays
    from datacook.engine.plots import Layer, PlotData


VIEW_DEBOUNCE_MS = 80
MARGINS = (40, 34, 14, 10)
"""Least room for the rulers and their labels in logical pixels (left, bottom, right,
top); `fit` keeps the data out of it. More when the labels need it (`_margins`)."""

MIN_CANVAS = (100, 80)
"""Least canvas size in logical pixels (see `GpuPlotView.__init__`)."""

TICK_DISTANCE = 40
"""Least distance of ticks in logical pixels; more on the x axis if the labels are wide."""
DIGIT_WIDTH = 7

SETTLE_FRAMES = 2
"""Frames after new data (or new margins) that check the rulers' label margins: the labels
of a frame are laid out while it is drawn, so their size is known in the frame after."""


def _rgba(color: str | QtGui.QColor, alpha: float = 1.0) -> tuple[float, float, float, float]:
    c = QtGui.QColor(color)
    return (c.redF(), c.greenF(), c.blueF(), alpha)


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


def number_format(value: float, low: float, high: float) -> str:
    """Tick label of a number, with the digits that tell ticks in the visible span apart.

    `123410` and `48.132`, not `1.234e+05` and `48.13` for all of them (pygfx's "0.4g").
    """
    span, size = abs(high - low), max(abs(low), abs(high))
    if not 0 < span < math.inf:
        return f"{value:.6g}"
    places = 3 - math.floor(math.log10(span))  # a thousandth of the span: finer than any tick
    if abs(value) < 10.0**-places:
        return "0"
    digits = math.floor(math.log10(size)) + places  # after the first one
    if size < 1e-4 or (size >= 1e7 and (digits <= 6 or size >= 1e15)):  # noqa: PLR2004
        mantissa, exponent = f"{value:.{min(digits, 15)}e}".split("e")
        return f"{_strip_zeros(mantissa)}e{exponent}"
    return _strip_zeros(f"{value:.{min(max(places, 0), 15)}f}")


def _strip_zeros(number: str) -> str:
    return number.rstrip("0").rstrip(".") if "." in number else number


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
        self.figure = gpugraphics.make_figure(self.canvas)
        self.subplot: Any = self.figure[0, 0]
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
        self._arrays: GpuArrays | None = None
        """The arrays of the shown data (a palette change draws them again)."""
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
        gpugraphics.style(self.subplot, _rgba(base), _rgba(text))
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
        self._space_labels()
        state = self._state()
        if state != self._camera_state:
            self._camera_state = state
            if not self._fitting and self._data is not None:
                self._timer.start()

    def _space_labels(self) -> None:
        """Room for the labels of the x axis next to each other: they get longer in a zoom."""
        axis = self.subplot.axes.x
        if self._data is None or axis.ticks is not None or not callable(axis.tick_format):
            return
        (low, high), _y = self.visible_ranges()
        if not 0 < high - low < math.inf:
            return
        step = 10.0 ** math.floor(math.log10((high - low) / 5))  # about that of the ticks
        label = axis.tick_format(math.ceil(low / step) * step, low, high)
        axis.min_tick_distance = max(TICK_DISTANCE, DIGIT_WIDTH * (len(label) + 1))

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
        self._arrays = None
        self.canvas.request_draw()

    def _add(self, graphic: Any) -> Any:
        gpugraphics.add(self.subplot, graphic)
        self._graphics.append(graphic)
        return graphic

    def show_data(self, data: PlotData, *, fit: bool, arrays: GpuArrays | None = None) -> None:
        """Replace the drawn layers; `fit`: set the ranges to the data bounds.

        `arrays`: `gpuarrays.build(data)`, made off the GUI thread (the Plot dock's prepare
        job); without them (or for other data) they are built here.
        """
        if arrays is None or arrays.data is not data:
            kept = self._arrays  # a palette change shows the same data again
            arrays = kept if kept is not None and kept.data is data else gpuarrays.build(data)
        self.clear()
        self._data = data
        self._arrays = arrays
        first = data.layers[0] if data.layers else None
        ox, oy = arrays.origin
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
        axes.x.tick_format = time_format if data.x_kind == "time" else number_format
        axes.y.tick_format = time_format if data.y_kind == "time" else number_format
        axes.x.label.set_text(data.x_label)
        axes.y.label.set_text(data.y_label)
        if axes.grids:
            axes.grids.xy.visible = not isinstance(first, MatrixLayer)
        legend: list[tuple[str, str]] = []
        for i, (layer, parts) in enumerate(zip(data.layers, arrays.layers, strict=True)):
            muted = isinstance(layer, XYLayer) and layer.muted
            color = MUTED if muted else COLORS[i % len(COLORS)]
            if len(data.layers) > 1 and isinstance(layer, XYLayer):
                legend.append((layer.name, color))
            if parts is None:
                continue  # no rows (in view): wgpu takes no zero-size buffer
            self._add_layer(layer, parts, color)
            match layer:
                case CategoryLayer() | BoxLayer():
                    axes.x.ticks = dict(enumerate(layer.labels))
                case GroupDensityLayer():
                    legend += list(zip(layer.names, layer.colors(), strict=True))
                case MatrixLayer():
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
    def _add_layer(self, layer: Layer, parts: LayerArrays, color: str) -> None:
        """The graphics of one layer from its arrays (`gpuarrays`)."""
        if parts.positions is not None:
            if isinstance(layer, XYLayer) and layer.style == "line":
                self._add(gpugraphics.line(parts.positions, color))
            else:
                self._add(
                    gpugraphics.scatter(parts.positions, _rgba(color, gpugraphics.POINT_ALPHA))
                )
        if (rects := parts.rects) is not None:
            self._add(gpugraphics.mesh(rects, _rgba(color, rects.alpha)))
            if rects.outline is not None:
                self._add(
                    gpugraphics.line(rects.outline, color, thickness=gpugraphics.OUTLINE_WIDTH)
                )
        if parts.lines is not None:  # box quartiles and whiskers: the text colour
            text = _rgba(self._text)
            self._add(gpugraphics.line(parts.lines, text, thickness=gpugraphics.OUTLINE_WIDTH))
        if parts.points is not None:
            self._add(gpugraphics.rings(parts.points, color))
        if (img := parts.image) is not None:
            self._add(gpugraphics.image(img, self._origin))
            if img.value_range is not None:
                self.colorbar.set_range(*img.value_range)
                self.colorbar.show()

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
