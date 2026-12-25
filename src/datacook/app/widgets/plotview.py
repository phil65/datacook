"""Plot renderer on pyqtgraph: draws the engine's `PlotData` layers (optional `plots` extra).

The renderer knows layers, not plot kinds: `XYLayer` (lines / markers), `BinsLayer` (one
filled step path), `CategoryLayer` (bars + label ticks), `DensityLayer` (an image, log
colour scale, empty cells transparent), `GroupDensityLayer` (an RGBA image: per cell the
mix of its groups' colours, more opaque with more points), `BoxLayer` (boxes, median,
whiskers, outliers), `MatrixLayer` (an image with label ticks on both axes and a colour
bar). Layer i gets colour i; a muted
layer (the "other" of a colour grouping) is grey. It never sees more than the engine's reduced data
(a few thousand points per pixel width), which is why plain pyqtgraph (QPainter, no
OpenGL) is fast enough: numbers in `docs/design/visualization.md`.

Pan / zoom emits `view_changed(View)` (debounced); the dock re-prepares zoomable kinds for
the new ranges, so detail follows the zoom without ever handing all rows to the widget.
Ranges set by `show_data(fit=True)` do not emit.
"""

from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from prettyqt.qt import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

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
    from datacook.engine.plots import Layer, PlotData


VIEW_DEBOUNCE_MS = 80


class PlotView(QtWidgets.QWidget):
    """A pyqtgraph plot widget fed with `PlotData` (`plotbackends.PlotCanvas`)."""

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
        palette = self.palette()
        self._text = palette.color(QtGui.QPalette.ColorRole.WindowText)
        self.plot = pg.PlotWidget(background=palette.color(QtGui.QPalette.ColorRole.Base))
        self.plot.setObjectName("plot-canvas")
        self.plot_item: pg.PlotItem = self.plot.getPlotItem()
        self.plot_item.showGrid(x=True, y=True, alpha=0.15)
        self.plot_item.setMenuEnabled(False)
        self._apply_palette()
        self.legend = self.plot_item.addLegend(offset=(-10, 10), labelTextColor=self._text)
        self._time_axes: dict[Literal["bottom", "left"], bool] = {"bottom": False, "left": False}
        self._items: list[Any] = []
        self._colorbar: pg.ColorBarItem | None = None
        self._data: PlotData | None = None
        self._fitting = False
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(VIEW_DEBOUNCE_MS)
        self._timer.timeout.connect(self._emit_view)
        self.view_box.sigRangeChanged.connect(self._on_range_changed)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot)

    def _apply_palette(self) -> None:
        """Background and axes in the colours of the Qt palette (light / dark)."""
        palette = self.palette()
        self._text = palette.color(QtGui.QPalette.ColorRole.WindowText)
        self.plot.setBackground(palette.color(QtGui.QPalette.ColorRole.Base))
        for name in ("left", "bottom"):
            axis = self.plot_item.getAxis(name)
            axis.setPen(self._text)
            axis.setTextPen(self._text)

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "_data"):
            self._apply_palette()
            if self._data is not None:
                self.show_data(self._data, fit=False)  # labels, legend, box lines

    def grab_image(self) -> QtGui.QImage:
        """The plot as drawn now (screenshots, export)."""
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.LayoutRequest)
        return self.grab().toImage()

    @property
    def view_box(self) -> pg.ViewBox:
        return self.plot_item.getViewBox()

    @property
    def data(self) -> PlotData | None:
        return self._data

    def items(self) -> list[Any]:
        """The pyqtgraph items of the shown layers (tests, inspection)."""
        return list(self._items)

    # --- view ----------------------------------------------------------------------------
    def view(self, *, ranges: bool = True) -> View:
        """Size in device pixels and (with `ranges`) the visible data ranges."""
        rect = self.view_box.sceneBoundingRect()
        ratio = self.devicePixelRatioF()
        width = max(int(rect.width() * ratio), 50)
        height = max(int(rect.height() * ratio), 50)
        if not ranges:
            return View(width, height)
        (x0, x1), (y0, y1) = self.view_box.viewRange()
        return View(width, height, (float(x0), float(x1)), (float(y0), float(y1)))

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._on_range_changed()  # more pixels: more detail

    def _on_range_changed(self, *_args: object) -> None:
        if not self._fitting and self._data is not None:
            self._timer.start()

    def _emit_view(self) -> None:
        self.view_changed.emit(self.view())

    # --- data ----------------------------------------------------------------------------
    def clear(self) -> None:
        self._timer.stop()
        for item in self._items:
            self.plot_item.removeItem(item)
        self._items.clear()
        self.legend.clear()
        if self._colorbar is not None:
            layout: QtWidgets.QGraphicsGridLayout = self.plot_item.layout  # ty: ignore[invalid-assignment]
            layout.removeItem(self._colorbar)
            if (scene := self._colorbar.scene()) is not None:
                scene.removeItem(self._colorbar)
            self._colorbar = None
        self._data = None

    def show_data(self, data: PlotData, *, fit: bool) -> None:
        """Replace the drawn layers; `fit`: set the ranges to the data bounds."""
        self.clear()
        self._data = data
        self._set_time_axis("bottom", data.x_kind == "time")
        self._set_time_axis("left", data.y_kind == "time")
        bottom = self.plot_item.getAxis("bottom")
        bottom.setTicks(None)
        left = self.plot_item.getAxis("left")
        left.setTicks(None)
        grid = not any(isinstance(layer, MatrixLayer) for layer in data.layers)
        self.plot_item.showGrid(x=grid, y=grid, alpha=0.15)  # no lines across the cells
        self.plot_item.setLabel("bottom", data.x_label, color=self._text.name())
        self.plot_item.setLabel("left", data.y_label, color=self._text.name())
        for i, layer in enumerate(data.layers):
            if isinstance(layer, MatrixLayer) and not layer.values.size:
                continue  # no rows: an empty heatmap (an image needs cells)
            muted = isinstance(layer, XYLayer) and layer.muted
            color = MUTED if muted else COLORS[i % len(COLORS)]
            match layer:
                case XYLayer(style="line"):
                    pen = pg.mkPen(color, width=1)
                    item = pg.PlotDataItem(layer.x, layer.y, pen=pen, connect="finite")
                case XYLayer():
                    brush = QtGui.QColor(color)
                    brush.setAlpha(140)
                    item = pg.ScatterPlotItem(layer.x, layer.y, size=4, pen=None, brush=brush)
                case BinsLayer():
                    brush = QtGui.QColor(color)
                    brush.setAlpha(170)
                    item = pg.PlotDataItem(
                        layer.edges,
                        layer.heights,
                        stepMode="center",
                        fillLevel=0,
                        fillOutline=True,
                        brush=brush,
                        pen=pg.mkPen(color, width=1),
                    )
                case CategoryLayer():
                    positions = np.arange(len(layer.labels), dtype=float)
                    # NaN (an all-null group): no bar; +-inf: to the edge of the y range
                    low, high = data.y_bounds or (0.0, 1.0)
                    heights = np.nan_to_num(layer.heights, nan=0.0, posinf=high, neginf=low)
                    item = pg.BarGraphItem(
                        x=positions, height=heights, width=0.8, brush=color, pen=None
                    )
                    bottom.setTicks([list(zip(positions, layer.labels, strict=True))])
                case DensityLayer():
                    item = self._density_item(layer)
                case GroupDensityLayer():
                    item = self._group_density_item(layer)
                case BoxLayer():
                    self._add_boxes(layer, color)
                    positions = range(len(layer.labels))
                    bottom.setTicks([list(zip(positions, layer.labels, strict=True))])
                    continue
                case MatrixLayer():
                    item = self._matrix_item(layer)
                    bottom.setTicks([list(enumerate(layer.x_labels))])
                    left.setTicks([list(enumerate(layer.y_labels))])
            self.plot_item.addItem(item)
            self._items.append(item)
            if len(data.layers) > 1 and isinstance(layer, XYLayer):
                self.legend.addItem(item, layer.name)
            if isinstance(layer, GroupDensityLayer):
                for name, group_color in zip(layer.names, layer.colors(), strict=True):
                    swatch = pg.ScatterPlotItem(size=8, pen=None, brush=group_color)
                    self.legend.addItem(swatch, name)
        if fit:
            self.fit()

    def fit(self) -> None:
        """Ranges to the data bounds (category axes: all bars)."""
        data = self._data
        if data is None:
            return
        self._timer.stop()  # a pan / zoom still waiting for its debounce is overridden
        self._fitting = True
        try:
            self.view_box.disableAutoRange()
            layer = data.layers[0] if data.layers else None
            if isinstance(layer, CategoryLayer | BoxLayer):
                self.view_box.setXRange(-0.6, len(layer.labels) - 0.4, padding=0)
            elif isinstance(layer, MatrixLayer):
                self.view_box.setXRange(-0.5, len(layer.x_labels) - 0.5, padding=0)
                self.view_box.setYRange(-0.5, len(layer.y_labels) - 0.5, padding=0)
            elif data.x_bounds is not None:
                self.view_box.setXRange(*data.x_bounds, padding=0.02)
            if data.y_bounds is not None:
                self.view_box.setYRange(*data.y_bounds, padding=0.05)
        finally:
            self._fitting = False

    def _density_item(self, layer: DensityLayer) -> pg.ImageItem:
        counts = layer.counts.astype(np.float32)
        image = np.log1p(counts)
        image[counts == 0] = np.nan  # transparent
        item = pg.ImageItem(image.T, axisOrder="col-major")
        top = float(np.nanmax(image)) if np.isfinite(image).any() else 1.0
        item.setLookupTable(pg.colormap.get("viridis").getLookupTable(nPts=256))
        item.setLevels((0.0, max(top, 1e-9)))
        (x0, x1), (y0, y1) = layer.x_range, layer.y_range
        item.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        return item

    def _group_density_item(self, layer: GroupDensityLayer) -> pg.ImageItem:
        counts = layer.counts.astype(np.float32)  # (groups, rows, cols)
        total = counts.sum(axis=0)
        colors = [QtGui.QColor(c) for c in layer.colors()]
        palette = np.array([(c.red(), c.green(), c.blue()) for c in colors], dtype=np.float32)
        palette = palette.reshape(-1, 3)  # no groups: (0, 3), not (0,)
        with np.errstate(invalid="ignore", divide="ignore"):
            rgb = np.tensordot(counts, palette, axes=(0, 0)) / total[..., None]
        level = np.log1p(total) / max(float(np.log1p(total.max())), 1e-9)
        rgba = np.empty((*total.shape, 4), dtype=np.uint8)
        rgba[..., :3] = np.nan_to_num(rgb).clip(0, 255)
        rgba[..., 3] = np.where(total > 0, 90 + 165 * level, 0)
        item = pg.ImageItem(rgba, axisOrder="row-major")
        (x0, x1), (y0, y1) = layer.x_range, layer.y_range
        item.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        return item

    def _add(self, item: Any) -> None:
        self.plot_item.addItem(item)
        self._items.append(item)

    def _add_boxes(self, layer: BoxLayer, color: str) -> None:
        """Box (q1 to q3), median line, whiskers with caps, outliers; box i at x = i."""
        x = np.arange(len(layer.labels), dtype=float)
        fill = QtGui.QColor(color)
        fill.setAlpha(110)
        drawn = np.isfinite(layer.q1)  # an empty group has no box
        self._add(
            pg.BarGraphItem(
                x=x[drawn],
                y0=layer.q1[drawn],
                height=(layer.q3 - layer.q1)[drawn],
                width=0.6,
                brush=fill,
                pen=pg.mkPen(color, width=1),
            )
        )
        half, cap = 0.3, 0.15
        segments = []  # (x0, y0, x1, y1): median, whiskers, caps
        for i in np.flatnonzero(drawn):
            q1, q3, low, high = layer.q1[i], layer.q3[i], layer.low[i], layer.high[i]
            segments += [
                (x[i] - half, layer.median[i], x[i] + half, layer.median[i]),
                (x[i], q3, x[i], high),
                (x[i], q1, x[i], low),
                (x[i] - cap, high, x[i] + cap, high),
                (x[i] - cap, low, x[i] + cap, low),
            ]
        if segments:
            lines = np.array(segments, dtype=float)
            xs = lines[:, [0, 2]].ravel()
            ys = lines[:, [1, 3]].ravel()
            self._add(pg.PlotDataItem(xs, ys, connect="pairs", pen=pg.mkPen(self._text, width=1)))
        # no boxes at all (an empty frame, an all-null group column): nothing to concatenate
        fliers_x = np.concatenate(
            [np.empty(0)] + [np.full(len(f), x[i]) for i, f in enumerate(layer.fliers)]
        )
        fliers_y = np.concatenate([np.empty(0), *layer.fliers])
        if len(fliers_y):
            self._add(
                pg.ScatterPlotItem(
                    fliers_x, fliers_y, size=5, pen=pg.mkPen(color), brush=None, symbol="o"
                )
            )

    def _matrix_item(self, layer: MatrixLayer) -> pg.ImageItem:
        values = layer.values.astype(np.float32)
        finite = values[np.isfinite(values)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        if low == high:
            low, high = low - 0.5, high + 0.5
        item = pg.ImageItem(values, axisOrder="row-major")  # NaN cells: transparent
        cmap = pg.colormap.get("viridis")
        item.setLookupTable(cmap.getLookupTable(nPts=256))
        item.setLevels((low, high))
        rows, cols = values.shape
        item.setRect(QtCore.QRectF(-0.5, -0.5, cols, rows))
        bar = pg.ColorBarItem(values=(low, high), colorMap=cmap, interactive=False, width=12)
        bar.setImageItem(item, insert_in=self.plot_item)
        bar.getAxis("right").setTextPen(self._text)
        self._colorbar = bar
        return item

    def _set_time_axis(self, orientation: Literal["bottom", "left"], time: bool) -> None:
        if time == self._time_axes[orientation]:
            return
        self._time_axes[orientation] = time
        axis = (
            pg.DateAxisItem(orientation=orientation, utcOffset=0)
            if time
            else pg.AxisItem(orientation)
        )
        axis.setPen(self._text)
        axis.setTextPen(self._text)
        self.plot_item.setAxisItems({orientation: axis})


def render_png(data: PlotData, width: int, height: int) -> bytes:
    """`data` drawn by a `PlotView` of `width` x `height` off screen, as PNG (GUI thread).

    The agent server's `render_plot` in the app: the same renderer as the Plot dock. A
    high-DPI screen's larger grab is scaled to the size asked for.
    """
    view = PlotView()
    view.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
    view.resize(width, height)
    try:
        view.show()
        view.show_data(data, fit=True)
        # layouts of the graphics items (only those events: no posted calls run here)
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.LayoutRequest)
        image = view.grab().toImage()
        if image.width() != width or image.height() != height:
            image = image.scaled(
                width,
                height,
                QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
        buffer = QtCore.QBuffer()
        buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        if not QtGui.QImageWriter(buffer, b"png").write(image):
            msg = "the plot image could not be written as PNG"
            raise OSError(msg)
        return bytes(buffer.data().data())
    finally:
        view.clear()
        view.close()
        view.deleteLater()
