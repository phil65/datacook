"""Plot renderer on pyqtgraph: draws the engine's `PlotData` layers (optional `plots` extra).

The renderer knows layers, not plot kinds: `XYLayer` (lines / markers), `BinsLayer` (one
filled step path), `CategoryLayer` (bars + label ticks), `DensityLayer` (an image, log
colour scale, empty cells transparent). It never sees more than the engine's reduced data
(a few thousand points per pixel width), which is why plain pyqtgraph (QPainter, no
OpenGL) is fast enough: numbers in `docs/design/visualization.md`.

Pan / zoom emits `view_changed(View)` (debounced); the dock re-prepares zoomable kinds for
the new ranges, so detail follows the zoom without ever handing all rows to the widget.
Ranges set by `show_data(fit=True)` do not emit.
"""

from typing import TYPE_CHECKING, Any

import numpy as np
from prettyqt.qt import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from datacook.engine.plots import BinsLayer, CategoryLayer, DensityLayer, View, XYLayer


if TYPE_CHECKING:
    from datacook.engine.plots import PlotData


COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)
"""Series colours (matplotlib's tab10, so the exported code looks the same)."""

VIEW_DEBOUNCE_MS = 80


class PlotView(QtWidgets.QWidget):
    """A pyqtgraph plot widget fed with `PlotData`."""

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
        for name in ("left", "bottom"):
            axis = self.plot_item.getAxis(name)
            axis.setPen(self._text)
            axis.setTextPen(self._text)
        self.legend = self.plot_item.addLegend(offset=(-10, 10), labelTextColor=self._text)
        self._time_axis = False
        self._items: list[Any] = []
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
        self._data = None

    def show_data(self, data: PlotData, *, fit: bool) -> None:
        """Replace the drawn layers; `fit`: set the ranges to the data bounds."""
        self.clear()
        self._data = data
        self._set_time_axis(data.x_kind == "time")
        bottom = self.plot_item.getAxis("bottom")
        bottom.setTicks(None)
        self.plot_item.setLabel("bottom", data.x_label, color=self._text.name())
        self.plot_item.setLabel("left", data.y_label, color=self._text.name())
        for i, layer in enumerate(data.layers):
            color = COLORS[i % len(COLORS)]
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
            self.plot_item.addItem(item)
            self._items.append(item)
            if len(data.layers) > 1 and isinstance(layer, XYLayer):
                self.legend.addItem(item, layer.name)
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
            if isinstance(layer, CategoryLayer):
                self.view_box.setXRange(-0.6, len(layer.labels) - 0.4, padding=0)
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

    def _set_time_axis(self, time: bool) -> None:
        if time == self._time_axis:
            return
        self._time_axis = time
        axis = pg.DateAxisItem(orientation="bottom") if time else pg.AxisItem("bottom")
        axis.setPen(self._text)
        axis.setTextPen(self._text)
        self.plot_item.setAxisItems({"bottom": axis})
