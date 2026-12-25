"""A plot as a PNG image without Qt: matplotlib (Agg) draws the `PlotData` layers.

The agent server's `render_plot` uses it headless (the app draws with its own renderer,
`app/widgets/plotview.py`). It draws the same reduced data the Plot dock gets
(`PlotKind.prepare` for a view of the image's size), not the plot's generated code on the
whole frame: the cost depends on the pixels, not on the rows (a scatter of 10M rows is a
density image here too), and what the agent sees is what the user sees in the app.

Object-oriented matplotlib only (`Figure` + the Agg canvas, no `pyplot` figure state); still
one image at a time (`_LOCK`: matplotlib's cached fonts are shared and not thread-safe).
matplotlib comes with the extra `plots`.
"""

import importlib.util
import io
import threading
from typing import TYPE_CHECKING, Any

lazy import numpy as np

from datacook.engine.plots.base import (
    COLORS,
    MUTED,
    BinsLayer,
    BoxLayer,
    CategoryLayer,
    DensityLayer,
    GroupDensityLayer,
    MatrixLayer,
    XYLayer,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from datacook.engine.plots.base import PlotData


DPI = 100
MAX_TICK_LABELS = 30
"""Category / matrix labels drawn per axis (every k-th one beyond that)."""
LABEL_CHARS = 24
"""A tick label longer than this is cut (`…`)."""
SECONDS_PER_DAY = 86_400.0


def available() -> bool:
    return importlib.util.find_spec("matplotlib") is not None


_LOCK = threading.Lock()
"""One image at a time: matplotlib shares its font objects between figures."""


def render_png(data: PlotData, width: int, height: int) -> bytes:
    """`data` drawn on a `width` x `height` pixel PNG (raises ImportError without matplotlib)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with _LOCK:
        fig = Figure(figsize=(width / DPI, height / DPI), dpi=DPI)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        _draw(fig, ax, data)
        fig.set_layout_engine("tight")
        out = io.BytesIO()
        fig.savefig(out, format="png", dpi=DPI)
    return out.getvalue()


def _draw(fig: Any, ax: Any, data: PlotData) -> None:
    x_time = data.x_kind == "time"
    y_time = data.y_kind == "time"

    def fx(values: Any) -> Any:
        """The x values for matplotlib: seconds since the epoch -> days (its date unit)."""
        return np.asarray(values, dtype=float) / SECONDS_PER_DAY if x_time else values

    def fy(values: Any) -> Any:
        """The y values for matplotlib: seconds since the epoch -> days (its date unit)."""
        return np.asarray(values, dtype=float) / SECONDS_PER_DAY if y_time else values

    grid = not any(isinstance(layer, MatrixLayer) for layer in data.layers)
    if grid:
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
    ax.set_xlabel(data.x_label)
    ax.set_ylabel(data.y_label)
    legend = False
    for i, layer in enumerate(data.layers):
        color = COLORS[i % len(COLORS)]
        match layer:
            case XYLayer():
                color = MUTED if layer.muted else color
                label = layer.name if len(data.layers) > 1 else None
                if layer.style == "line":
                    ax.plot(fx(layer.x), fy(layer.y), color=color, linewidth=1, label=label)
                else:
                    ax.scatter(
                        fx(layer.x), fy(layer.y), s=4, color=color, alpha=0.55, lw=0, label=label
                    )
                legend = legend or label is not None
            case BinsLayer():
                edges = fx(layer.edges)
                ax.stairs(layer.heights, edges, fill=True, color=color, alpha=0.67)
                ax.stairs(layer.heights, edges, color=color, linewidth=1)
            case CategoryLayer():
                low, high = data.y_bounds or (0.0, 1.0)
                heights = np.nan_to_num(layer.heights, nan=0.0, posinf=high, neginf=low)
                ax.bar(np.arange(len(layer.labels)), heights, width=0.8, color=color)
                _ticks(ax.set_xticks, layer.labels)
            case DensityLayer():
                counts = layer.counts.astype(np.float64)
                image = np.ma.masked_equal(np.log1p(counts), 0.0)  # empty cells: transparent
                ax.imshow(
                    image,
                    origin="lower",
                    extent=(*fx(layer.x_range), *fy(layer.y_range)),
                    aspect="auto",
                    cmap="viridis",
                    interpolation="nearest",
                )
            case GroupDensityLayer():
                ax.imshow(
                    _group_rgba(layer),
                    origin="lower",
                    extent=(*fx(layer.x_range), *fy(layer.y_range)),
                    aspect="auto",
                    interpolation="nearest",
                )
                for name, group_color in zip(layer.names, layer.colors(), strict=True):
                    ax.scatter([], [], s=16, color=group_color, label=name)
                legend = legend or bool(layer.names)
            case BoxLayer():
                _boxes(ax, layer, color)
                _ticks(ax.set_xticks, layer.labels)
            case MatrixLayer():
                finite = layer.values[np.isfinite(layer.values)]
                low, high = (float(finite.min()), float(finite.max())) if finite.size else (0, 1)
                if low == high:
                    low, high = low - 0.5, high + 0.5
                image = ax.imshow(
                    np.ma.masked_invalid(layer.values.astype(np.float64)),
                    origin="lower",
                    aspect="auto",
                    cmap="viridis",
                    vmin=low,
                    vmax=high,
                    interpolation="nearest",
                )
                fig.colorbar(image, ax=ax)
                _ticks(ax.set_xticks, layer.x_labels)
                _ticks(ax.set_yticks, layer.y_labels, rotate=False)
    _limits(ax, data, fx, fy)
    if x_time or y_time:
        from matplotlib import dates

        if x_time:
            locator = dates.AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(dates.ConciseDateFormatter(locator))
        if y_time:
            locator = dates.AutoDateLocator()
            ax.yaxis.set_major_locator(locator)
            ax.yaxis.set_major_formatter(dates.ConciseDateFormatter(locator))
    if legend:
        ax.legend(loc="upper right", fontsize="small")


def _limits(ax: Any, data: PlotData, fx: Callable[[Any], Any], fy: Callable[[Any], Any]) -> None:
    """The view the Plot dock fits to (`PlotView.fit`)."""
    layer = data.layers[0] if data.layers else None
    if isinstance(layer, CategoryLayer | BoxLayer):
        ax.set_xlim(-0.6, len(layer.labels) - 0.4)
    elif isinstance(layer, MatrixLayer):
        ax.set_xlim(-0.5, len(layer.x_labels) - 0.5)
        ax.set_ylim(-0.5, len(layer.y_labels) - 0.5)
        return
    elif data.x_bounds is not None:
        lo, hi = fx(np.asarray(data.x_bounds, dtype=float))
        pad = (hi - lo) * 0.02
        ax.set_xlim(lo - pad, hi + pad)
    if data.y_bounds is not None:
        lo, hi = fy(np.asarray(data.y_bounds, dtype=float))
        pad = (hi - lo) * 0.05
        ax.set_ylim(lo - pad, hi + pad)


def _ticks(set_ticks: Any, labels: Sequence[str], *, rotate: bool = True) -> None:
    """Label ticks (at most `MAX_TICK_LABELS`, long labels cut)."""
    step = max(1, -(-len(labels) // MAX_TICK_LABELS))
    positions = list(range(0, len(labels), step))
    texts = [_cut(labels[i]) for i in positions]
    if not rotate:  # the y axis: matplotlib's alignment (right of the label at the axis)
        set_ticks(positions, texts)
        return
    long = len(positions) > 8 or any(len(t) > 8 for t in texts)  # noqa: PLR2004
    set_ticks(positions, texts, rotation=45 if long else 0, ha="right" if long else "center")


def _cut(text: str) -> str:
    return text if len(text) <= LABEL_CHARS else text[: LABEL_CHARS - 1] + "…"


def _group_rgba(layer: GroupDensityLayer) -> np.ndarray:
    """Per cell the mix of its groups' colours, more opaque with more points (`PlotView`)."""
    from matplotlib.colors import to_rgb

    counts = layer.counts.astype(np.float64)  # (groups, rows, cols)
    total = counts.sum(axis=0)
    palette = np.array([to_rgb(c) for c in layer.colors()], dtype=np.float64).reshape(-1, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = np.tensordot(counts, palette, axes=(0, 0)) / total[..., None]
    level = np.log1p(total) / max(float(np.log1p(total.max())) if total.size else 0.0, 1e-9)
    rgba = np.zeros((*total.shape, 4), dtype=np.float64)
    rgba[..., :3] = np.nan_to_num(rgb).clip(0, 1)
    rgba[..., 3] = np.where(total > 0, (90 + 165 * level) / 255, 0)
    return rgba


def _boxes(ax: Any, layer: BoxLayer, color: str) -> None:
    drawn = [i for i in range(len(layer.labels)) if np.isfinite(layer.q1[i])]
    if not drawn:
        return
    stats = [
        {
            "med": layer.median[i],
            "q1": layer.q1[i],
            "q3": layer.q3[i],
            "whislo": layer.low[i],
            "whishi": layer.high[i],
            "fliers": layer.fliers[i],
        }
        for i in drawn
    ]
    ax.bxp(
        stats,
        positions=drawn,
        widths=0.6,
        patch_artist=True,
        boxprops={"facecolor": color, "alpha": 0.45, "edgecolor": color},
        medianprops={"color": "black"},
        flierprops={"markeredgecolor": color, "markersize": 4},
        manage_ticks=False,
    )
