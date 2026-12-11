"""Data reduction for plots: what a widget gets is bounded by its pixels, not by the rows.

Pure numpy, no frame library, no Qt. Each function takes float64 arrays (NaN = missing)
and returns arrays whose size depends on the view (pixel columns, bins), so a 10M-row
column costs one vectorised pass here and the renderer only ever sees a few thousand
points. Numbers for 10M rows on the reference machine: `docs/design/visualization.md`.

- `minmax_line`: line plots with sorted x. Per pixel column the first, min, max and last
  point (M4-style), so the drawn line is the same as with all points at that width.
- `stride`: line plots with unsorted x (row order matters, no pixel buckets): every k-th row.
- `density`: scatter plots with more points than `max_points`: counts per pixel cell
  (datashader-style), drawn as an image.
- `histogram`: counts per bin with equal-width bins (`np.histogram` edges).
"""

from dataclasses import dataclass
import warnings

import numpy as np


@dataclass(frozen=True, slots=True)
class Reduced:
    """Points to draw plus how they were made from the source rows."""

    x: np.ndarray
    y: np.ndarray
    source_rows: int
    """Rows that fell into the view (before the reduction)."""
    method: str = ""
    """`""` (all points), `"minmax"` or `"stride"`."""


def finite_range(values: np.ndarray) -> tuple[float, float] | None:
    """(min, max) ignoring NaN; None for no finite value."""
    if values.size == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN
        lo, hi = np.nanmin(values), np.nanmax(values)
    if not (np.isfinite(lo) and np.isfinite(hi)):  # all NaN, or +-inf
        mask = np.isfinite(values)
        if not mask.any():
            return None
        lo, hi = values[mask].min(), values[mask].max()
    return float(lo), float(hi)


def is_sorted(values: np.ndarray) -> bool:
    """Non-decreasing and without NaN (the precondition of `minmax_line`)."""
    if values.size < 2:  # noqa: PLR2004
        return not np.isnan(values).any()
    return bool(np.all(values[1:] >= values[:-1]))  # NaN compares False


def visible_slice(x: np.ndarray, x_range: tuple[float, float] | None) -> slice:
    """Rows of a sorted `x` inside `x_range`, plus one row on each side (line continuity)."""
    if x_range is None:
        return slice(0, len(x))
    start = max(int(np.searchsorted(x, x_range[0], side="left")) - 1, 0)
    stop = min(int(np.searchsorted(x, x_range[1], side="right")) + 1, len(x))
    return slice(start, stop)


def minmax_line(
    x: np.ndarray,
    y: np.ndarray,
    buckets: int,
    x_range: tuple[float, float] | None = None,
) -> Reduced:
    """Sorted `x`: at most 4 points per pixel column (first, min, max, last).

    The min / max points are placed at the bucket centre; first and last keep their own x,
    so the segments between buckets are exact. Fewer rows than `4 * buckets`: all of them.
    """
    part = visible_slice(x, x_range)
    xs, ys = x[part], y[part]
    n = len(xs)
    if n <= 4 * buckets:
        return Reduced(xs, ys, n)
    lo, hi = x_range if x_range is not None else (float(xs[0]), float(xs[-1]))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, buckets + 1)
    starts = np.searchsorted(xs, edges[:-1], side="left")
    starts[0] = 0  # the row left of the view goes to the first bucket
    stops = np.append(starts[1:], n)
    keep = stops > starts
    starts, stops = starts[keep], stops[keep]
    centres = ((edges[:-1] + edges[1:]) / 2)[keep]
    with np.errstate(invalid="ignore"):
        mins = np.fmin.reduceat(ys, starts)
        maxs = np.fmax.reduceat(ys, starts)
    out_x = np.empty(len(starts) * 4)
    out_y = np.empty_like(out_x)
    out_x[0::4], out_y[0::4] = xs[starts], ys[starts]
    out_x[1::4], out_y[1::4] = centres, mins
    out_x[2::4], out_y[2::4] = centres, maxs
    out_x[3::4], out_y[3::4] = xs[stops - 1], ys[stops - 1]
    return Reduced(out_x, out_y, n, "minmax")


def stride(x: np.ndarray, y: np.ndarray, max_points: int) -> Reduced:
    """Every k-th row so that at most `max_points` remain (row order kept)."""
    n = len(x)
    if n <= max_points:
        return Reduced(x, y, n)
    step = -(-n // max_points)
    return Reduced(x[::step], y[::step], n, "stride")


@dataclass(frozen=True, slots=True)
class Grid:
    """Counts per cell; `counts[row, col]`, row 0 = lowest y."""

    counts: np.ndarray
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    source_rows: int
    """Points inside the ranges."""


def in_range(
    x: np.ndarray, y: np.ndarray, x_range: tuple[float, float], y_range: tuple[float, float]
) -> np.ndarray:
    """Boolean mask of the points inside both ranges (NaN is outside)."""
    return (x >= x_range[0]) & (x <= x_range[1]) & (y >= y_range[0]) & (y <= y_range[1])


def density(
    x: np.ndarray,
    y: np.ndarray,
    width: int,
    height: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> Grid:
    """Points per cell of a `width` x `height` grid over the ranges (one `bincount`)."""
    mask = in_range(x, y, x_range, y_range)
    xs, ys = x[mask], y[mask]
    x_span = (x_range[1] - x_range[0]) or 1.0
    y_span = (y_range[1] - y_range[0]) or 1.0
    ix = np.minimum(((xs - x_range[0]) * (width / x_span)).astype(np.intp), width - 1)
    iy = np.minimum(((ys - y_range[0]) * (height / y_span)).astype(np.intp), height - 1)
    counts = np.bincount(iy * width + ix, minlength=width * height).reshape(height, width)
    return Grid(counts, x_range, y_range, int(mask.sum()))


def histogram(values: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """(edges, counts) with `bins` equal-width bins over the finite values.

    The edges are `np.histogram`'s (what `Series.plot.hist(bins=...)` draws); the counting
    is a `bincount` of the bin indices (faster than `np.histogram` on millions of values).
    Values on an inner edge go to the right bin, the maximum to the last one.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.linspace(0.0, 1.0, bins + 1), np.zeros(bins, dtype=np.int64)
    lo, hi = float(finite.min()), float(finite.max())
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.linspace(lo, hi, bins + 1)
    index = ((finite - lo) * (bins / (hi - lo))).astype(np.intp)
    np.minimum(index, bins - 1, out=index)
    # float rounding at the edges: move values to the bin np.histogram puts them in
    index -= finite < edges[index]
    index += (finite >= edges[index + 1]) & (index < bins - 1)
    return edges, np.bincount(index, minlength=bins)
