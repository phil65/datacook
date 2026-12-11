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
- `group_density`: the same per colour group (one `bincount` per chunk over group x cell).
- `histogram`: counts per equal-width bin (`np.histogram` with the finite range).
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

    The min / max points are placed in the middle of the bucket's rows (so x stays
    sorted); first and last keep their own x, so the segments between buckets are exact.
    Only rows inside the view are bucketed: the row left and the row right of a zoomed
    view are drawn as they are (the line leaves the view). Rows at x = +-inf (the ends of a
    sorted column) are left out. Fewer rows than `4 * buckets`: all of them.
    """
    part = visible_slice(x, x_range)
    if part.stop - part.start <= 4 * buckets:
        return Reduced(x[part], y[part], part.stop - part.start)
    if x_range is None:  # the finite rows (+-inf can only sit at the ends), no neighbours
        start = int(np.searchsorted(x, -np.inf, side="right"))
        stop = int(np.searchsorted(x, np.inf, side="left"))
        before = after = slice(0, 0)
    else:
        start = int(np.searchsorted(x, x_range[0], side="left"))
        stop = int(np.searchsorted(x, x_range[1], side="right"))
        before, after = slice(part.start, start), slice(stop, part.stop)  # <= 1 row each
    xs, ys = x[start:stop], y[start:stop]
    n = len(xs)
    if n == 0:
        return Reduced(
            np.concatenate([x[before], x[after]]), np.concatenate([y[before], y[after]]), 0
        )
    lo, hi = x_range if x_range is not None else (float(xs[0]), float(xs[-1]))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, buckets + 1)
    starts = np.searchsorted(xs, edges[:-1], side="left")
    stops = np.append(starts[1:], n)
    keep = stops > starts
    starts, stops = starts[keep], stops[keep]
    middles = (xs[starts] + xs[stops - 1]) / 2
    with np.errstate(invalid="ignore"):
        mins = np.fmin.reduceat(ys, starts)
        maxs = np.fmax.reduceat(ys, starts)
    out_x = np.empty(len(starts) * 4)
    out_y = np.empty_like(out_x)
    out_x[0::4], out_y[0::4] = xs[starts], ys[starts]
    out_x[1::4], out_y[1::4] = middles, mins
    out_x[2::4], out_y[2::4] = middles, maxs
    out_x[3::4], out_y[3::4] = xs[stops - 1], ys[stops - 1]
    out_x = np.concatenate([x[before], out_x, x[after]])
    out_y = np.concatenate([y[before], out_y, y[after]])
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


CHUNK = 1 << 18
"""Rows per pass of `density` / `count_in_range`: temporaries stay a few MB for any size."""


def in_range(
    x: np.ndarray, y: np.ndarray, x_range: tuple[float, float], y_range: tuple[float, float]
) -> np.ndarray:
    """Boolean mask of the points inside both ranges (NaN is outside)."""
    return (x >= x_range[0]) & (x <= x_range[1]) & (y >= y_range[0]) & (y <= y_range[1])


def count_in_range(
    x: np.ndarray, y: np.ndarray, x_range: tuple[float, float], y_range: tuple[float, float]
) -> int:
    """Number of points inside both ranges (`in_range(...).sum()` in chunks)."""
    return sum(
        int(np.count_nonzero(in_range(x[i : i + CHUNK], y[i : i + CHUNK], x_range, y_range)))
        for i in range(0, len(x), CHUNK)
    )


def density(
    x: np.ndarray,
    y: np.ndarray,
    width: int,
    height: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> Grid:
    """Points per cell of a `width` x `height` grid over the ranges (`bincount` per chunk)."""
    x_scale = width / ((x_range[1] - x_range[0]) or 1.0)
    y_scale = height / ((y_range[1] - y_range[0]) or 1.0)
    counts = np.zeros(width * height, dtype=np.int64)
    for i in range(0, len(x), CHUNK):
        xc, yc = x[i : i + CHUNK], y[i : i + CHUNK]
        mask = in_range(xc, yc, x_range, y_range)
        xs, ys = xc[mask], yc[mask]
        ix = np.minimum(((xs - x_range[0]) * x_scale).astype(np.intp), width - 1)
        iy = np.minimum(((ys - y_range[0]) * y_scale).astype(np.intp), height - 1)
        counts += np.bincount(iy * width + ix, minlength=width * height)
    return Grid(counts.reshape(height, width), x_range, y_range, int(counts.sum()))


GROUP_CHUNK = 1 << 21
"""Rows per pass of `group_density`: its `bincount` covers groups x cells (several MB),
so bigger chunks than `CHUNK` keep the per-chunk allocation from dominating."""


def group_density(
    x: np.ndarray,
    y: np.ndarray,
    codes: np.ndarray,
    groups: int,
    width: int,
    height: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> np.ndarray:
    """Points per cell and group: `counts[group, row, col]`, int32.

    `codes` (int) are the rows' groups in `0 .. groups - 1`; a negative code counts as
    group `groups` (the rest), so the result has `groups + 1` layers.
    """
    x_scale = width / ((x_range[1] - x_range[0]) or 1.0)
    y_scale = height / ((y_range[1] - y_range[0]) or 1.0)
    cells = width * height
    size = (groups + 1) * cells
    counts = np.zeros(size, dtype=np.int32)
    for i in range(0, len(x), GROUP_CHUNK):
        xc, yc = x[i : i + GROUP_CHUNK], y[i : i + GROUP_CHUNK]
        mask = in_range(xc, yc, x_range, y_range)
        xs, ys = xc[mask], yc[mask]
        group = codes[i : i + GROUP_CHUNK][mask].astype(np.intp)
        group[group < 0] = groups
        ix = np.minimum(((xs - x_range[0]) * x_scale).astype(np.intp), width - 1)
        iy = np.minimum(((ys - y_range[0]) * y_scale).astype(np.intp), height - 1)
        counts += np.bincount(group * cells + iy * width + ix, minlength=size).astype(np.int32)
    return counts.reshape(groups + 1, height, width)


def histogram(values: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """(edges, counts) with `bins` equal-width bins over the finite values.

    The same bins as `Series.plot.hist(bins=...)` (`np.histogram` of the non-missing
    values); NaN and +-inf are not counted. The range comes from one min / max pass, so
    `np.histogram` takes its fast equal-width path without copying out the NaN.
    """
    bounds = finite_range(values)
    if bounds is None:
        return np.linspace(0.0, 1.0, bins + 1), np.zeros(bins, dtype=np.int64)
    lo, hi = bounds
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    with np.errstate(invalid="ignore"):  # NaN compares outside the range: not counted
        counts, edges = np.histogram(values, bins=bins, range=(lo, hi))
    return edges, counts
