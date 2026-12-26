"""The narrow engine interface to the dataframe library.

Everything outside `ops/` and `formats` that needs to look at a frame goes through these
functions, so the dataframe library can be swapped per op later.

Today the only backend is pandas 3 (copy-on-write, pyarrow-backed dtypes). An op declares
its backend (`Op.backend`); `ensure_backend()` is the conversion point when a second one
(polars) arrives.
"""

import contextlib
from dataclasses import dataclass
import functools
import os
import re
import time
from typing import TYPE_CHECKING, Any, Literal
lazy import concurrent.futures
lazy import math

lazy import numpy as np
lazy import pandas as pd
lazy import pyarrow as pa
lazy import pyarrow.compute as pc


if TYPE_CHECKING:
    from collections.abc import Sequence

type Frame = pd.DataFrame
type Backend = Literal["pandas"]
type ColumnKind = Literal["text", "datetime"]
type DtypeKind = Literal["number", "bool", "text", "datetime", "timedelta", "category", "other"]
"""What a column holds, from its dtype name (`kind_of_dtype`); ops declare the kinds their
column params take (`Op.column_kinds`)."""

_DTYPE_KINDS: tuple[tuple[DtypeKind, re.Pattern[str]], ...] = (
    ("bool", re.compile(r"^bool(ean)?\b")),
    (
        "number",
        re.compile(r"^(u?int\d*|float\d*|double|halffloat|decimal\d*|Int\d+|UInt\d+|Float\d+)\b"),
    ),
    ("datetime", re.compile(r"^(timestamp|date\d*|datetime64)")),
    ("timedelta", re.compile(r"^(duration|timedelta64)")),
    ("text", re.compile(r"^(large_string|string_view|string|str)\b")),
    ("category", re.compile(r"^(category|dictionary<)")),
)


def kind_of_dtype(dtype: str) -> DtypeKind:
    """The kind of a dtype name from a `FrameSummary` (`"double[pyarrow]"`, `"str"`, …)."""
    return next((kind for kind, pattern in _DTYPE_KINDS if pattern.match(dtype)), "other")


@dataclass(frozen=True, slots=True)
class Column:
    name: str
    dtype: str
    category_dtype: str | None = None
    """The dtype of a categorical column's categories."""

    @property
    def value_kind(self) -> DtypeKind:
        """The kind of the values: of a categorical column the kind of its categories."""
        return kind_of_dtype(self.category_dtype or self.dtype)


@dataclass(frozen=True, slots=True)
class FrameSummary:
    """What views need without holding a frame: shape, schema, memory."""

    n_rows: int
    columns: tuple[Column, ...]
    nbytes: int

    @property
    def n_columns(self) -> int:
        return len(self.columns)


def is_frame(obj: Any) -> bool:
    return isinstance(obj, pd.DataFrame)


def ensure_backend(frame: Frame, backend: Backend) -> Frame:
    """Convert `frame` to the frame type of `backend` (identity while pandas is the only one)."""
    if backend != "pandas":
        msg = f"Unsupported backend {backend!r}"
        raise ValueError(msg)
    return frame


def to_arrow_dtypes(frame: Frame) -> Frame:
    """Convert numpy / object columns to pyarrow-backed dtypes (no-op for arrow columns)."""
    if all(isinstance(dt, pd.ArrowDtype) for dt in frame.dtypes):
        return frame
    return frame.convert_dtypes(dtype_backend="pyarrow")


def _category_dtype(dtype: Any) -> str | None:
    if isinstance(dtype, pd.CategoricalDtype):
        return None if dtype.categories is None else str(dtype.categories.dtype)
    if isinstance(dtype, pd.ArrowDtype) and pa.types.is_dictionary(dtype.pyarrow_dtype):
        return str(dtype.pyarrow_dtype.value_type)
    return None


def summary(frame: Frame, buffers_: dict[int, int] | None = None) -> FrameSummary:
    """Shape, schema and size; pass `buffers(frame)` if already measured."""
    cols = tuple(
        Column(str(name), str(dtype), _category_dtype(dtype))
        for name, dtype in frame.dtypes.items()
    )
    size = nbytes(frame) if buffers_ is None else int(sum(buffers_.values()))
    return FrameSummary(n_rows=len(frame), columns=cols, nbytes=size)


def window(
    frame: Frame,
    start: int,
    stop: int,
    columns: Sequence[str] | None = None,
) -> Frame:
    """Rows `start:stop` (and optionally a column subset); a view under copy-on-write."""
    part = frame.iloc[start:stop]
    return part if columns is None else part[list(columns)]


def compact(frame: Frame) -> Frame:
    """Copy a sliced frame's backing Arrow / NumPy buffers so large parent buffers can be freed."""
    if frame.shape[1] == 0 or len(frame) == 0:
        return frame.copy(deep=True)

    index = frame.index if isinstance(frame.index, pd.RangeIndex) else frame.index.copy(deep=True)
    idx: pa.Array[Any] | None = None
    cols: list[pd.Series] = []
    for i in range(frame.shape[1]):
        col = frame.iloc[:, i]
        arr = col.array
        pa_arr = getattr(arr, "_pa_array", None)
        if pa_arr is not None:
            if idx is None:
                idx = pa.array(range(len(frame)), type=pa.int64())
            taken = pa.chunked_array([pc.take(pa_arr, idx)], type=pa_arr.type)
            rebuilt = type(arr)(taken)
            cols.append(pd.Series(rebuilt, dtype=col.dtype, index=index, name=col.name))
        else:
            cols.append(col.copy(deep=True).set_axis(index))
    result = pd.concat(cols, axis=1)
    result.columns = frame.columns
    return result


PARALLEL_MIN_ROWS = 100_000
"""Row selections on frames with at least this many rows run column by column in threads."""


@functools.cache
def _row_pool() -> concurrent.futures.ThreadPoolExecutor:
    workers = min(8, os.cpu_count() or 1)
    return concurrent.futures.ThreadPoolExecutor(workers, thread_name_prefix="datacook-rows")


def _parallel(frame: Frame) -> bool:
    return len(frame) >= PARALLEL_MIN_ROWS and frame.shape[1] > 1 and (os.cpu_count() or 1) > 1


def _from_columns(frame: Frame, arrays: Sequence[Any], index: pd.Index) -> Frame:
    result = pd.DataFrame(dict(enumerate(arrays)), index=index, copy=False)
    result.columns = frame.columns
    return result.__finalize__(frame)


def take_rows(frame: Frame, indexer: Any) -> Frame:
    """`frame.take(indexer)` (row positions), large frames one column per thread.

    pandas takes column after column on one thread; Arrow's `take` releases the GIL, so
    the columns of a large frame are taken in parallel (sort: the dominant cost).
    """
    if not _parallel(frame):
        return frame.take(indexer)
    positions = np.asarray(indexer, dtype=np.intp)
    columns = [frame.iloc[:, i].array for i in range(frame.shape[1])]
    arrays = list(_row_pool().map(lambda arr: arr.take(positions), columns))
    return _from_columns(frame, arrays, frame.index.take(positions))


def take_few(frame: Frame, positions: Any) -> Frame:
    """`frame.take(positions)` (non-negative) for a few rows, e.g. a preview head.

    Arrow's `take` on a chunked column concatenates all its chunks first (about 45 ms per
    column at 10M rows, however few rows are taken); here a column takes from the chunks
    that hold the rows only.
    """
    positions = np.asarray(positions, dtype=np.intp)
    if not any(_chunked(frame.iloc[:, i].array) for i in range(frame.shape[1])):
        return frame.take(positions)
    index = frame.index.take(positions)
    columns = []
    for i in range(frame.shape[1]):
        col = frame.iloc[:, i]
        taken = _take_few(col.array, positions)
        columns.append(pd.Series(taken, index=index, dtype=col.dtype, name=i, copy=False))
    result = pd.concat(columns, axis=1)
    result.columns = frame.columns
    return result.__finalize__(frame)


def _chunked(arr: Any) -> bool:
    pa_array = getattr(arr, "_pa_array", None)
    return pa_array is not None and pa_array.num_chunks > 1


def _take_few(arr: Any, positions: np.ndarray) -> Any:
    if not _chunked(arr) or not len(positions):
        return arr.take(positions)
    bounds = np.cumsum([0, *(len(c) for c in arr._pa_array.chunks)])
    chunk_of = np.searchsorted(bounds, positions, "right") - 1
    order = np.argsort(chunk_of, kind="stable")
    grouped, groups = positions[order], chunk_of[order]
    pieces = []
    for chunk in np.unique(groups):
        start, stop = bounds[chunk], bounds[chunk + 1]
        pieces.append(arr[start:stop].take(grouped[groups == chunk] - start))
    combined = type(arr)._concat_same_type(pieces)
    return combined.take(np.argsort(order))  # back to the order of `positions`


def _row_mask(frame: Frame, mask: Any) -> np.ndarray | None:
    """`mask` as a NumPy bool array if it is a boolean Series on the frame's own index."""
    if not (
        isinstance(mask, pd.Series)
        and pd.api.types.is_bool_dtype(mask.dtype)
        and mask.index.equals(frame.index)
    ):
        return None
    return pd.api.indexers.check_array_indexer(frame.index, mask.array)


def mask_rows(frame: Frame, mask: Any) -> Frame | None:
    """`frame.loc[mask]` for a boolean Series on the frame's own index, else None.

    Same rules as pandas (missing values in a nullable mask count as False); large frames
    are filtered one column per thread. None: not such a mask (the caller falls back to
    pandas, which aligns / raises).
    """
    keep = _row_mask(frame, mask)
    if keep is None:
        return None
    if not _parallel(frame):
        return frame.loc[mask]
    columns = [frame.iloc[:, i].array for i in range(frame.shape[1])]
    arrays = list(_row_pool().map(lambda arr: arr[keep], columns))
    return _from_columns(frame, arrays, frame.index[keep])


def mask_head(frame: Frame, mask: Any, n: int) -> Frame | None:
    """The first `n` rows of `mask_rows(frame, mask)`, taking only those rows; else None."""
    keep = _row_mask(frame, mask)
    if keep is None:
        return None
    return take_few(frame, np.flatnonzero(keep)[: max(n, 0)])


def column_kind(column: pd.Series) -> ColumnKind | None:
    """The kind of an Arrow-backed string / timestamp column with nulls as missing values.

    Element-wise ops on these give results whose dtype does not depend on the data (a
    NumPy `datetime64` column's `.dt.year` is float with NaT, int without). None: other.
    """
    dtype = column.dtype
    if isinstance(dtype, pd.StringDtype):
        return "text" if dtype.storage == "pyarrow" and dtype.na_value is pd.NA else None
    if not isinstance(dtype, pd.ArrowDtype):
        return None
    pa_type = dtype.pyarrow_dtype
    if pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type):
        return "text"
    return "datetime" if pa.types.is_timestamp(pa_type) else None


def _arrow_values(column: pd.Series) -> Any:
    """The column as an Arrow array with pandas' missing values as nulls; None if unsure."""
    compute: Any = pc  # Arrow's kernels are generated at import: no type stubs
    arr = column.array
    pa_array = getattr(arr, "_pa_array", None)  # ArrowExtensionArray, ArrowStringArray
    if pa_array is not None:
        if pa.types.is_floating(pa_array.type) and compute.any(compute.is_nan(pa_array)).as_py():
            return None  # NaN (a value here) vs null: leave the ordering to pandas
        return pa_array
    if isinstance(arr, pd.arrays.NumpyExtensionArray) and column.dtype.kind in "iufbmM":
        return pa.array(arr.to_numpy(), from_pandas=True)  # NaN / NaT -> null, as pandas
    return None


def top_k_candidates(
    column: pd.Series, n: int, *, ascending: bool, na_position: Literal["first", "last"]
) -> np.ndarray | None:
    """Positions of the rows that can be among the first `n` when sorting by `column`.

    The rows whose value is not past the `n`-th one in sort order (ties at the boundary
    included), plus the missing values if they sort first. Exact for a stable sort of a
    frame whose first key is `column`: every row of the first `n` is in the set. O(rows)
    (Arrow's `select_k`). None: no saving (most rows are candidates) or a column type this
    does not handle.
    """
    compute: Any = pc  # Arrow's kernels are generated at import: no type stubs
    values = _arrow_values(column)
    if values is None or n <= 0:
        return None
    try:
        nulls = values.null_count
        valid = len(values) - nulls
        if na_position == "first" and nulls >= n:
            mask = compute.is_null(values)
        else:
            k = n - nulls if na_position == "first" else n
            if k > valid:
                return None
            order = "ascending" if ascending else "descending"
            picked = values.take(compute.select_k_unstable(values, k=k, sort_keys=[("", order)]))
            bound = compute.max(picked) if ascending else compute.min(picked)
            mask = (compute.less_equal if ascending else compute.greater_equal)(values, bound)
            mask = compute.fill_null(mask, na_position == "first")
    except pa.ArrowException:
        return None
    positions = np.flatnonzero(mask.to_numpy(zero_copy_only=False))
    return positions if len(positions) <= len(values) // 2 else None


def nbytes(frame: Frame) -> int:
    """Size of the frame's data (strings counted deep)."""
    return int(sum(buffers(frame).values()))


def _collect_arrow_buffers(arr: Any, result: dict[int, int]) -> None:
    if hasattr(arr, "chunks"):
        for chunk in arr.chunks:
            _collect_arrow_buffers(chunk, result)
        return
    for buf in arr.buffers():
        if buf is not None:
            result[buf.address] = buf.size
    dictionary = getattr(arr, "dictionary", None)
    if dictionary is not None:
        _collect_arrow_buffers(dictionary, result)
    arr_type = getattr(arr, "type", None)
    if arr_type is not None and hasattr(arr_type, "num_fields") and hasattr(arr, "field"):
        for field_idx in range(arr_type.num_fields):
            _collect_arrow_buffers(arr.field(field_idx), result)
    elif hasattr(arr, "values") and not isinstance(arr, dict):
        values = arr.values
        if hasattr(values, "buffers"):
            _collect_arrow_buffers(values, result)


def buffers(frame: Frame) -> dict[int, int]:
    """Memory buffers of a frame, `{key: nbytes}`.

    Frames that share data (copy-on-write: rename, column subset, ...) return the same keys
    for the shared buffers, so a cache can count shared memory once.
    """
    result: dict[int, int] = {}
    for i in range(frame.shape[1]):
        col = frame.iloc[:, i]
        arr = col.array
        pa_array = getattr(arr, "_pa_array", None)  # ArrowExtensionArray, ArrowStringArray
        if pa_array is not None:
            _collect_arrow_buffers(pa_array, result)
            continue
        if isinstance(arr, pd.Categorical):
            result[-(i + 1) - (id(frame) << 16)] = int(col.memory_usage(index=False, deep=True))
            continue
        np_arr = getattr(arr, "_ndarray", None)
        if np_arr is not None and np_arr.size:
            base = np_arr
            while getattr(base, "base", None) is not None and hasattr(
                base.base, "__array_interface__"
            ):
                base = base.base
            address = base.__array_interface__["data"][0]
            deep = np_arr.dtype == object
            size = int(col.memory_usage(index=False, deep=True)) if deep else base.nbytes
            result[address] = max(result.get(address, 0), size)
            continue
        # masked arrays, empty columns: no stable address, count as unshared
        result[-(i + 1) - (id(frame) << 16)] = int(col.memory_usage(index=False, deep=True))
    return result


def _pieces(obj: Any) -> list[Any]:
    """The parts of a frame (or Series) that own its memory: index, column arrays, chunks.

    Each column array comes after its Arrow chunks, so popping from the end frees the
    array's wrapper first (cheap: the chunks are still referenced) and then one chunk at a
    time. Anything else has no pieces.
    """
    mgr = getattr(obj, "_mgr", None)
    arrays = getattr(mgr, "arrays", None)
    if arrays is None:
        return []
    pieces: list[Any] = [getattr(obj, "index", None)]
    for arr in arrays:
        pa_array = getattr(arr, "_pa_array", None)  # ArrowExtensionArray, ArrowStringArray
        chunks = getattr(pa_array, "chunks", None)
        if chunks is not None:
            pieces.extend(chunks)
        pieces.append(arr)
    return pieces


def free_in_pieces(objects: list[Any]) -> None:
    """Free `objects` (frames whose last references the caller hands over) piece by piece.

    Dropping a frame's last reference frees all of it in one C deallocation (columns, Arrow
    chunks, a `munmap` per buffer: ~0.15 s per GiB) that never hands the GIL to another
    thread; a GUI thread that wants the GIL meanwhile waits for all of it. Here each frame
    goes first (its pieces are still referenced, so that is cheap), then its index, column
    arrays and Arrow chunks one at a time, with a GIL switch point after each. Empties the
    list; shared buffers (copy-on-write) stay alive as long as another frame uses them.
    """
    while objects:
        pieces = _pieces(objects[-1])
        objects.pop()
        while pieces:
            pieces.pop()
            time.sleep(0)  # hand the GIL to a waiting thread before the next piece


# --- plotting ----------------------------------------------------------------------------

type AxisKind = Literal["number", "time"]

_TIME_UNITS = {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}


def plot_values(frame: Frame, column: str) -> tuple[np.ndarray, AxisKind]:
    """A column as float64 values for plotting (NaN for nulls) plus its axis kind.

    Numbers and booleans as they are; dates and timestamps as seconds since the epoch
    (UTC for time zone aware columns), axis kind `"time"`. Arrow columns without nulls are
    not copied. Other columns (text, categories) raise `TypeError`.
    """
    series = frame[column]
    dtype = series.dtype
    pa_array = getattr(series.array, "_pa_array", None)
    if pa_array is not None:
        typ = pa_array.type
        if pa.types.is_date(typ) or pa.types.is_timestamp(typ):
            if pa.types.is_date(typ):
                pa_array = pc.cast(pa_array, pa.timestamp("s"))
            unit = pa_array.type.unit
            ints = pc.cast(pa_array, pa.int64()).to_numpy()  # nulls -> NaN (float64)
            return np.asarray(ints, dtype=np.float64) / _TIME_UNITS[unit], "time"
        if pa.types.is_integer(typ) or pa.types.is_floating(typ) or pa.types.is_boolean(typ):
            return series.to_numpy(dtype=np.float64, na_value=np.nan), "number"
        if pa.types.is_decimal(typ):
            return series.to_numpy(dtype=np.float64, na_value=np.nan), "number"
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        if getattr(dtype, "tz", None) is not None:
            series = series.dt.tz_convert(None)
        stamps = series.to_numpy()  # its own unit: datetime64[ns] overflows outside 1677-2262
        unit, _count = np.datetime_data(stamps.dtype)
        values = stamps.view(np.int64).astype(np.float64) / _TIME_UNITS[unit]
        values[np.isnat(stamps)] = np.nan
        return values, "time"
    elif pd.api.types.is_bool_dtype(dtype) or (
        pd.api.types.is_numeric_dtype(dtype) and not isinstance(dtype, pd.CategoricalDtype)
    ):
        return series.to_numpy(dtype=np.float64, na_value=np.nan), "number"
    msg = f"column {column!r} ({dtype}) is not numeric or date / time"
    raise TypeError(msg)


def category_values(
    frame: Frame,
    by: str,
    column: str | None,
    agg: str,
    top: int,
    order: Literal["value", "label"],
) -> tuple[list[str], np.ndarray]:
    """Bar chart data: `df[by].value_counts()` (column None) or `groupby(by)[column].agg`.

    The `top` largest values, then (`order="label"`) sorted by label; the same pandas calls
    as the generated plot code (`engine.plots.kinds.BarPlot.to_code`).
    """
    if column is None:
        result = frame[by].value_counts()
    else:
        grouped = frame.groupby(by, observed=True)[column]
        result = getattr(grouped, agg)().sort_values(ascending=False)
    result = result.head(top)
    if order == "label":
        result = result.sort_index()
    labels = [str(v) for v in result.index]
    return labels, result.to_numpy(dtype=np.float64, na_value=np.nan)


def category_codes(frame: Frame, column: str, top: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Groups of a column: the `top` most frequent values, a code per row, sort ranks.

    The values are `df[column].value_counts().index[:top]` (the same call as the generated
    plot code); `codes[i]` is the position of row i's value among them, -1 for any other
    value and for nulls (`~df[column].isin(top)` in the code). Codes are int16.
    `ranks[k]`: the position of value k when sorted like `groupby` sorts its keys.
    """
    series = frame[column]
    values = series.value_counts().index[:top]
    codes: np.ndarray | None = None
    pa_array = getattr(series.array, "_pa_array", None)
    if pa_array is not None:  # arrow hash lookup: ~10x faster than Index.get_indexer
        try:
            value_set = pa.array(list(values), type=pa_array.type)
            found = pc.index_in(pa_array, value_set=value_set)  # ty: ignore[missing-attribute]
            codes = pc.fill_null(found, -1).to_numpy()
        except pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError:
            codes = None
    if codes is None:
        codes = pd.Index(values).get_indexer(series)
    # groupby's own key order (`Index.argsort` raises on mixed types such as str and int,
    # `groupby` sorts them: numbers first); only the heatmap uses the ranks
    # (an arrow dictionary column, e.g. a Categorical read from Parquet: groupby keeps the
    # dictionary's other values as NaN rows even with observed=True)
    positions = pd.Series(np.arange(len(values)), index=values)
    first = positions.groupby(level=0, sort=True, observed=True).first().dropna()
    order = first.to_numpy(dtype=np.int64)
    ranks = np.empty(len(values), dtype=np.int32)
    ranks[order] = np.arange(len(values))
    return [str(v) for v in values], np.asarray(codes, dtype=np.int16), ranks


def cell_aggregate(
    frame: Frame, column: str | None, cells: np.ndarray, size: int, agg: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per cell `0 .. size - 1`: (value, rows); the value is NaN for a cell without rows.

    The value is the rows (`column` None) or `<agg>` of `column`. `cells[i]` is row i's
    cell, -1 for rows left out. Aggregates are pandas' own (`Series.groupby(cells)
    .<agg>()`, grouped by integer cell ids, so fast for any key type), with its rules:
    `sum` of all-null values is 0, `count` counts non-null values.
    """
    keep = cells >= 0
    rows = np.bincount(cells + 1, minlength=size + 1)[1:]  # -1 -> bin 0, no masked copy
    if column is None:
        out = rows.astype(np.float64)
    else:
        values = frame[column][keep]
        grouped = pd.Series(values.array).groupby(cells[keep], sort=False)
        result = getattr(grouped, agg)()
        out = np.full(size, np.nan)
        out[result.index.to_numpy()] = result.to_numpy(dtype=np.float64, na_value=np.nan)
    out[rows == 0] = np.nan
    return out, rows


# --- cells (the data view's cell menu) ---------------------------------------------------


def cell(frame: Frame, row: int, column: int) -> Any:
    """The value at row / column positions: a pandas / Python scalar (missing: NA / NaN / NaT)."""
    return frame.iat[row, column]


def cells(frame: Frame, rows: Sequence[int], column: int) -> list[Any]:
    """The values of one column at row positions (only those rows are read)."""
    return frame.iloc[:, column].take(np.asarray(rows, dtype=np.intp)).tolist()


def is_missing(value: Any) -> bool:
    """Whether a cell value (`cell()`) is a missing value as pandas sees it (also NaN).

    See `cell_missing()` for a cell of an Arrow column (NaN is a value there).
    """
    try:
        return bool(pd.isna(value))
    except TypeError, ValueError:  # list-like values: not one missing value
        return False


def cell_missing(frame: Frame, column: int, value: Any) -> bool:
    """Whether `value` from the column at `column` is missing.

    Arrow columns: only a null (NaN is a value there, `ops/missing.py`); else `is_missing()`.
    """
    if isinstance(frame.dtypes.iloc[column], pd.ArrowDtype):
        return value is None or value is pd.NA
    return is_missing(value)


def known_null_count(frame: Frame, column: int) -> int | None:
    """Missing values in the column at `column` if known without a scan, else None.

    Arrow arrays keep the count per chunk; NumPy / pandas columns would need a full pass.
    """
    pa_array = getattr(frame.iloc[:, column].array, "_pa_array", None)
    return None if pa_array is None else int(pa_array.null_count)


def column_label(frame: Frame, column: int) -> str | None:
    """The name of the column at `column` if ops can name it: a string used once, else None."""
    columns = frame.columns
    if isinstance(columns, pd.MultiIndex):
        return None
    label = columns[column]
    if not isinstance(label, str):
        return None
    return label if isinstance(columns.get_loc(label), int) else None


def dtype_name(frame: Frame, column: int) -> str:
    """The dtype name of the column at `column` (`kind_of_dtype` reads it)."""
    return str(frame.dtypes.iloc[column])


# --- text for agents (bounded) ----------------------------------------------------------


def plain(value: Any) -> Any:
    """A JSON-friendly scalar: Python numbers / bool / str, None for missing values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else str(value)  # JSON has no inf
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _cell(value: Any, width: int) -> str:
    value = plain(value)
    text = "" if value is None else repr(value) if isinstance(value, float) else str(value)
    text = text.replace("\n", "\\n").replace("|", "\\|")
    return text if len(text) <= width else text[: width - 1] + "…"


def text_table(frame: Frame, *, width: int = 40, index: bool | None = None) -> str:
    """The rows of a small frame as a pipe table (header line first; empty cell = missing).

    `index`: show the index as the first column (None: only if it is not 0, 1, 2, ...).
    Cells longer than `width` are cut.
    """
    if index is None:
        index = not isinstance(frame.index, pd.RangeIndex)
    header = [str(c) for c in frame.columns]
    columns = [frame.iloc[:, i].tolist() for i in range(frame.shape[1])]
    lines = []
    if index:
        header.insert(0, "(index)")
        columns.insert(0, list(frame.index))
    lines.append(" | ".join(_cell(h, width) for h in header))
    lines.extend(" | ".join(_cell(col[r], width) for col in columns) for r in range(len(frame)))
    return "\n".join(lines)


def _round(value: float) -> float:
    return round(value, 6) if math.isfinite(value) else value


PROFILE_ROWS = 1_000_000
"""`profile` computes on a random sample of this many rows of a longer frame."""


def profile(
    frame: Frame, columns: Sequence[str], max_rows: int | None = None
) -> tuple[dict[str, dict[str, Any]], int | None]:
    """`column_profile` of `columns`; returns the profiles and the sample size (None: all).

    A frame longer than `max_rows` is profiled on a random sample of that many rows (seed
    0): counting distinct and most common values of 10M rows took 12.5-14.5 s for nine
    columns, 1M rows about 2 s. Exact on every row (cheap): missing, min, max, true. Of the
    sample: mean, std, and "distinct_in_sample" / "top_in_sample" (renamed so nobody takes
    them for the whole column's).
    """
    max_rows = PROFILE_ROWS if max_rows is None else max_rows
    sample = frame
    if len(frame) > max_rows:
        rng = np.random.default_rng(0)
        positions = np.sort(rng.choice(len(frame), size=max_rows, replace=False))
        sample = take_rows(frame, positions)
    result = {c: column_profile(sample, c) for c in columns}
    if sample is frame:
        return result, None
    for c in columns:
        series = frame[c]
        if isinstance(series, pd.DataFrame):  # duplicate column names
            series = series.iloc[:, 0]
        stats = result[c]
        stats["missing"] = int(series.isna().sum())
        for key in ("distinct", "top"):
            if key in stats:
                stats[f"{key}_in_sample"] = stats.pop(key)
        if "min" in stats and stats["min"] is not None:
            stats["min"], stats["max"] = plain(series.min()), plain(series.max())
        if "true" in stats:
            stats["true"] = int(series.dropna().astype(bool).sum())
    return result, max_rows


def float_mean(frame: Frame, position: int) -> float | None:
    """The mean of a numeric column as a float (Arrow rounds that of a decimal column)."""
    mean = frame.iloc[:, position].astype("double[pyarrow]").mean()
    return None if pd.isna(mean) else float(mean)


def column_profile(frame: Frame, column: str, top: int = 5) -> dict[str, Any]:
    """Short statistics of one column: missing / distinct values, range or most common."""
    series = frame[column]
    if isinstance(series, pd.DataFrame):  # duplicate column names
        series = series.iloc[:, 0]
    kind = kind_of_dtype(str(series.dtype))
    result: dict[str, Any] = {"missing": int(series.isna().sum())}
    with contextlib.suppress(TypeError):  # unhashable values (lists, dicts)
        result["distinct"] = int(series.nunique(dropna=True))
    valid = series.dropna()
    if not len(valid):
        return result
    if kind == "number":
        numbers = valid.astype("float64")
        result |= {
            "min": plain(valid.min()),
            "max": plain(valid.max()),
            "mean": plain(_round(float(numbers.mean()))),
            "std": plain(_round(float(numbers.std()))) if len(numbers) > 1 else None,
        }
    elif kind == "bool":
        result["true"] = int(valid.astype(bool).sum())
    elif kind in ("datetime", "timedelta"):
        result |= {"min": plain(valid.min()), "max": plain(valid.max())}
    else:
        try:
            counts = valid.value_counts().head(top)
        except TypeError:
            return result
        result["top"] = {_cell(k, 40): int(v) for k, v in counts.items()}
    return result
