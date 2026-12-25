"""Plot kinds, plot records and the data a renderer draws (Qt-free).

A plot is declarative, like a step: a `PlotRecord` (plot kind id + frozen `Params`, column
names carry the same UI hints as op params) on one node's frame. Its kind

- `prepare(params, source, view)` turns the frame into `PlotData`: small arrays sized by
  the view (pixels, bins), never by the rows (`reduce`); runs on a worker thread;
- `to_code(params, var)` gives the pandas / matplotlib code that draws the same plot from
  the script's variable `var`, so a plot is code like every step.

Renderers (the app's plot dock) only know `PlotData` and its layers, not the kinds: a new
kind (entry point group `datacook.plots`) needs no renderer change as long as it returns
the existing layer types.
"""

from dataclasses import dataclass, field
import re
import threading
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import pydantic
lazy import numpy as np

from datacook.i18n import LazyText
lazy from datacook.engine import frames
lazy from datacook.engine.plots import reduce


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from datacook.engine.frames import AxisKind, Frame
    from datacook.engine.registry import Registry


class PlotParams(pydantic.BaseModel):
    """Base for plot parameters: immutable, unknown keys rejected (like op `Params`).

    An empty string counts as "not set" (an empty column chooser): optional fields get
    None, required ones fail validation.
    """

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="before")
    @classmethod
    def _empty_is_unset(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: None if v == "" else v for k, v in data.items()}
        return data


@dataclass(frozen=True, slots=True)
class PlotRecord:
    """What a saved plot stores: the plot kind id plus its (immutable) params."""

    plot_id: str
    params: PlotParams

    def to_json(self) -> dict[str, Any]:
        return {"plot": self.plot_id, "params": self.params.model_dump(mode="json")}

    @classmethod
    def from_json(
        cls, data: Mapping[str, Any], registry: Registry[type[PlotKind]] | None = None
    ) -> PlotRecord:
        from datacook.engine.plots import default_plots

        kind = (registry if registry is not None else default_plots())[data["plot"]]
        return cls(kind.id, kind.Params.model_validate(data.get("params", {})))


@dataclass(frozen=True, slots=True)
class View:
    """What the renderer shows: its size in pixels and the visible data ranges.

    `None` ranges = everything (the first render, "zoom to fit").
    """

    width: int = 1000
    height: int = 600
    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None
    raw_points: int = 0
    """The renderer draws up to this many points of a line / scatter itself (a GPU
    backend): with at most that many rows the kinds hand over every row, unreduced
    (`PlotData.exact`). 0: always reduce to the pixels."""


# --- what renderers draw -----------------------------------------------------------------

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
"""Series colours of the renderers (matplotlib's tab10, so the exported code looks the same)."""

MUTED = "#999999"
"""The rest of a colour grouping ("other"; matplotlib `"0.6"` in the generated code)."""


@dataclass(frozen=True, slots=True)
class XYLayer:
    """Points of one series, connected (`"line"`) or not (`"markers"`)."""

    name: str
    x: np.ndarray
    y: np.ndarray
    style: Literal["line", "markers"] = "line"
    muted: bool = False
    """The rest of a colour grouping ("other"): drawn in grey, after the groups."""


@dataclass(frozen=True, slots=True)
class BinsLayer:
    """Bars over numeric bins (histogram): `edges` has one more entry than `heights`."""

    name: str
    edges: np.ndarray
    heights: np.ndarray


@dataclass(frozen=True, slots=True)
class CategoryLayer:
    """One bar per label (bar chart)."""

    name: str
    labels: tuple[str, ...]
    heights: np.ndarray


@dataclass(frozen=True, slots=True)
class DensityLayer:
    """Points per pixel cell (`counts[row, col]`, row 0 = lowest y), drawn as an image."""

    name: str
    counts: np.ndarray
    x_range: tuple[float, float]
    y_range: tuple[float, float]


@dataclass(frozen=True, slots=True)
class GroupDensityLayer:
    """Points per pixel cell and colour group: `counts[group, row, col]` (row 0 = lowest y).

    Drawn as one image, each cell in the mix of its groups' colours, brighter with more
    points. `other`: the last group is the rest ("other", grey).
    """

    names: tuple[str, ...]
    counts: np.ndarray
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    other: bool = False

    def colors(self) -> list[str]:
        """Colour per group: the palette in order, grey for the rest ("other")."""
        colors = [COLORS[i % len(COLORS)] for i in range(len(self.names))]
        if self.other and colors:
            colors[-1] = MUTED
        return colors


@dataclass(frozen=True, slots=True)
class BoxLayer:
    """One box per label (box plot): quartiles, whisker ends, outliers (`reduce.box_stats`).

    Arrays have one entry per label; `fliers[i]` are the outliers drawn for box i (at most
    `reduce.MAX_FLIERS`, the most extreme ones), `outliers[i]` how many there are.
    """

    labels: tuple[str, ...]
    q1: np.ndarray
    median: np.ndarray
    q3: np.ndarray
    low: np.ndarray
    high: np.ndarray
    fliers: tuple[np.ndarray, ...]
    outliers: np.ndarray
    counts: np.ndarray
    """Values per box (non-missing)."""


@dataclass(frozen=True, slots=True)
class MatrixLayer:
    """A table of values (pivot heatmap): `values[row, col]`, row 0 drawn at the bottom.

    NaN: no rows in that cell (drawn empty).
    """

    name: str
    x_labels: tuple[str, ...]
    y_labels: tuple[str, ...]
    values: np.ndarray


type Layer = (
    XYLayer | BinsLayer | CategoryLayer | DensityLayer | GroupDensityLayer | BoxLayer | MatrixLayer
)


@dataclass(frozen=True, slots=True)
class Groups:
    """Colour groups of a column (`PlotSource.groups`): the most frequent values first."""

    labels: tuple[str, ...]
    codes: np.ndarray
    """Per row: index into `labels`, -1 for the rest (other values, nulls); int16."""
    ranks: np.ndarray
    """Per label: its position when sorted like `groupby` sorts keys (heatmap axes)."""


@dataclass(frozen=True, slots=True)
class GroupRows:
    """Row numbers per colour group (`PlotSource.group_rows`), ascending."""

    members: tuple[np.ndarray, ...]
    """Per label of the `Groups`: its row numbers."""
    other: np.ndarray
    """Row numbers of the rest."""


@dataclass(frozen=True, slots=True)
class PlotData:
    layers: tuple[Layer, ...]
    x_label: str = ""
    y_label: str = ""
    x_kind: AxisKind = "number"
    """`"time"`: x values are seconds since the epoch (a date axis)."""
    y_kind: AxisKind = "number"
    """`"time"`: y values are seconds since the epoch (a date axis)."""
    x_bounds: tuple[float, float] | None = None
    """Full data range in x (zoom to fit, pan limits); None for category axes."""
    y_bounds: tuple[float, float] | None = None
    rows: int = 0
    """Rows of the frame."""
    note: str = ""
    """How the data was reduced, for a status line (e.g. "min / max per pixel")."""
    points: int = field(default=0)
    """Points / bars / cells handed to the renderer."""
    exact: bool = False
    """Every row is drawn as is (`View.raw_points`): a zoom needs no new prepare."""


# --- frame access ------------------------------------------------------------------------


_ROWS = "\0rows"
"""`PlotSource` cache key of the row numbers."""


class PlotSource:
    """A frame plus memoized plot columns (float64 arrays), shared by successive prepares.

    Zooming re-runs `prepare` on the same frame; the column conversion (a copy only for
    arrow columns with nulls, timestamps) and the sortedness check happen once. Thread-safe.

    `sweep()` at the start of a prepare drops what the previous prepare did not use, so
    clicking through columns keeps at most two plots' columns, not every column seen.
    """

    def __init__(self, frame: Frame) -> None:
        self.frame = frame
        self._lock = threading.Lock()
        self._values: dict[str, tuple[np.ndarray, AxisKind]] = {}
        self._sorted: dict[str, bool] = {}
        self._ranges: dict[str, tuple[float, float] | None] = {}
        self._groups: dict[str, Groups | GroupRows] = {}
        self._used: set[str] = set()

    @property
    def rows(self) -> int:
        return len(self.frame)

    def column_names(self) -> list[str]:
        return [str(c) for c in self.frame.columns]

    def values(self, column: str) -> tuple[np.ndarray, AxisKind]:
        with self._lock:
            self._used.add(column)
            if column not in self._values:
                self._values[column] = frames.plot_values(self.frame, column)
            return self._values[column]

    def row_numbers(self) -> np.ndarray:
        with self._lock:
            self._used.add(_ROWS)
            if _ROWS not in self._values:
                self._values[_ROWS] = (np.arange(self.rows, dtype=np.float64), "number")
            return self._values[_ROWS][0]

    def sweep(self) -> None:
        """Forget the columns not used since the last `sweep` (call before a prepare)."""
        with self._lock:
            for cache in (self._values, self._sorted, self._ranges, self._groups):
                for key in [k for k in cache if k not in self._used]:
                    del cache[key]
            self._used = set()

    def cached(self) -> list[str]:
        """Columns with memoized values (tests, inspection)."""
        with self._lock:
            return [k for k in self._values if k != _ROWS]

    def groups(self, column: str, top: int) -> Groups:
        """The `top` most frequent values of `column` as colour groups (memoized)."""
        key = f"\0groups\0{column}\0{top}"
        with self._lock:
            self._used.add(key)
            if key not in self._groups:
                labels, codes, ranks = frames.category_codes(self.frame, column, top)
                self._groups[key] = Groups(tuple(labels), codes, ranks)
            found = self._groups[key]
            assert isinstance(found, Groups)
            return found

    def group_rows(self, column: str, top: int) -> GroupRows:
        """The row numbers of each group of `groups(column, top)` (memoized).

        int32 when they fit: 10M rows take 40 MB for all groups together.
        """
        groups = self.groups(column, top)
        codes = groups.codes
        key = f"\0rows\0{column}\0{top}"
        with self._lock:
            self._used.add(key)
            if key not in self._groups:
                index = np.int32 if len(codes) < 2**31 else np.int64
                members = tuple(
                    np.flatnonzero(codes == k).astype(index) for k in range(len(groups.labels))
                )
                other = np.flatnonzero(codes < 0).astype(index)
                self._groups[key] = GroupRows(members, other)
            found = self._groups[key]
            assert isinstance(found, GroupRows)
            return found

    def is_sorted(self, column: str | None) -> bool:
        if column is None:
            return True
        values, _kind = self.values(column)
        with self._lock:
            if column not in self._sorted:
                self._sorted[column] = reduce.is_sorted(values)
            return self._sorted[column]

    def range(self, column: str) -> tuple[float, float] | None:
        values, _kind = self.values(column)
        with self._lock:
            if column not in self._ranges:
                self._ranges[column] = reduce.finite_range(values)
            return self._ranges[column]


# --- plot kinds --------------------------------------------------------------------------


class PlotKind:
    """Base class of plot kinds; subclasses set the metadata and the two classmethods."""

    id: ClassVar[str]
    title: ClassVar[LazyText]
    description: ClassVar[LazyText] = LazyText("")
    icon: ClassVar[str] = "mdi.chart-line"
    Params: ClassVar[type[PlotParams]] = PlotParams
    primary: ClassVar[str] = ""
    """The params field that follows the selected column (app: "use selected column")."""
    zoomable: ClassVar[bool] = False
    """True: `prepare` depends on `View` ranges (re-run on zoom / pan)."""
    imports: ClassVar[tuple[str, ...]] = ("import matplotlib.pyplot as plt",)

    @classmethod
    def prepare(cls, params: Any, source: PlotSource, view: View) -> PlotData:
        raise NotImplementedError

    @classmethod
    def to_code(cls, params: Any, var: str) -> str:
        """Statements drawing the plot from the frame variable `var` (matplotlib backend)."""
        raise NotImplementedError

    @classmethod
    def defaults(cls, columns: Sequence[tuple[str, str]], selected: str | None) -> dict[str, Any]:
        """Params for a new plot of this kind from `(name, dtype)` columns (may be partial)."""
        return {}

    @classmethod
    def accepts(cls, dtype: str) -> bool:
        """Can the `primary` field take a column of this dtype (app: follow the column)?"""
        return dtype_kind(dtype) != "other"

    @classmethod
    def record(cls, params: PlotParams | None = None, /, **kwargs: Any) -> PlotRecord:
        return PlotRecord(cls.id, params if params is not None else cls.Params(**kwargs))


# --- dtype classification (from summaries, without the frame) ----------------------------

_NUMERIC = re.compile(
    r"^(u?int\d*|float\d*|double|halffloat|decimal\d*|bool|boolean|Int\d+|UInt\d+|Float\d+)\b"
)
_TIME = re.compile(r"^(timestamp|date\d*|datetime64)")
_BOOL = re.compile(r"^bool(ean)?\b")


def dtype_kind(dtype: str) -> Literal["number", "time", "other"]:
    """Classify a dtype name from a `FrameSummary` (`"double[pyarrow]"`, `"datetime64[us]"`)."""
    if _TIME.match(dtype):
        return "time"
    if _NUMERIC.match(dtype):
        return "number"
    return "other"


def is_bool(dtype: str) -> bool:
    """`bool`, `boolean`, `bool[pyarrow]` (`dtype_kind` counts them as numbers)."""
    return _BOOL.match(dtype) is not None


def pick(
    columns: Sequence[tuple[str, str]],
    kind: Literal["number", "time", "other"],
    *,
    prefer: str | None = None,
    skip: Sequence[str] = (),
) -> str | None:
    """`prefer` if it has that kind, else the first column of that kind (not in `skip`)."""
    kinds = {name: dtype_kind(dtype) for name, dtype in columns}
    if prefer is not None and kinds.get(prefer) == kind:
        return prefer
    return next((n for n, k in kinds.items() if k == kind and n not in skip), None)
