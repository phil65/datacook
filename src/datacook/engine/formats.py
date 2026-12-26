"""Format registry: file extension -> reader op / writer, with Params model and extra.

Readers are source ops (`datacook.ops`, `n_inputs = 0`, with `extensions`), so a file read
is an ordinary root node and appears in the generated code. Writers (`datacook.writers`)
export a node: its frame (CSV, JSON, Parquet, Feather, Excel) or the session (script,
project, marimo / Jupyter notebook).
"""

from dataclasses import dataclass
import functools
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast
lazy import importlib.util
lazy import pathlib
lazy import re
lazy import secrets

from pydantic import Field, JsonValue, field_validator, model_validator
lazy import numpy as np
lazy import pandas as pd
lazy from pandas.io import common

from datacook.engine.ops import Params as BaseParams, sources
from datacook.engine.ops.base import MORE_OPTIONS
from datacook.engine.registry import WRITERS_GROUP, Registry
from datacook.i18n import N_, LazyText, _
lazy from datacook.engine import files, notebooks, project
lazy from datacook.engine.ops import default_ops


if TYPE_CHECKING:
    from collections.abc import Mapping

    from datacook.engine.frames import Frame
    from datacook.engine.ops import Op
    from datacook.engine.session import Session


COMPRESSION_EXTENSIONS = frozenset({".gz", ".bz2", ".xz", ".zst", ".zip"})

type ParquetCompression = Literal["snappy", "gzip", "brotli", "lz4", "zstd"] | None
type FeatherCompression = Literal["lz4", "zstd", "uncompressed"] | None
type JsonDateFormat = Literal["iso", "epoch"]

_WRITE_CSV_SEPARATORS: list[JsonValue] = [
    [",", N_("Comma (,)")],
    [";", N_("Semicolon (;)")],
    ["\t", N_("Tab (\\t)")],
    ["|", N_("Pipe (|)")],
    [" ", N_("Space")],
]

_WRITE_QUOTING_PRESETS: list[JsonValue] = [
    [None, N_("Minimal (standard)")],
    [1, N_("All fields quoted")],
    [2, N_("Non-numeric fields quoted")],
    [3, N_("None (escape only)")],
]

_WRITE_JSON_ORIENTS: dict[str, JsonValue] = {
    "records": N_("Records (list of objects)"),
    "columns": N_("Columns (object of columns)"),
    "index": N_("Index (object of rows)"),
    "split": N_("Split (columns / index / data)"),
    "values": N_("Values (2D array)"),
    "table": N_("Table schema"),
}

_JSON_DATE_FORMATS: dict[str, JsonValue] = {
    "iso": N_("ISO 8601"),
    "epoch": N_("Epoch timestamp"),
}

_PARQUET_COMPRESSIONS: list[JsonValue] = [
    ["snappy", "Snappy"],
    ["zstd", "Zstandard"],
    ["gzip", "Gzip"],
    ["brotli", "Brotli"],
    ["lz4", "LZ4"],
    [None, N_("Uncompressed")],
]

_FEATHER_COMPRESSIONS: list[JsonValue] = [
    [None, N_("Default (LZ4)")],
    ["lz4", "LZ4"],
    ["zstd", "Zstandard"],
    ["uncompressed", N_("Uncompressed")],
]


class Writer:
    id: ClassVar[str]
    title: ClassVar[LazyText]
    extensions: ClassVar[tuple[str, ...]]
    Params: ClassVar[type[BaseParams]]
    requires: ClassVar[tuple[str, ...]] = ()
    extra: ClassVar[str | None] = None
    supports_file_compression: ClassVar[bool] = False
    by_extension: ClassVar[bool] = True
    """False: `writer_for` does not pick it by extension (another writer owns `.py`)."""

    @classmethod
    def write(cls, session: Session, node_id: str, path: str | pathlib.Path, params: Any) -> None:
        raise NotImplementedError

    @classmethod
    def options_for(cls, path: str | pathlib.Path, options: Mapping[str, Any]) -> dict[str, Any]:
        """`options` plus those the extension of `path` stands for (`.tsv`: tabs)."""
        return dict(options)

    @classmethod
    def available(cls) -> bool:
        return all(importlib.util.find_spec(mod) is not None for mod in cls.requires)


class _FrameWriter(Writer):
    method: ClassVar[str]

    @classmethod
    def write(cls, session: Session, node_id: str, path: str | pathlib.Path, params: Any) -> None:
        frame = session.materialize(node_id)
        with files.replacing(path) as target:
            getattr(frame, cls.method)(target, **params.model_dump())


class WriteCsv(_FrameWriter):
    id = "csv"
    title = _("CSV file")
    extensions = (".csv", ".tsv", ".txt")
    method = "to_csv"
    supports_file_compression = True

    @classmethod
    def options_for(cls, path: str | pathlib.Path, options: Mapping[str, Any]) -> dict[str, Any]:
        return {"sep": "\t", **options} if _data_suffix(path) == ".tsv" else dict(options)

    class Params(BaseParams):
        sep: str = Field(
            ",",
            title=N_("Separator"),
            min_length=1,
            max_length=1,
            json_schema_extra={"choices": _WRITE_CSV_SEPARATORS, "editable": True},
        )
        decimal: str = Field(
            ".",
            title=N_("Decimal separator"),
            min_length=1,
            max_length=1,
            json_schema_extra={"choices": sources._CSV_DECIMALS, "editable": True},
        )
        header: bool = Field(True, title=N_("Write header"))
        index: bool = Field(False, title=N_("Write index"))
        encoding: str | None = Field(
            None,
            title=N_("Encoding"),
            json_schema_extra={"choices": sources._CSV_ENCODINGS, "editable": True},
        )
        # --- advanced options ----------------------------------------------------------
        na_rep: str = Field(
            "",
            title=N_("Missing value representation"),
            description=N_("Text written for missing values (empty by default)."),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        compression: sources.CompressionMode = Field(
            "infer",
            title=N_("Compression"),
            description=N_("Compression codec (Auto infers from the file extension)."),
            json_schema_extra={"choices": sources._COMPRESSION_PRESETS, "section": MORE_OPTIONS},
        )
        quotechar: str = Field(
            '"',
            title=N_("Quote character"),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": sources._CSV_QUOTES,
                "editable": True,
                "section": MORE_OPTIONS,
            },
        )
        quoting: sources.QuotingMode | None = Field(
            None,
            title=N_("Quoting mode"),
            json_schema_extra={"choices": _WRITE_QUOTING_PRESETS, "section": MORE_OPTIONS},
        )
        doublequote: bool = Field(
            True,
            title=N_("Doubled quotes"),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        escapechar: str | None = Field(
            None,
            title=N_("Escape character"),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": sources._ESCAPE_CHARS,
                "editable": True,
                "section": MORE_OPTIONS,
            },
        )
        date_format: str | None = Field(
            None,
            title=N_("Date format"),
            description=N_("strftime format for date/time columns (e.g. %Y-%m-%d)."),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        float_format: str | None = Field(
            None,
            title=N_("Float format"),
            description=N_("Format string for floating-point numbers (e.g. %.4f)."),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        lineterminator: str | None = Field(
            None,
            title=N_("Line terminator"),
            json_schema_extra={
                "choices": sources._LINE_TERMINATORS,
                "editable": True,
                "section": MORE_OPTIONS,
            },
        )

        @field_validator(
            "encoding", "escapechar", "date_format", "float_format", "lineterminator", mode="before"
        )
        @classmethod
        def _clean_empty_str(cls, value: Any) -> Any:
            return sources._empty_str_to_none(value)


class WriteJson(_FrameWriter):
    id = "json"
    title = _("JSON file")
    extensions = (".json", ".jsonl", ".ndjson")
    method = "to_json"
    supports_file_compression = True

    @classmethod
    def options_for(cls, path: str | pathlib.Path, options: Mapping[str, Any]) -> dict[str, Any]:
        """JSON lines for their extensions, unless other options rule them out."""
        lines = _data_suffix(path) in (".jsonl", ".ndjson")
        if not lines or options.get("orient", "records") != "records" or options.get("indent"):
            return dict(options)
        return {"lines": True, **options}

    class Params(BaseParams):
        orient: sources.JsonOrient = Field(
            "records",
            title=N_("Layout"),
            json_schema_extra={"mapping": _WRITE_JSON_ORIENTS},
        )
        lines: bool = Field(
            False,
            title=N_("JSON lines"),
            description=N_("Write one JSON object per line (JSONL / NDJSON)."),
        )
        indent: int | None = Field(
            None,
            title=N_("Indentation"),
            description=N_("Spaces per indentation level (leave compact for JSON lines)."),
            ge=1,
            json_schema_extra={"none_text": N_("Compact")},
        )
        # --- advanced options ----------------------------------------------------------
        date_format: JsonDateFormat = Field(
            "iso",
            title=N_("Date format"),
            json_schema_extra={"mapping": _JSON_DATE_FORMATS, "section": MORE_OPTIONS},
        )
        date_unit: sources.DateUnit | None = Field(
            None,
            title=N_("Timestamp unit"),
            description=N_(
                "Auto: milliseconds, or finer if ISO 8601 times would lose digits otherwise."
            ),
            json_schema_extra={"choices": sources._DATE_UNITS, "section": MORE_OPTIONS},
        )
        double_precision: int | None = Field(
            None,
            title=N_("Float decimal places"),
            description=N_("Empty: as many as each number needs to be read back unchanged."),
            ge=0,
            le=15,
            json_schema_extra={"section": MORE_OPTIONS},
        )
        force_ascii: bool = Field(
            False,
            title=N_("Escape non-ASCII"),
            description=N_("Encode non-ASCII characters as \\uXXXX escape sequences."),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        index: bool | None = Field(
            None,
            title=N_("Write index"),
            json_schema_extra={"choices": sources._OPTIONAL_BOOL_PRESETS, "section": MORE_OPTIONS},
        )
        compression: sources.CompressionMode = Field(
            "infer",
            title=N_("Compression"),
            description=N_("Compression codec (Auto infers from the file extension)."),
            json_schema_extra={"choices": sources._COMPRESSION_PRESETS, "section": MORE_OPTIONS},
        )

        @field_validator("indent", mode="before")
        @classmethod
        def _clean_zero_indent(cls, value: Any) -> Any:
            return sources._zero_to_none(value)

        @model_validator(mode="after")
        def _check_lines_rules(self) -> WriteJson.Params:
            if self.lines and self.orient != "records":
                msg = "JSON lines requires layout 'records'"
                raise ValueError(msg)
            if self.lines and self.indent is not None:
                msg = "JSON lines cannot be combined with indentation"
                raise ValueError(msg)
            return self

    @classmethod
    def write(cls, session: Session, node_id: str, path: str | pathlib.Path, params: Any) -> None:
        frame = session.materialize(node_id)
        options = params.model_dump()
        if params.date_unit is None:
            iso = params.date_format == "iso"
            options["date_unit"] = _finest_unit(frame) if iso else "ms"
        with files.replacing(path) as target:
            if params.double_precision is not None:
                frame.to_json(target, **options)
                return
            text = _exact_json(frame, options)
            compression = options["compression"]
            with common.get_handle(target, "w", compression=compression) as handles:
                handles.handle.write(text)


def _finest_unit(frame: Frame) -> sources.DateUnit:
    """The coarsest unit from milliseconds on that keeps all date / time values."""
    result: sources.DateUnit = "ms"
    columns = [frame.iloc[:, i] for i in range(frame.shape[1])]
    for column in (*columns, frame.index.to_series()):
        if not str(column.dtype).startswith(("datetime64", "timestamp")):
            continue
        times = column.dropna().dt
        if (times.nanosecond != 0).any():
            return "ns"
        if (times.microsecond.to_numpy() % 1000).any():
            result = "us"
    return result


def _is_nested(dtype: Any) -> bool:
    """Whether the values may be lists or objects (with numbers in them)."""
    if isinstance(dtype, pd.ArrowDtype):
        return dtype.pyarrow_dtype.num_fields > 0
    return pd.api.types.is_object_dtype(dtype)


_SHORT_LIMIT = 1e5
"""Below, 64-bit floats have more than 10 decimal places."""


def _short_decimals(numbers: np.ndarray) -> bool:
    """Whether pandas' 10 decimal places are exact and show no noise (`45.670000000000002`)."""
    numbers = numbers[np.isfinite(numbers)]
    return bool(((np.abs(numbers) < _SHORT_LIMIT) & (np.round(numbers, 10) == numbers)).all())


def _exact_json(frame: Frame, options: dict[str, Any]) -> str:
    """`frame.to_json(...)` with the shortest text of each float that gives the same float.

    pandas writes a fixed number of decimal places: small numbers lose digits or become 0.
    If that matters, the float columns go through it as texts with a mark, and the mark and
    the quotes are cut from the result.
    """
    options = {**options, "compression": None, "double_precision": 10}
    floats: dict[int, np.ndarray] = {}
    for i, dtype in enumerate(frame.dtypes):
        if pd.api.types.is_float_dtype(dtype):
            kind = getattr(dtype, "numpy_dtype", dtype)
            floats[i] = frame.iloc[:, i].to_numpy(dtype=kind, na_value=float("nan"))
    if not any(map(_is_nested, frame.dtypes)) and all(map(_short_decimals, floats.values())):
        return cast("str", frame.to_json(None, **options))
    options["double_precision"] = 15  # numbers inside lists and objects
    mark = f"float-{secrets.token_hex(8)}:"
    columns = [frame.iloc[:, i] for i in range(frame.shape[1])]
    for i, numbers in floats.items():
        # float32: the shortest text of the 32 bits (0.1), not of the same 64-bit number
        values = numbers.tolist() if numbers.dtype == np.float64 else numbers.astype(str)
        finite = np.isfinite(numbers).tolist()
        texts = [f"{mark}{v}" if ok else None for v, ok in zip(values, finite)]
        columns[i] = pd.Series(texts, index=frame.index, dtype=object)
    marked = pd.concat(columns, axis=1)
    marked.columns = frame.columns
    text = cast("str", marked.to_json(None, **options))
    if options["orient"] == "table":  # its schema names the types: those of the numbers
        head, _sep, _rows = cast("str", frame.iloc[:0].to_json(None, **options)).rpartition(
            '"data":'
        )
        own, _sep, _rows = cast("str", marked.iloc[:0].to_json(None, **options)).rpartition(
            '"data":'
        )
        text = head + text.removeprefix(own)
    return re.sub(f'"{mark}([^"]*)"', r"\1", text)


def _bins_as_text(frame: Frame) -> Frame:
    """`frame` with the intervals of "Bin values" as text categories (`(1.0, 3.5]`), in order.

    Arrow files cannot hold interval categories: Parquet fails, and Feather writes a file that
    pandas and pyarrow cannot open.
    """
    out = frame.copy(deep=False)
    for i, dtype in enumerate(frame.dtypes):
        if isinstance(dtype, pd.CategoricalDtype) and isinstance(
            dtype.categories.dtype, pd.IntervalDtype
        ):
            out.isetitem(i, frame.iloc[:, i].cat.rename_categories(str))
    return out


class WriteParquet(_FrameWriter):
    id = "parquet"
    title = _("Parquet file")
    extensions = (".parquet", ".pq")
    method = "to_parquet"

    class Params(BaseParams):
        compression: ParquetCompression = Field(
            "snappy",
            title=N_("Compression"),
            json_schema_extra={"choices": _PARQUET_COMPRESSIONS},
        )
        index: bool | None = Field(
            None,
            title=N_("Write index"),
            json_schema_extra={"choices": sources._OPTIONAL_BOOL_PRESETS},
        )
        engine: sources.ParquetEngine | None = Field(
            None,
            title=N_("Engine"),
            json_schema_extra={"choices": sources._PARQUET_ENGINES, "section": MORE_OPTIONS},
        )
        partition_cols: list[str] | None = Field(
            None,
            title=N_("Partition columns"),
            description=N_("Write a partitioned dataset split by these columns."),
            json_schema_extra={
                "placeholder": "year, month",
                "empty_as_none": True,
                "section": MORE_OPTIONS,
            },
        )

        @field_validator("partition_cols", mode="before")
        @classmethod
        def _clean_empty_list(cls, value: Any) -> Any:
            return sources._empty_list_to_none(value)

    @classmethod
    def write(cls, session: Session, node_id: str, path: str | pathlib.Path, params: Any) -> None:
        frame = _bins_as_text(session.materialize(node_id))
        kwargs = params.model_dump()
        if kwargs.get("engine") is None:
            kwargs.pop("engine", None)
        if params.partition_cols:  # a folder of files
            frame.to_parquet(path, **kwargs)
            return
        with files.replacing(path) as target:
            frame.to_parquet(target, **kwargs)


class WriteFeather(_FrameWriter):
    id = "feather"
    title = _("Feather / Arrow IPC file")
    extensions = (".feather", ".arrow", ".ipc")
    method = "to_feather"

    class Params(BaseParams):
        compression: FeatherCompression = Field(
            None,
            title=N_("Compression"),
            json_schema_extra={"choices": _FEATHER_COMPRESSIONS},
        )

    @classmethod
    def write(cls, session: Session, node_id: str, path: str | pathlib.Path, params: Any) -> None:
        frame = _bins_as_text(session.materialize(node_id))
        kwargs = {k: v for k, v in params.model_dump().items() if v is not None}
        with files.replacing(path) as target:
            frame.to_feather(target, **kwargs)


class WriteExcel(_FrameWriter):
    id = "excel"
    title = _("Excel file")
    extensions = (".xlsx",)
    method = "to_excel"
    requires = ("openpyxl",)
    extra = "excel"

    class Params(BaseParams):
        sheet_name: str = Field("Sheet1", title=N_("Sheet"))
        header: bool = Field(True, title=N_("Write header"))
        index: bool = Field(False, title=N_("Write index"))
        # --- advanced options ----------------------------------------------------------
        na_rep: str = Field(
            "",
            title=N_("Missing value representation"),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        float_format: str | None = Field(
            None,
            title=N_("Float format"),
            description=N_("Format string for floating-point numbers (e.g. %.4f)."),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        startrow: int = Field(
            0,
            title=N_("Start row"),
            ge=0,
            json_schema_extra={"section": MORE_OPTIONS},
        )
        startcol: int = Field(
            0,
            title=N_("Start column"),
            ge=0,
            json_schema_extra={"section": MORE_OPTIONS},
        )
        merge_cells: bool = Field(
            True,
            title=N_("Merge header cells"),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        inf_rep: str = Field(
            "inf",
            title=N_("Infinity representation"),
            json_schema_extra={"section": MORE_OPTIONS},
        )
        autofilter: bool = Field(
            False,
            title=N_("Add AutoFilter"),
            description=N_("Enable Excel filter dropdowns on the header row."),
            json_schema_extra={"section": MORE_OPTIONS},
        )

        @field_validator("float_format", mode="before")
        @classmethod
        def _clean_empty_str(cls, value: Any) -> Any:
            return sources._empty_str_to_none(value)


class WriteScript(Writer):
    """The generated Python script for the node (or the whole tree)."""

    id = "script"
    title = _("Python script")
    extensions = (".py",)

    class Params(BaseParams):
        whole_tree: bool = Field(False, title=N_("Whole tree"))
        plots: bool = Field(
            True,
            title=N_("Include plots"),
            description=N_("The steps' saved plots as matplotlib code (needs matplotlib)."),
        )

    @classmethod
    def write(cls, session: Session, node_id: str, path: str | pathlib.Path, params: Any) -> None:
        code = session.code(None if params.whole_tree else [node_id], plots=params.plots)
        files.write_text(path, code)


class NotebookWriter(Writer):
    """The steps as a notebook (`engine.notebooks`): the whole tree or the path to the node."""

    class Params(BaseParams):
        whole_tree: bool = Field(True, title=N_("Whole tree"))

    @classmethod
    def render(cls, cells: list[notebooks.Cell]) -> str:
        raise NotImplementedError

    @classmethod
    def text(cls, session: Session, node_ids: list[str] | None) -> str:
        nodes = {node.id: node for node in session.nodes()}
        return cls.render(notebooks.cells(nodes, session.registry, node_ids))

    @classmethod
    def write(cls, session: Session, node_id: str, path: str | pathlib.Path, params: Any) -> None:
        text = cls.text(session, None if params.whole_tree else [node_id])
        files.write_text(path, text)


class WriteMarimo(NotebookWriter):
    """A marimo notebook (`.py`; chosen explicitly: `.py` alone means a script)."""

    id = "marimo"
    title = _("marimo notebook")
    extensions = (".py",)
    by_extension = False

    @classmethod
    def render(cls, cells: list[notebooks.Cell]) -> str:
        return notebooks.to_marimo(cells)


class WriteJupyter(NotebookWriter):
    """A Jupyter notebook (`.ipynb`)."""

    id = "ipynb"
    title = _("Jupyter notebook")
    extensions = (".ipynb",)

    @classmethod
    def render(cls, cells: list[notebooks.Cell]) -> str:
        return notebooks.to_ipynb(cells)


class WriteProject(Writer):
    """The whole session as a project file."""

    id = "project"
    title = _("DataCook project")
    extensions = (".datacook",)

    class Params(BaseParams):
        pass

    @classmethod
    def write(cls, session: Session, node_id: str, path: str | pathlib.Path, params: Any) -> None:
        project.save(session, path)


@functools.cache
def default_writers() -> Registry[type[Writer]]:
    return Registry[type[Writer]](WRITERS_GROUP)


@dataclass(frozen=True, slots=True)
class Format:
    """One entry of the format registry (a reader and/or a writer for some extensions)."""

    id: str
    title: str
    extensions: tuple[str, ...]
    reader: type[Op] | None
    writer: type[Writer] | None

    @property
    def extra(self) -> str | None:
        for part in (self.reader, self.writer):
            if part is not None and part.extra:
                return part.extra
        return None

    def available(self) -> bool:
        return all(x.available() for x in (self.reader, self.writer) if x is not None)


def _compound_base_suffix(path: pathlib.Path) -> str | None:
    """For compressed files like `sales.csv.gz`, return `".csv"`, else `None`."""
    suffixes = [s.lower() for s in path.suffixes]
    if len(suffixes) >= 2 and suffixes[-1] in COMPRESSION_EXTENSIONS:  # noqa: PLR2004
        return suffixes[-2]
    return None


def _data_suffix(path: str | pathlib.Path) -> str:
    """The extension that names the format: `".tsv"` for `x.TSV` and `x.tsv.gz`."""
    path = pathlib.Path(path)
    return _compound_base_suffix(path) or path.suffix.lower()


class FormatRegistry:
    def __init__(
        self,
        ops: Registry[type[Op]] | None = None,
        writers: Registry[type[Writer]] | None = None,
    ) -> None:
        self.ops = ops if ops is not None else default_ops()
        self.writers = writers if writers is not None else default_writers()

    def readers(self) -> list[type[Op]]:
        return [op for op in self.ops if op.n_inputs == 0 and getattr(op, "format_id", "")]

    def formats(self) -> list[Format]:
        result: dict[str, Format] = {}
        for op in self.readers():
            fid = getattr(op, "format_id", "")
            exts = getattr(op, "extensions", ())
            result[fid] = Format(fid, str(op.title), exts, op, None)
        for writer in self.writers:
            current = result.get(writer.id)
            if current is None:
                result[writer.id] = Format(
                    writer.id, str(writer.title), writer.extensions, None, writer
                )
            else:
                exts = tuple(dict.fromkeys((*current.extensions, *writer.extensions)))
                result[writer.id] = Format(current.id, current.title, exts, current.reader, writer)
        return list(result.values())

    def reader_for(self, path: str | pathlib.Path) -> type[Op]:
        file_path = pathlib.Path(path)
        suffix = file_path.suffix.lower()
        for op in self.readers():
            if suffix in getattr(op, "extensions", ()):
                return op
        if (base := _compound_base_suffix(file_path)) is not None:
            for op in self.readers():
                if base in getattr(op, "extensions", ()) and getattr(
                    op, "supports_file_compression", False
                ):
                    return op
        msg = f"no reader for {suffix!r} files"
        raise KeyError(msg)

    def writer_for(self, path: str | pathlib.Path) -> type[Writer]:
        file_path = pathlib.Path(path)
        suffix = file_path.suffix.lower()
        for writer in self.writers:
            if suffix in writer.extensions and writer.by_extension:
                return writer
        if (base := _compound_base_suffix(file_path)) is not None:
            for writer in self.writers:
                if base in writer.extensions and writer.supports_file_compression:
                    return writer
        msg = f"no writer for {suffix!r} files"
        raise KeyError(msg)

    def read(self, session: Session, path: str | pathlib.Path, **options: Any):
        """Add a reader node for `path` (reader chosen by extension)."""
        op = self.reader_for(path)
        return session.add(op.record(path=str(path), **options))

    def write(
        self,
        session: Session,
        node_id: str,
        path: str | pathlib.Path,
        **options: Any,
    ) -> None:
        writer = self.writer_for(path)
        params = writer.Params(**writer.options_for(path, options))
        writer.write(session, node_id, path, params)
