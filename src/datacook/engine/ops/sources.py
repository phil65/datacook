"""Source ops (no inputs): file readers, clipboard, SQLite, inline data.

Readers default to pyarrow-backed dtypes (`dtype_backend="pyarrow"`): arrow strings and
nullable numbers use about half the memory of numpy object columns.
"""

import contextlib
from dataclasses import dataclass
import functools
from typing import TYPE_CHECKING, Any, ClassVar, Literal
lazy import ast
lazy import io
lazy import itertools
lazy import json
lazy import math
lazy import pathlib
lazy import sqlite3
lazy import textwrap

from pydantic import Field, JsonValue, field_validator, model_validator
lazy import pandas as pd
lazy from pandas.io import common
lazy import pyarrow as pa
lazy from pyarrow import feather
lazy import pyarrow.parquet as pq
lazy import vega_datasets

from datacook.engine import categories
from datacook.engine.ops import base, series
from datacook.i18n import N_, _
lazy from datacook.engine import frames, probe


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from datacook.engine.frames import Frame


type DtypeBackend = Literal["pyarrow", "numpy_nullable"]
type BadLinesMode = Literal["error", "warn", "skip"]
type CompressionMode = Literal["infer", "gzip", "bz2", "zip", "xz", "zstd"] | None
type EncodingErrors = Literal["strict", "replace", "ignore", "backslashreplace"]
type QuotingMode = Literal[0, 1, 2, 3]
type CsvEngine = Literal["c", "python", "pyarrow"]
type FloatPrecision = Literal["high", "legacy", "round_trip"]
type JsonOrient = Literal["split", "records", "index", "columns", "values", "table"]
type JsonEngine = Literal["ujson", "pyarrow"]
type DateUnit = Literal["s", "ms", "us", "ns"]
type ExcelEngine = Literal["openpyxl", "calamine", "xlrd", "pyxlsb", "odf"]
type ParquetEngine = Literal["pyarrow", "fastparquet"]

DTYPE_BACKEND_HINTS: dict[str, JsonValue] = {
    "mapping": {
        "pyarrow": N_("PyArrow (recommended)"),
        "numpy_nullable": N_("NumPy (nullable)"),
    },
}

_CSV_SEPARATORS: list[JsonValue] = [
    [",", N_("Comma (,)")],
    [";", N_("Semicolon (;)")],
    ["\t", N_("Tab (\\t)")],
    ["|", N_("Pipe (|)")],
    [" ", N_("Space")],
    [r"\s+", N_("Whitespace (\\s+)")],
    [None, N_("Auto-detect")],
]

_CLIPBOARD_SEPARATORS: list[JsonValue] = [
    [r"\s+", N_("Whitespace (\\s+)")],
    ["\t", N_("Tab (\\t)")],
    [",", N_("Comma (,)")],
    [";", N_("Semicolon (;)")],
    ["|", N_("Pipe (|)")],
]

_CSV_DECIMALS: list[JsonValue] = [
    [".", N_("Point (.)")],
    [",", N_("Comma (,)")],
]

_CSV_THOUSANDS: list[JsonValue] = [
    [None, N_("None")],
    [",", N_("Comma (,)")],
    [".", N_("Point (.)")],
    [" ", N_("Space")],
    ["_", N_("Underscore (_)")],
]

_CSV_ENCODINGS: list[JsonValue] = [
    [None, N_("Auto (UTF-8)")],
    ["utf-8", "UTF-8"],
    ["utf-8-sig", N_("UTF-8 with BOM")],
    ["cp1252", "Windows-1252 (cp1252)"],
    ["iso-8859-1", "Latin-1 (ISO-8859-1)"],
    ["utf-16", "UTF-16"],
    ["utf-16-le", "UTF-16 LE"],
    ["utf-16-be", "UTF-16 BE"],
    ["utf-32", "UTF-32"],
    ["ascii", "ASCII"],
]

_CSV_COMMENTS: list[JsonValue] = [
    [None, N_("None")],
    ["#", "#"],
    [";", ";"],
    ["%", "%"],
]

_CSV_QUOTES: list[JsonValue] = [
    ['"', N_('Double quote (")')],
    ["'", N_("Single quote (')")],
]

_ESCAPE_CHARS: list[JsonValue] = [
    [None, N_("None")],
    ["\\", N_("Backslash (\\)")],
]

_LINE_TERMINATORS: list[JsonValue] = [
    [None, N_("Auto")],
    ["\n", "LF (\\n)"],
    ["\r", "CR (\\r)"],
]

_INDEX_COL_PRESETS: list[JsonValue] = [
    [None, N_("Auto")],
    [False, N_("None (keep all columns)")],
    [0, N_("First column (0)")],
]

_COMPRESSION_PRESETS: list[JsonValue] = [
    ["infer", N_("Auto (from extension)")],
    [None, N_("None")],
    ["gzip", "Gzip (.gz)"],
    ["bz2", "Bzip2 (.bz2)"],
    ["xz", "XZ / LZMA (.xz)"],
    ["zstd", "Zstandard (.zst)"],
    ["zip", "ZIP (.zip)"],
]

_ENCODING_ERRORS_MAPPING: dict[str, JsonValue] = {
    "strict": N_("Raise error"),
    "replace": N_("Replace invalid characters"),
    "ignore": N_("Ignore invalid bytes"),
    "backslashreplace": N_("Escape invalid bytes"),
}

_QUOTING_PRESETS: list[JsonValue] = [
    [0, N_("Minimal (standard)")],
    [1, N_("All fields quoted")],
    [2, N_("Non-numeric fields quoted")],
    [3, N_("None (ignore quotes)")],
]

_CSV_ENGINES: list[JsonValue] = [
    [None, N_("Auto")],
    ["c", "C"],
    ["python", "Python"],
    ["pyarrow", "PyArrow"],
]

_FLOAT_PRECISIONS: list[JsonValue] = [
    [None, N_("Default")],
    ["high", N_("High")],
    ["round_trip", N_("Round-trip")],
    ["legacy", N_("Legacy")],
]

_BAD_LINES_MAPPING: dict[str, JsonValue] = {
    "error": N_("Raise error"),
    "warn": N_("Warn and skip"),
    "skip": N_("Skip silently"),
}

_JSON_ORIENTS: list[JsonValue] = [
    [None, N_("Auto")],
    ["records", N_("Records (list of objects)")],
    ["columns", N_("Columns (object of columns)")],
    ["index", N_("Index (object of rows)")],
    ["split", N_("Split (columns / index / data)")],
    ["values", N_("Values (2D array)")],
    ["table", N_("Table schema")],
]

_JSON_ENGINES: dict[str, JsonValue] = {
    "ujson": "ujson",
    "pyarrow": "PyArrow",
}

_DATE_UNITS: list[JsonValue] = [
    [None, N_("Auto")],
    ["s", N_("Seconds (s)")],
    ["ms", N_("Milliseconds (ms)")],
    ["us", N_("Microseconds (us)")],
    ["ns", N_("Nanoseconds (ns)")],
]

_OPTIONAL_BOOL_PRESETS: list[JsonValue] = [
    [None, N_("Auto")],
    [True, N_("Yes")],
    [False, N_("No")],
]

_EXCEL_ENGINES: list[JsonValue] = [
    [None, N_("Auto")],
    ["openpyxl", "openpyxl (.xlsx / .xlsm)"],
    ["calamine", "calamine (.xlsx / .xls / .xlsb / .ods)"],
    ["xlrd", "xlrd (.xls)"],
    ["pyxlsb", "pyxlsb (.xlsb)"],
    ["odf", "odf (.ods)"],
]

_PARQUET_ENGINES: list[JsonValue] = [
    [None, N_("Auto")],
    ["pyarrow", "PyArrow"],
    ["fastparquet", "fastparquet"],
]

_RENAME_COLS_STR = ".rename(columns=str)"


def _dtype_backend_field() -> Any:
    return Field(
        "pyarrow",
        title=N_("Data types"),
        description=N_("Storage backend for the loaded columns."),
        json_schema_extra=dict(DTYPE_BACKEND_HINTS),
    )


def _empty_str_to_none(value: Any) -> Any:
    return None if isinstance(value, str) and value == "" else value


def _empty_list_to_none(value: Any) -> Any:
    if value == "":
        return None
    if isinstance(value, list) and not value:
        return None
    return value


def _zero_to_none(value: Any) -> Any:
    return None if value == 0 else value


# --- preview heads (`apply_head`): read only the start of a file ---------------------------
CSV_PREFIX_BYTES = 1 << 20
"""First prefix of a CSV file parsed for a PyArrow-engine preview (grows 4x per retry)."""
CSV_PREFIX_MAX_BYTES = 64 << 20
"""Prefix limit: beyond it the preview reads the whole file."""
_SUFFIX_COMPRESSION = {".gz": "gzip", ".bz2": "bz2", ".zip": "zip", ".xz": "xz", ".zst": "zstd"}


def _head_table(batches: list[Any], metadata: Mapping[bytes, bytes] | None, n: int) -> Any:
    """The first `n` rows of Arrow record batches as a table with the file's schema metadata.

    pandas restores a RangeIndex from the metadata; its `stop` is set to the head's length
    so the head has the full read's first labels (and index name).
    """
    table = pa.Table.from_batches(batches).slice(0, n)
    if metadata and b"pandas" in metadata:
        meta = json.loads(metadata[b"pandas"])
        for index in meta.get("index_columns", []):
            if isinstance(index, dict) and index.get("kind") == "range":
                index["stop"] = index["start"] + index["step"] * table.num_rows
        metadata = {**metadata, b"pandas": json.dumps(meta).encode()}
    return table.replace_schema_metadata(metadata)


def _csv_prefix_head(  # noqa: PLR0911
    op: type[ReadCsv], params: ReadCsv.Params, n: int
) -> Frame | None:
    """The first `n` rows of a PyArrow-engine CSV read from a prefix of whole lines.

    The prefix (decompressed like pandas does) is cut after its last newline and parsed
    with the same call; it grows until it has more than `n` rows or is the whole file.
    None (read the whole file): a line terminator other than newline, an encoding in which
    a newline is not the byte 0x0A, zip or a compression pandas would not apply, a prefix
    that does not parse (e.g. cut in a quoted value) or no `n` rows in the first 64 MiB.
    """
    if params.lineterminator is not None:
        return None
    try:
        if "\n".encode(params.encoding or "utf-8") != b"\n":
            return None
    except LookupError:
        return None
    path = pathlib.Path(params.path)
    expected = params.compression
    if expected == "infer":  # as pandas infers it (`.tar*` = tar archive)
        name = path.name.lower()
        if name.endswith((".tar", ".tar.gz", ".tar.bz2", ".tar.xz")):
            return None
        expected = next((c for ext, c in _SUFFIX_COMPRESSION.items() if name.endswith(ext)), None)
    if expected == "zip":
        return None
    size = CSV_PREFIX_BYTES
    while size <= CSV_PREFIX_MAX_BYTES:
        raw, compression = probe.read_binary_sample(path, size)
        if compression != expected:
            return None  # pandas reads it differently (or fails): leave it to the full read
        whole = len(raw) < size
        if not whole and (cut := raw.rfind(b"\n")) >= 0:
            raw = raw[: cut + 1]
        if whole or b"\n" in raw:
            try:
                result = op._call_on(params, io.BytesIO(raw), compression=None)
            except Exception:  # noqa: BLE001 - e.g. cut inside a quoted value
                return None
            if whole or len(result) > n:
                return result.head(n)
        size *= 4
    return None


class ReadOp(base.CallOp):
    """A reader: a source op with file extensions (the format registry looks them up)."""

    n_inputs = 0
    category = categories.SOURCE
    icon = "mdi.file-table-outline"
    positional: ClassVar[tuple[str, ...]] = ("path",)
    always: ClassVar[tuple[str, ...]] = ("dtype_backend",)
    extensions: ClassVar[tuple[str, ...]] = ()
    format_id: ClassVar[str] = ""
    supports_file_compression: ClassVar[bool] = False

    @classmethod
    def _needs_str_columns(cls, params: Any) -> bool:
        """True when pandas can yield names that are no text (numbers, dates).

        Params, and so all steps, name columns by text.
        """
        return False

    @classmethod
    def finish(cls, params: Any, result: Any) -> Any:
        return result.rename(columns=str) if cls._needs_str_columns(params) else result

    @classmethod
    def _nrows_head(cls, params: Any, n: int) -> Frame:
        """The first `n` rows read with `nrows` (the reader stops after them)."""
        cap = max(n, 1)  # at least one row: types are inferred from the rows read
        limit = cap if params.nrows is None else min(params.nrows, cap)
        return cls.apply(params.model_copy(update={"nrows": limit})).head(n)

    @classmethod
    def _call_on(cls, params: Any, source: Any, **update: Any) -> Frame:
        """The reader's call with `source` (a buffer) in place of the path."""
        args, kwargs = cls.call_args(params)
        assert cls.function is not None
        module, _sep, name = cls.function.rpartition(".")
        assert module == "pd"
        return cls.finish(params, getattr(pd, name)(source, *args[1:], **{**kwargs, **update}))

    @classmethod
    def to_code(cls, params: Any, inputs: Sequence[str], output: str) -> str:
        code = super().to_code(params, inputs, output)
        return f"{code}{_RENAME_COLS_STR}" if cls._needs_str_columns(params) else code

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is not None:
            output, value = assign
            stripped = base.strip_tail(value, _RENAME_COLS_STR)
            if stripped is not None:
                plain = ast.Assign(targets=[ast.Name(id=output, ctx=ast.Store())], value=stripped)
                match = super().from_code(plain, bound)
                return match if match is not None and cls._needs_str_columns(match.params) else None
        return super().from_code(stmt, bound)


class ReadCsv(ReadOp):
    id = "read_csv"
    format_id = "csv"
    title = _("CSV file")
    description = _("Read a delimited text file (CSV, TSV, TXT, optionally compressed).")
    function = "pd.read_csv"
    extensions = (".csv", ".tsv", ".txt")
    supports_file_compression = True

    class Params(base.Params):
        path: str = Field(title=N_("File"), json_schema_extra={"widget": "file"})
        sep: str | None = Field(
            ",",
            title=N_("Separator"),
            description=N_("Column delimiter (Auto-detect uses the Python parser engine)."),
            json_schema_extra={"choices": _CSV_SEPARATORS, "editable": True},
        )
        decimal: str = Field(
            ".",
            title=N_("Decimal separator"),
            description=N_("Character recognised as decimal point in numbers."),
            min_length=1,
            max_length=1,
            json_schema_extra={"choices": _CSV_DECIMALS, "editable": True},
        )
        encoding: str | None = Field(
            None,
            title=N_("Encoding"),
            description=N_("Character encoding of the file (Auto uses UTF-8)."),
            json_schema_extra={"choices": _CSV_ENCODINGS, "editable": True},
        )
        header: int | Literal["infer"] | None = Field(
            "infer",
            title=N_("Header row"),
            description=N_("Row containing column names (0-based, after skipped rows)."),
            json_schema_extra={"widget": "csv_header"},
        )
        skiprows: int | None = Field(
            None,
            title=N_("Skip rows"),
            description=N_("Number of lines to skip at the start of the file."),
            ge=1,
            json_schema_extra={"none_text": N_("None")},
        )
        dtype_backend: DtypeBackend = _dtype_backend_field()
        # --- advanced options ----------------------------------------------------------
        thousands: str | None = Field(
            None,
            title=N_("Thousands separator"),
            description=N_("Character grouping digits in numbers (e.g. 1,000 or 1.000)."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _CSV_THOUSANDS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        nrows: int | None = Field(
            None,
            title=N_("Limit rows"),
            description=N_("Read only the first N data rows."),
            ge=1,
            json_schema_extra={
                "none_text": N_("No limit"),
                "section": base.MORE_OPTIONS,
            },
        )
        skipfooter: int = Field(
            0,
            title=N_("Skip footer rows"),
            description=N_("Number of lines at the bottom of the file to skip."),
            ge=0,
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        usecols: list[str] | list[int] | None = Field(
            None,
            title=N_("Columns to read"),
            description=N_("Subset of column names (comma-separated) to load."),
            json_schema_extra={
                "widget": "list",
                "placeholder": "col_a, col_b",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        names: list[str] | None = Field(
            None,
            title=N_("Column names"),
            description=N_("Custom column names (comma-separated) to use instead of the header."),
            json_schema_extra={
                "placeholder": "col_1, col_2",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        index_col: int | str | Literal[False] | None = Field(
            None,
            title=N_("Index column"),
            description=N_("Use 'None (keep all columns)' if data lines have trailing delimiters."),
            json_schema_extra={
                "choices": _INDEX_COL_PRESETS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        na_values: list[str] | None = Field(
            None,
            title=N_("Additional NA values"),
            description=N_("Comma-separated values to treat as missing (e.g. -, ?, unknown)."),
            json_schema_extra={
                "placeholder": "-, ?, N/A",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        keep_default_na: bool = Field(
            True,
            title=N_("Detect default NA values"),
            description=N_(
                "Recognise standard missing-value markers (empty, NA, N/A, NaN, null, ...)."
            ),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        na_filter: bool = Field(
            True,
            title=N_("Detect missing values"),
            description=N_("Disable to speed up reading files that contain no missing values."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        true_values: list[str] | None = Field(
            None,
            title=N_("True values"),
            description=N_("Comma-separated values to recognise as True (e.g. yes, ja)."),
            json_schema_extra={
                "placeholder": "yes, ja",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        false_values: list[str] | None = Field(
            None,
            title=N_("False values"),
            description=N_("Comma-separated values to recognise as False (e.g. no, nein)."),
            json_schema_extra={
                "placeholder": "no, nein",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        parse_dates: list[str] | None = Field(
            None,
            title=N_("Date columns"),
            description=N_("Comma-separated column names to parse as dates."),
            json_schema_extra={
                "placeholder": "date, created_at",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        date_format: str | None = Field(
            None,
            title=N_("Date format"),
            description=N_("strftime format for parsing date columns (e.g. %d.%m.%Y)."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        dayfirst: bool = Field(
            False,
            title=N_("Day first"),
            description=N_("Interpret ambiguous dates as DD/MM instead of MM/DD."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        comment: str | None = Field(
            None,
            title=N_("Comment character"),
            description=N_("Ignore lines starting with this character."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _CSV_COMMENTS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        quotechar: str = Field(
            '"',
            title=N_("Quote character"),
            description=N_("Character used to quote fields containing separators or line breaks."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _CSV_QUOTES,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        quoting: QuotingMode = Field(
            0,
            title=N_("Quoting mode"),
            description=N_("How quotes in fields are interpreted (use None to ignore quotes)."),
            json_schema_extra={"choices": _QUOTING_PRESETS, "section": base.MORE_OPTIONS},
        )
        doublequote: bool = Field(
            True,
            title=N_("Doubled quotes"),
            description=N_("Treat two consecutive quote characters inside a field as one quote."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        escapechar: str | None = Field(
            None,
            title=N_("Escape character"),
            description=N_("Single character used to escape quotes or delimiters (e.g. \\)."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _ESCAPE_CHARS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        lineterminator: str | None = Field(
            None,
            title=N_("Line terminator"),
            description=N_("Character ending lines (C parser only)."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _LINE_TERMINATORS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        skipinitialspace: bool = Field(
            False,
            title=N_("Trim leading spaces"),
            description=N_("Skip whitespace immediately following the separator."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        skip_blank_lines: bool = Field(
            True,
            title=N_("Skip blank lines"),
            description=N_("Ignore empty lines instead of reading them as missing rows."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        compression: CompressionMode = Field(
            "infer",
            title=N_("Compression"),
            description=N_("Decompression codec (Auto infers from the file extension)."),
            json_schema_extra={"choices": _COMPRESSION_PRESETS, "section": base.MORE_OPTIONS},
        )
        encoding_errors: EncodingErrors = Field(
            "strict",
            title=N_("Encoding errors"),
            description=N_("How to handle bytes that cannot be decoded with the chosen encoding."),
            json_schema_extra={"mapping": _ENCODING_ERRORS_MAPPING, "section": base.MORE_OPTIONS},
        )
        on_bad_lines: BadLinesMode = Field(
            "error",
            title=N_("Malformed lines"),
            description=N_("How to handle rows with too many fields."),
            json_schema_extra={"mapping": _BAD_LINES_MAPPING, "section": base.MORE_OPTIONS},
        )
        engine: CsvEngine | None = Field(
            None,
            title=N_("Parser engine"),
            description=N_("CSV parser backend (PyArrow is fastest for large standard files)."),
            json_schema_extra={"choices": _CSV_ENGINES, "section": base.MORE_OPTIONS},
        )
        low_memory: bool = Field(
            True,
            title=N_("Low-memory chunks"),
            description=N_("Disable to inspect full columns before inferring types (C parser)."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        float_precision: FloatPrecision | None = Field(
            None,
            title=N_("Float precision"),
            description=N_("Floating-point converter used by the C parser."),
            json_schema_extra={"choices": _FLOAT_PRECISIONS, "section": base.MORE_OPTIONS},
        )
        dtype: dict[str, str] | str | None = Field(
            None,
            title=N_("Column types"),
            description=N_('Explicit dtype name or JSON map, e.g. {"zip": "string"}.'),
            json_schema_extra={
                "widget": "nullable_json",
                "placeholder": '{"zip": "string"}',
                "section": base.MORE_OPTIONS,
            },
        )

        @field_validator(
            "sep",
            "encoding",
            "thousands",
            "comment",
            "escapechar",
            "lineterminator",
            "date_format",
            "index_col",
            "dtype",
            mode="before",
        )
        @classmethod
        def _clean_empty_str(cls, value: Any) -> Any:
            return _empty_str_to_none(value)

        @field_validator(
            "na_values",
            "usecols",
            "names",
            "true_values",
            "false_values",
            "parse_dates",
            mode="before",
        )
        @classmethod
        def _clean_empty_list(cls, value: Any) -> Any:
            return _empty_list_to_none(value)

        @field_validator("skiprows", mode="before")
        @classmethod
        def _clean_zero_skiprows(cls, value: Any) -> Any:
            return _zero_to_none(value)

        @field_validator("header", mode="after")
        @classmethod
        def _non_negative_header(cls, value: int | Literal["infer"] | None) -> Any:
            if isinstance(value, int) and value < 0:
                msg = "header row must be >= 0"
                raise ValueError(msg)
            return value

        @model_validator(mode="after")
        def _check_csv_combinations(self) -> ReadCsv.Params:
            if self.nrows is not None and self.skipfooter > 0:
                msg = "nrows cannot be combined with skipfooter"
                raise ValueError(msg)
            if self.nrows is not None and self.engine == "pyarrow":
                msg = "nrows is not supported with the PyArrow engine"
                raise ValueError(msg)
            return self

    @classmethod
    def _needs_str_columns(cls, params: Params) -> bool:
        return params.header is None and not params.names

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        if params.skipfooter:
            return None  # the footer is known only at the end of the file
        if params.engine == "pyarrow":  # no `nrows`: parse a prefix of whole lines
            return _csv_prefix_head(cls, params, n)
        return cls._nrows_head(params, n)


_RESET_INDEX = ".reset_index()"
_WITH_CATEGORIES = (
    ".to_pandas(types_mapper=lambda t: None if pa.types.is_dictionary(t) else pd.ArrowDtype(t))"
)


def _categories_field() -> Any:
    return Field(
        False,
        title=N_("Categories"),
        description=N_(
            "Read columns stored as dictionaries as categories (with their order); otherwise"
            " they keep the Arrow type, which most steps cannot use."
        ),
        json_schema_extra={"section": base.MORE_OPTIONS},
    )


def _reset_index_field() -> Any:
    return Field(
        False,
        title=N_("Index as columns"),
        description=N_(
            "Turn the index stored in the file (often the time) into ordinary columns: steps"
            " and exports use columns only."
        ),
        json_schema_extra={"section": base.MORE_OPTIONS},
    )


def _plain_categories(data: Any) -> Any:
    """The nullable types read dictionaries as categories anyway: no option needed."""
    if isinstance(data, dict) and data.get("dtype_backend") == "numpy_nullable":
        return {**data, "categories": False}
    return data


class _FrameFileOp(ReadOp):
    """Files that store pandas' index beside the columns (Parquet, Feather)."""

    index_with_columns: ClassVar[bool] = True
    """Whether pandas reads the index along with a selection of columns. If not, the
    selection of a step that wants the index comes after reading."""

    # pandas' readers have no option for categories: the file is read as an Arrow table
    @classmethod
    def read_table(cls, params: Any, source: Any) -> pa.Table:
        """The table with the columns of `params` (`source`: the path or a buffer)."""
        raise NotImplementedError

    @classmethod
    def table_code(cls, params: Any) -> str:
        """The code of `read_table()`."""
        raise NotImplementedError

    @classmethod
    def table_params(cls, node: ast.expr) -> dict[str, Any] | None:
        """The params in `table_code()` (`from_code` compares the regenerated code)."""
        raise NotImplementedError

    @classmethod
    def _select_later(cls, params: Any) -> bool:
        return params.reset_index and params.columns is not None and not cls.index_with_columns

    @classmethod
    def call_args(cls, params: Any) -> tuple[list[Any], dict[str, Any]]:
        args, kwargs = super().call_args(params)
        kwargs.pop("reset_index", None)
        kwargs.pop("categories", None)
        if cls._select_later(params):
            del kwargs["columns"]
        return args, kwargs

    @classmethod
    def params_from_call(cls, args: list[Any], kwargs: dict[str, Any]) -> base.Params | None:
        if not {"reset_index", "categories"}.isdisjoint(kwargs):
            return None
        return super().params_from_call(args, kwargs)

    @classmethod
    def _call_on(cls, params: Any, source: Any, **update: Any) -> Frame:
        if not params.categories:
            return super()._call_on(params, source, **update)
        result = cls.read_table(params, source).to_pandas(
            types_mapper=lambda t: None if pa.types.is_dictionary(t) else pd.ArrowDtype(t)
        )
        return cls.finish(params, result)

    @classmethod
    def apply(cls, params: Any, *inputs: Frame) -> Frame:
        if not params.categories:
            return super().apply(params, *inputs)
        return cls._call_on(params, params.path)

    @classmethod
    def finish(cls, params: Any, result: Any) -> Any:
        if not params.reset_index:
            return result
        result = result.reset_index()
        return result[params.columns] if cls._select_later(params) else result

    @classmethod
    def to_code(cls, params: Any, inputs: Sequence[str], output: str) -> str:
        if params.categories:
            code = f"{output} = {cls.table_code(params)}{_WITH_CATEGORIES}"
        else:
            code = super().to_code(params, inputs, output)
        if params.reset_index:
            code += _RESET_INDEX
        if cls._select_later(params):
            code += f"[{base.literal(params.columns)}]"
        return code

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        update: dict[str, Any] = {}
        if isinstance(value, ast.Subscript) and isinstance(value.slice, ast.List):
            try:
                update["columns"] = base.literal_value(value.slice)
            except ValueError:
                return None
            value = value.value
        if (read := base.strip_tail(value, _RESET_INDEX)) is not None:
            value = read
            update["reset_index"] = True
        if (table := base.strip_tail(value, _WITH_CATEGORIES)) is not None:
            found = cls.table_params(table)
            if found is None:
                return None
            update = {**found, "categories": True, **update}
        elif not update:
            return super().from_code(stmt, bound)
        else:
            plain = ast.Assign(targets=[ast.Name(id=output, ctx=ast.Store())], value=value)
            match = super().from_code(plain, bound)
            if match is None:
                return None
            update = {**match.params.model_dump(), **update}
        return series.confirm(cls, cls.Params(**update), (), output, stmt)


class ReadParquet(_FrameFileOp):
    id = "read_parquet"
    format_id = "parquet"
    title = _("Parquet file")
    description = _("Read an Apache Parquet file.")
    function = "pd.read_parquet"
    extensions = (".parquet", ".pq")

    class Params(base.Params):
        path: str = Field(title=N_("File"), json_schema_extra={"widget": "file"})
        columns: list[str] | None = Field(
            None,
            title=N_("Columns"),
            description=N_("Subset of columns to read (leave empty to read all columns)."),
            json_schema_extra={"widget": "file_columns", "empty_as_none": True},
        )
        dtype_backend: DtypeBackend = _dtype_backend_field()
        engine: ParquetEngine | None = Field(
            None,
            title=N_("Engine"),
            description=N_("Parquet reader library."),
            json_schema_extra={"choices": _PARQUET_ENGINES, "section": base.MORE_OPTIONS},
        )
        reset_index: bool = _reset_index_field()
        categories: bool = _categories_field()

        @field_validator("columns", mode="before")
        @classmethod
        def _clean_empty_columns(cls, value: Any) -> Any:
            return _empty_list_to_none(value)

        @model_validator(mode="before")
        @classmethod
        def _own_categories(cls, data: Any) -> Any:
            return _plain_categories(data)

        @model_validator(mode="after")
        def _categories_need_arrow(self) -> ReadParquet.Params:
            if self.categories and self.engine is not None:
                msg = "categories are read by PyArrow: leave the engine on automatic"
                raise ValueError(msg)
            return self

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        extra = ("import pyarrow as pa", "import pyarrow.parquet as pq")
        return (*cls.imports, *extra) if params.categories else cls.imports

    @classmethod
    def read_table(cls, params: Params, source: Any) -> pa.Table:
        return pq.read_table(source, columns=params.columns, use_pandas_metadata=True)

    @classmethod
    def table_code(cls, params: Params) -> str:
        options = {} if params.columns is None else {"columns": params.columns}
        path = base.literal(params.path)
        return base.format_call("pq.read_table", [path], options | {"use_pandas_metadata": True})

    @classmethod
    def table_params(cls, node: ast.expr) -> dict[str, Any] | None:
        if not (isinstance(node, ast.Call) and base.dotted_name(node.func) == "pq.read_table"):
            return None
        call = cls.literal_args(node)
        if call is None or len(call[0]) != 1:
            return None
        return {"path": call[0][0], "columns": call[1].get("columns")}

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        if params.engine == "fastparquet":
            return None
        with pq.ParquetFile(params.path) as file:
            batches = []
            rows = 0
            for batch in file.iter_batches(
                batch_size=max(n, 1), columns=params.columns, use_pandas_metadata=True
            ):
                batches.append(batch)
                rows += batch.num_rows
                if rows >= n:
                    break
            if not batches:
                return None  # no rows: the full read is as cheap
            table = _head_table(batches, file.schema_arrow.metadata, n)
        buffer = io.BytesIO()
        pq.write_table(table, buffer)
        buffer.seek(0)
        return cls._call_on(params, buffer)


class ReadFeather(_FrameFileOp):
    id = "read_feather"
    format_id = "feather"
    title = _("Feather / Arrow IPC file")
    description = _("Read an Arrow IPC (Feather v2) file.")
    function = "pd.read_feather"
    index_with_columns = False
    extensions = (".feather", ".arrow", ".ipc")

    class Params(base.Params):
        path: str = Field(title=N_("File"), json_schema_extra={"widget": "file"})
        columns: list[str] | None = Field(
            None,
            title=N_("Columns"),
            description=N_("Subset of columns to read (leave empty to read all columns)."),
            json_schema_extra={"widget": "file_columns", "empty_as_none": True},
        )
        dtype_backend: DtypeBackend = _dtype_backend_field()
        use_threads: bool = Field(
            True,
            title=N_("Use multiple threads"),
            description=N_("Parallelise reading across CPU threads."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        reset_index: bool = _reset_index_field()
        categories: bool = _categories_field()

        @field_validator("columns", mode="before")
        @classmethod
        def _clean_empty_columns(cls, value: Any) -> Any:
            return _empty_list_to_none(value)

        @model_validator(mode="before")
        @classmethod
        def _own_categories(cls, data: Any) -> Any:
            return _plain_categories(data)

        @model_validator(mode="after")
        def _categories_need_arrow(self) -> ReadFeather.Params:
            if self.categories and not self.use_threads:
                msg = "reading with one thread is not supported with categories"
                raise ValueError(msg)
            return self

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        return (*cls.imports, "import pyarrow as pa") if params.categories else cls.imports

    @classmethod
    def read_table(cls, params: Params, source: Any) -> pa.Table:
        with pa.ipc.open_file(source) as reader:
            table = reader.read_all()
        selected = params.columns is not None and not cls._select_later(params)
        return table.select(params.columns) if selected else table

    @classmethod
    def table_code(cls, params: Params) -> str:
        code = f"pa.ipc.open_file({base.literal(params.path)}).read_all()"
        if params.columns is None or cls._select_later(params):
            return code
        return f"{code}.select({base.literal(params.columns)})"

    @classmethod
    def table_params(cls, node: ast.expr) -> dict[str, Any] | None:
        found: dict[str, Any] = {}
        calls = {"select": "columns", "read_all": None, "pa.ipc.open_file": "path"}
        for name, param in calls.items():
            if not isinstance(node, ast.Call):
                return None
            func = node.func
            if name == "pa.ipc.open_file":
                known = base.dotted_name(func) == name
            else:
                known = isinstance(func, ast.Attribute) and func.attr == name
            if not known and name == "select":
                continue  # all columns
            call = cls.literal_args(node)
            if not known or call is None or len(call[0]) != (param is not None):
                return None
            if param is not None:
                found[param] = call[0][0]
            if isinstance(func, ast.Attribute):
                node = func.value
        return found

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        with pa.memory_map(params.path) as source:
            try:
                reader = pa.ipc.open_file(source)
            except pa.ArrowInvalid:
                return None  # Feather v1 (not an IPC file)
            batches = []
            rows = 0
            for i in range(reader.num_record_batches):
                batches.append(batch := reader.get_batch(i))
                rows += batch.num_rows
                if rows >= max(n, 1):
                    break
            if not rows:
                return None  # no rows: the full read is as cheap
            table = _head_table(batches, reader.schema.metadata, n)
            buffer = io.BytesIO()
            feather.write_feather(table, buffer, compression="uncompressed")
        buffer.seek(0)
        return cls._call_on(params, buffer)


_ARROW_TO_PANDAS = ".to_pandas(types_mapper=pd.ArrowDtype)"
_NULLABLE_CODE = '.convert_dtypes(dtype_backend="numpy_nullable")'
_EXACT_FLOAT_INTEGERS = 2**53
"""Whole numbers up to here are exact as 64-bit floats."""


def _stream_options(params: ReadJson.Params) -> dict[str, Any]:
    """`pa.input_stream` arguments (it infers the compression from the extension itself)."""
    return {} if params.compression == "infer" else {"compression": params.compression}


def _text_options(params: ReadJson.Params) -> dict[str, Any]:
    """Decoding arguments; none: `json.load` detects UTF-8 / 16 / 32 from the bytes."""
    options: dict[str, Any] = {}
    if params.encoding is not None:
        options["encoding"] = params.encoding
    if params.encoding_errors != "strict":
        options |= {"encoding": params.encoding or "utf-8", "errors": params.encoding_errors}
    return options


def _records_call(value: ast.expr) -> dict[str, Any] | None:
    """The params in `pa.Table.from_pylist(json.load(...)).to_pandas(...)` (`ReadJson`)."""
    found: dict[str, Any] = {}
    if (nullable := base.strip_tail(value, _NULLABLE_CODE)) is not None:
        value = nullable
        found["dtype_backend"] = "numpy_nullable"
    table = base.strip_tail(value, _ARROW_TO_PANDAS)
    for name in ("pa.Table.from_pylist", "json.load"):
        if not (
            isinstance(table, ast.Call)
            and base.dotted_name(table.func) == name
            and len(table.args) == 1
        ):
            return None
        table = table.args[0]
    if isinstance(table, ast.Call) and base.dotted_name(table.func) == "io.TextIOWrapper":
        options = base.CallOp.literal_args(table, 1)
        if options is None or not table.args or not set(options[1]) <= {"encoding", "errors"}:
            return None
        found["encoding"] = options[1].get("encoding")
        found["encoding_errors"] = options[1].get("errors", "strict")
        table = table.args[0]
    if not (isinstance(table, ast.Call) and base.dotted_name(table.func) == "pa.input_stream"):
        return None
    call = base.CallOp.literal_args(table)
    if call is None or len(call[0]) != 1 or not set(call[1]) <= {"compression"}:
        return None
    return {"path": call[0][0], **call[1], **found}


def _check_json_digits(params: ReadJson.Params, result: Frame) -> None:
    """Raise if pandas rounded whole numbers of a column with missing values.

    pandas builds such a column from floats before it gets its integer type, so numbers above
    2**53 (ids of messages, posts, ...) end up with other digits. The file is read a second
    time only if a column can be affected.
    """
    suspects = []
    for i, dtype in enumerate(result.dtypes):
        column = result.iloc[:, i]
        if (
            pd.api.types.is_integer_dtype(dtype)
            and column.hasnans
            and column.notna().any()
            and max(int(column.max()), -int(column.min())) >= _EXACT_FLOAT_INTEGERS
        ):
            suspects.append(column.dropna())
    if not suspects:
        return
    rounded: dict[int, int] = {}

    def parse_int(text: str) -> int:
        number = int(text)
        if abs(number) > _EXACT_FLOAT_INTEGERS and (other := int(float(number))) != number:
            rounded[other] = number
        return number

    with common.get_handle(
        params.path,
        "r",
        encoding=params.encoding,
        compression=params.compression,
        errors=params.encoding_errors,
    ) as handles:
        lines = itertools.islice(handles.handle, params.nrows) if params.lines else None
        for text in lines if lines is not None else [handles.handle.read()]:
            if text.strip():
                json.loads(text, parse_int=parse_int)
    for column in suspects:
        changed = next((value for value in column.tolist() if value in rounded), None)
        if changed is not None:
            hint = (
                "read the file with the parser engine PyArrow, which keeps all digits"
                if params.lines or params.orient in (None, "records")
                else "save the file as a list of records or as JSON lines and read it with the"
                " parser engine PyArrow"
            )
            msg = (
                f"{str(column.name)!r}: {rounded[changed]} would become {changed} (whole numbers"
                f" above 2**53 in a column with missing values are rounded): {hint}"
            )
            raise base.OpError(msg)


class ReadJson(ReadOp):
    id = "read_json"
    format_id = "json"
    title = _("JSON file")
    description = _("Read a JSON file (records, columns, split, table, ... or JSON lines).")
    function = "pd.read_json"
    extensions = (".json", ".jsonl", ".ndjson")
    supports_file_compression = True

    class Params(base.Params):
        path: str = Field(title=N_("File"), json_schema_extra={"widget": "file"})
        orient: JsonOrient | None = Field(
            None,
            title=N_("Layout"),
            description=N_("Expected JSON structure (Auto detects records or columns)."),
            json_schema_extra={"choices": _JSON_ORIENTS},
        )
        lines: bool = Field(
            False,
            title=N_("JSON lines"),
            description=N_("Read one JSON object per line (JSONL / NDJSON)."),
        )
        encoding: str | None = Field(
            None,
            title=N_("Encoding"),
            description=N_("Character encoding of the file (Auto uses UTF-8)."),
            json_schema_extra={"choices": _CSV_ENCODINGS, "editable": True},
        )
        dtype_backend: DtypeBackend = _dtype_backend_field()
        # --- advanced options ----------------------------------------------------------
        compression: CompressionMode = Field(
            "infer",
            title=N_("Compression"),
            description=N_("Decompression codec (Auto infers from the file extension)."),
            json_schema_extra={"choices": _COMPRESSION_PRESETS, "section": base.MORE_OPTIONS},
        )
        nrows: int | None = Field(
            None,
            title=N_("Limit rows"),
            description=N_("Read only the first N lines (requires JSON lines)."),
            ge=1,
            json_schema_extra={
                "none_text": N_("No limit"),
                "section": base.MORE_OPTIONS,
            },
        )
        dtype: dict[str, str] | bool | None = Field(
            None,
            title=N_("Column types"),
            description=N_('JSON dtype map (e.g. {"id": "string"}) or false to skip inference.'),
            json_schema_extra={
                "widget": "nullable_json",
                "placeholder": '{"id": "string"}',
                "section": base.MORE_OPTIONS,
            },
        )
        convert_axes: bool | None = Field(
            None,
            title=N_("Convert axes"),
            description=N_("Try to convert axis labels to suitable dtypes."),
            json_schema_extra={"choices": _OPTIONAL_BOOL_PRESETS, "section": base.MORE_OPTIONS},
        )
        date_unit: DateUnit | None = Field(
            None,
            title=N_("Timestamp unit"),
            description=N_("Time unit for epoch timestamps (Auto detects automatically)."),
            json_schema_extra={"choices": _DATE_UNITS, "section": base.MORE_OPTIONS},
        )
        precise_float: bool = Field(
            False,
            title=N_("Precise floats"),
            description=N_("Use higher-precision decimal-to-float conversion (slower)."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        encoding_errors: EncodingErrors = Field(
            "strict",
            title=N_("Encoding errors"),
            description=N_("How to handle bytes that cannot be decoded with the chosen encoding."),
            json_schema_extra={"mapping": _ENCODING_ERRORS_MAPPING, "section": base.MORE_OPTIONS},
        )
        engine: JsonEngine = Field(
            "ujson",
            title=N_("Parser engine"),
            description=N_(
                "JSON parser backend (PyArrow keeps every digit of whole numbers; it reads"
                " records and JSON lines)."
            ),
            json_schema_extra={"mapping": _JSON_ENGINES, "section": base.MORE_OPTIONS},
        )

        @field_validator("encoding", "dtype", mode="before")
        @classmethod
        def _clean_empty_str(cls, value: Any) -> Any:
            return _empty_str_to_none(value)

        @model_validator(mode="before")
        @classmethod
        def _records_for_pyarrow(cls, data: Any) -> Any:
            """The PyArrow engine reads one layout besides JSON lines: name it."""
            if isinstance(data, dict) and data.get("engine") == "pyarrow" and not data.get("lines"):
                return {**data, "orient": data.get("orient") or "records"}
            return data

        @model_validator(mode="after")
        def _check_lines_options(self) -> ReadJson.Params:
            if self.nrows is not None and not self.lines:
                msg = "nrows requires JSON lines (lines=True)"
                raise ValueError(msg)
            if self.engine == "pyarrow" and not self.lines and self.orient != "records":
                msg = "PyArrow JSON engine requires layout 'records' or JSON lines (lines=True)"
                raise ValueError(msg)
            if self.nrows is not None and self.engine == "pyarrow":
                msg = "nrows is not supported with the PyArrow JSON engine"
                raise ValueError(msg)
            if self.reads_records:
                unused = [
                    name
                    for name in ("dtype", "convert_axes", "date_unit", "precise_float")
                    if getattr(self, name) not in (None, False)
                ]
                if unused:
                    msg = f"{', '.join(unused)}: not supported with the PyArrow JSON engine"
                    raise ValueError(msg)
                if self.compression in ("xz", "zip"):
                    msg = f"{self.compression} is not supported with the PyArrow JSON engine"
                    raise ValueError(msg)
            return self

        @property
        def reads_records(self) -> bool:
            """A list of objects read through Arrow (pandas has that engine for lines only)."""
            return self.engine == "pyarrow" and not self.lines

    @classmethod
    def _needs_str_columns(cls, params: Params) -> bool:
        return params.engine != "pyarrow"  # pandas turns the keys "1", "2023" into numbers

    @classmethod
    def imports_for(cls, params: Params) -> tuple[str, ...]:
        if not params.reads_records:
            return cls.imports
        text = ("import io",) if _text_options(params) else ()
        return (*text, "import json", *cls.imports, "import pyarrow as pa")

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        if not params.reads_records:
            result = super().apply(params, *inputs)
            _check_json_digits(params, result)
            return result
        with pa.input_stream(params.path, **_stream_options(params)) as stream:
            options = _text_options(params)
            rows = json.load(io.TextIOWrapper(stream, **options) if options else stream)
        if not isinstance(rows, list):
            raise base.OpError("the file is not a list of records")
        try:
            table = pa.Table.from_pylist(rows)
        except (pa.ArrowException, AttributeError, OverflowError, TypeError) as e:
            msg = f"the PyArrow engine needs one type per column (the engine ujson does not): {e}"
            raise base.OpError(msg) from e
        result = table.to_pandas(types_mapper=pd.ArrowDtype)
        if params.dtype_backend == "numpy_nullable":
            result = result.convert_dtypes(dtype_backend="numpy_nullable")
        return result

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        if not params.reads_records:
            return super().to_code(params, inputs, output)
        path = base.literal(params.path)
        source = base.format_call("pa.input_stream", [path], _stream_options(params), -1000)
        if options := _text_options(params):
            source = base.format_call("io.TextIOWrapper", [source], options, -1000)
        table = f"pa.Table.from_pylist(json.load({source}))"
        tail = _NULLABLE_CODE if params.dtype_backend == "numpy_nullable" else ""
        line = f"{output} = {table}{_ARROW_TO_PANDAS}{tail}"
        if len(line) <= base.LINE_LENGTH:
            return line
        parts = [table, _ARROW_TO_PANDAS, *([tail] if tail else [])]
        return f"{output} = (\n    " + "\n    ".join(parts) + "\n)"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        found = _records_call(assign[1]) if assign is not None else None
        if assign is None or found is None:
            return super().from_code(stmt, bound)
        params = cls.Params(engine="pyarrow", **found)
        return series.confirm(cls, params, (), assign[0], stmt)

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        if not params.lines or params.engine == "pyarrow":
            return None  # `nrows` needs JSON lines and the ujson engine
        return cls._nrows_head(params, n)


class ReadExcel(ReadOp):
    id = "read_excel"
    format_id = "excel"
    title = _("Excel / spreadsheet file")
    description = _("Read a sheet of an Excel or OpenDocument workbook.")
    function = "pd.read_excel"
    extensions = (".xlsx", ".xlsm", ".xls", ".xlsb", ".ods")
    requires = ("openpyxl",)
    extra = "excel"

    class Params(base.Params):
        path: str = Field(title=N_("File"), json_schema_extra={"widget": "file"})
        sheet_name: str | int = Field(
            0,
            title=N_("Sheet"),
            description=N_("Sheet name or 0-based sheet index."),
            json_schema_extra={
                "choices": [[0, N_("First sheet (0)")]],
                "editable": True,
                "widget": "excel_sheet",
            },
        )
        header: int | None = Field(
            0,
            title=N_("Header row"),
            description=N_("Row containing column names (0-based, after skipped rows)."),
            json_schema_extra={"widget": "excel_header"},
        )
        skiprows: int | None = Field(
            None,
            title=N_("Skip rows"),
            description=N_("Number of rows to skip at the top of the sheet."),
            ge=1,
            json_schema_extra={"none_text": N_("None")},
        )
        dtype_backend: DtypeBackend = _dtype_backend_field()
        # --- advanced options ----------------------------------------------------------
        usecols: str | list[str] | list[int] | None = Field(
            None,
            title=N_("Columns / range"),
            description=N_('Excel range (e.g. "A:E" or "A,C:F") or JSON list of column names.'),
            json_schema_extra={
                "widget": "nullable_json",
                "placeholder": "A:E",
                "section": base.MORE_OPTIONS,
            },
        )
        names: list[str] | None = Field(
            None,
            title=N_("Column names"),
            description=N_("Custom column names (comma-separated) to use instead of the header."),
            json_schema_extra={
                "placeholder": "col_1, col_2",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        nrows: int | None = Field(
            None,
            title=N_("Limit rows"),
            description=N_("Read only the first N data rows."),
            ge=1,
            json_schema_extra={
                "none_text": N_("No limit"),
                "section": base.MORE_OPTIONS,
            },
        )
        skipfooter: int = Field(
            0,
            title=N_("Skip footer rows"),
            description=N_("Number of rows at the bottom of the sheet to skip."),
            ge=0,
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        na_values: list[str] | None = Field(
            None,
            title=N_("Additional NA values"),
            description=N_("Comma-separated values to treat as missing (e.g. -, ?, unknown)."),
            json_schema_extra={
                "placeholder": "-, ?, N/A",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        keep_default_na: bool = Field(
            True,
            title=N_("Detect default NA values"),
            description=N_(
                "Recognise standard missing-value markers (empty, NA, N/A, NaN, null, ...)."
            ),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        na_filter: bool = Field(
            True,
            title=N_("Detect missing values"),
            description=N_("Disable to speed up reading sheets that contain no missing values."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        true_values: list[str] | None = Field(
            None,
            title=N_("True values"),
            description=N_("Comma-separated values to recognise as True (e.g. yes, ja)."),
            json_schema_extra={
                "placeholder": "yes, ja",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        false_values: list[str] | None = Field(
            None,
            title=N_("False values"),
            description=N_("Comma-separated values to recognise as False (e.g. no, nein)."),
            json_schema_extra={
                "placeholder": "no, nein",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        decimal: str = Field(
            ".",
            title=N_("Decimal separator"),
            description=N_("Character recognised as decimal point in string numbers."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _CSV_DECIMALS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        thousands: str | None = Field(
            None,
            title=N_("Thousands separator"),
            description=N_("Character grouping digits in string numbers (e.g. 1,000 or 1.000)."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _CSV_THOUSANDS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        comment: str | None = Field(
            None,
            title=N_("Comment character"),
            description=N_("Ignore cells starting with this character to end of row."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _CSV_COMMENTS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        parse_dates: list[str] | None = Field(
            None,
            title=N_("Date columns"),
            description=N_("Comma-separated column names to parse as dates."),
            json_schema_extra={
                "placeholder": "date, created_at",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        date_format: str | None = Field(
            None,
            title=N_("Date format"),
            description=N_("strftime format for parsing date columns (e.g. %d.%m.%Y)."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        dtype: dict[str, str] | str | None = Field(
            None,
            title=N_("Column types"),
            description=N_('Explicit dtype name or JSON map, e.g. {"zip": "string"}.'),
            json_schema_extra={
                "widget": "nullable_json",
                "placeholder": '{"zip": "string"}',
                "section": base.MORE_OPTIONS,
            },
        )
        engine: ExcelEngine | None = Field(
            None,
            title=N_("Reader engine"),
            description=N_("Spreadsheet backend (Auto picks by file extension)."),
            json_schema_extra={"choices": _EXCEL_ENGINES, "section": base.MORE_OPTIONS},
        )

        @field_validator("sheet_name", mode="before")
        @classmethod
        def _empty_sheet_to_zero(cls, value: Any) -> Any:
            return 0 if value in (None, "") else value

        @field_validator(
            "usecols",
            "thousands",
            "comment",
            "date_format",
            "dtype",
            mode="before",
        )
        @classmethod
        def _clean_empty_str(cls, value: Any) -> Any:
            return _empty_str_to_none(value)

        @field_validator(
            "names",
            "na_values",
            "true_values",
            "false_values",
            "parse_dates",
            mode="before",
        )
        @classmethod
        def _clean_empty_list(cls, value: Any) -> Any:
            return _empty_list_to_none(value)

        @field_validator("skiprows", mode="before")
        @classmethod
        def _clean_zero_skiprows(cls, value: Any) -> Any:
            return _zero_to_none(value)

        @field_validator("header", mode="after")
        @classmethod
        def _non_negative_header(cls, value: int | None) -> Any:
            if isinstance(value, int) and value < 0:
                msg = "header row must be >= 0"
                raise ValueError(msg)
            return value

        @model_validator(mode="after")
        def _check_excel_combinations(self) -> ReadExcel.Params:
            if self.nrows is not None and self.skipfooter > 0:
                msg = "nrows cannot be combined with skipfooter"
                raise ValueError(msg)
            return self

    @classmethod
    def available(cls) -> bool:
        return bool(probe.available_excel_engines())

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        return None if params.skipfooter else cls._nrows_head(params, n)

    @classmethod
    def _needs_str_columns(cls, params: Params) -> bool:
        return not params.names  # header cells keep their type: 2023, a date


class ReadClipboard(ReadOp):
    id = "read_clipboard"
    format_id = "clipboard"
    title = _("Clipboard")
    description = _("Read a table from the clipboard (e.g. copied from a spreadsheet).")
    icon = "mdi.clipboard-text-outline"
    function = "pd.read_clipboard"
    positional = ()

    class Params(base.Params):
        sep: str = Field(
            r"\s+",
            title=N_("Separator"),
            description=N_("Column delimiter for clipboard text."),
            json_schema_extra={"choices": _CLIPBOARD_SEPARATORS, "editable": True},
        )
        decimal: str = Field(
            ".",
            title=N_("Decimal separator"),
            description=N_("Character recognised as decimal point in numbers."),
            min_length=1,
            max_length=1,
            json_schema_extra={"choices": _CSV_DECIMALS, "editable": True},
        )
        header: int | Literal["infer"] | None = Field(
            "infer",
            title=N_("Header row"),
            description=N_("Row containing column names (0-based, after skipped rows)."),
            json_schema_extra={"widget": "csv_header"},
        )
        dtype_backend: DtypeBackend = _dtype_backend_field()
        # --- advanced options ----------------------------------------------------------
        thousands: str | None = Field(
            None,
            title=N_("Thousands separator"),
            description=N_("Character grouping digits in numbers (e.g. 1,000 or 1.000)."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _CSV_THOUSANDS,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        skiprows: int | None = Field(
            None,
            title=N_("Skip rows"),
            description=N_("Number of lines to skip at the start of the clipboard text."),
            ge=1,
            json_schema_extra={"none_text": N_("None"), "section": base.MORE_OPTIONS},
        )
        na_values: list[str] | None = Field(
            None,
            title=N_("Additional NA values"),
            description=N_("Comma-separated values to treat as missing (e.g. -, ?, unknown)."),
            json_schema_extra={
                "placeholder": "-, ?, N/A",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        keep_default_na: bool = Field(
            True,
            title=N_("Detect default NA values"),
            description=N_(
                "Recognise standard missing-value markers (empty, NA, N/A, NaN, null, ...)."
            ),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        quotechar: str = Field(
            '"',
            title=N_("Quote character"),
            description=N_("Character used to quote fields containing separators or line breaks."),
            min_length=1,
            max_length=1,
            json_schema_extra={
                "choices": _CSV_QUOTES,
                "editable": True,
                "section": base.MORE_OPTIONS,
            },
        )
        skipinitialspace: bool = Field(
            False,
            title=N_("Trim leading spaces"),
            description=N_("Skip whitespace immediately following the separator."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )

        @field_validator("thousands", mode="before")
        @classmethod
        def _clean_empty_str(cls, value: Any) -> Any:
            return _empty_str_to_none(value)

        @field_validator("na_values", mode="before")
        @classmethod
        def _clean_empty_list(cls, value: Any) -> Any:
            return _empty_list_to_none(value)

        @field_validator("skiprows", mode="before")
        @classmethod
        def _clean_zero_skiprows(cls, value: Any) -> Any:
            return _zero_to_none(value)

    @classmethod
    def _needs_str_columns(cls, params: Params) -> bool:
        return params.header is None


def _sqlite_connect(path: str) -> sqlite3.Connection:
    """Read-only connection to `path` that cannot ATTACH other databases."""
    con = sqlite3.connect(pathlib.Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    return con


class ReadSqlite(base.Op):
    """`pd.read_sql_query(query, con)` on a read-only connection (`with` block in the code).

    A reader must not change the database: `mode=ro` makes writes fail and a missing file an
    error (instead of a new empty database); the ATTACH limit blocks `ATTACH` and `VACUUM
    INTO`, which a read-only connection still allows and which write other files. The code
    uses a local connection variable (`con`, numbered if the script uses that name).
    """

    id = "read_sqlite"
    title = _("SQLite database")
    description = _("Run a query against a SQLite database file.")
    category = categories.SOURCE
    icon = "mdi.database-search-outline"
    n_inputs = 0
    imports = ("import contextlib", "import pathlib", "import sqlite3", "import pandas as pd")
    extensions: ClassVar[tuple[str, ...]] = (".sqlite", ".sqlite3", ".db")
    format_id: ClassVar[str] = "sqlite"

    class Params(base.Params):
        path: str = Field(title=N_("File"), json_schema_extra={"widget": "file"})
        query: str = Field(title=N_("Query"), examples=["SELECT * FROM my_table"])
        dtype_backend: DtypeBackend = _dtype_backend_field()
        # --- advanced options ----------------------------------------------------------
        coerce_float: bool = Field(
            True,
            title=N_("Coerce numbers to float"),
            description=N_("Convert non-string, non-numeric objects (e.g. Decimal) to float."),
            json_schema_extra={"section": base.MORE_OPTIONS},
        )
        parse_dates: list[str] | None = Field(
            None,
            title=N_("Date columns"),
            description=N_("Comma-separated column names to parse as dates."),
            json_schema_extra={
                "placeholder": "date, created_at",
                "empty_as_none": True,
                "section": base.MORE_OPTIONS,
            },
        )
        dtype: dict[str, str] | str | None = Field(
            None,
            title=N_("Column types"),
            description=N_('Explicit dtype name or JSON map, e.g. {"id": "string"}.'),
            json_schema_extra={
                "widget": "nullable_json",
                "placeholder": '{"id": "string"}',
                "section": base.MORE_OPTIONS,
            },
        )

        @field_validator("dtype", mode="before")
        @classmethod
        def _clean_empty_str(cls, value: Any) -> Any:
            return _empty_str_to_none(value)

        @field_validator("parse_dates", mode="before")
        @classmethod
        def _clean_empty_list(cls, value: Any) -> Any:
            return _empty_list_to_none(value)

    @classmethod
    def _kwargs(cls, params: Params) -> dict[str, Any]:
        _args, kwargs = base.call_arguments(
            params, positional=(), always=("dtype_backend",), skip=("path", "query")
        )
        return kwargs

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        with contextlib.closing(_sqlite_connect(params.path)) as con:
            return pd.read_sql_query(params.query, con, **cls._kwargs(params))

    @classmethod
    def to_code(
        cls, params: Params, inputs: Sequence[str], output: str, *, con: str = "con"
    ) -> str:
        uri = f'pathlib.Path({base.literal(params.path)}).resolve().as_uri() + "?mode=ro"'
        connect = f"sqlite3.connect({uri}, uri=True)"
        opener = f"with contextlib.closing({connect}) as {con}:"
        if len(opener) > base.LINE_LENGTH:
            opener = f"with contextlib.closing(\n    {connect}\n) as {con}:"
        args = [base.literal(params.query), con]
        call = base.format_call("pd.read_sql_query", args, cls._kwargs(params), len(output) + 7)
        body = f"{con}.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)\n{output} = {call}"
        return f"{opener}\n{textwrap.indent(body, '    ')}"

    @classmethod
    def to_code_block(
        cls, params: Params, inputs: Sequence[str], output: str, used: set[str]
    ) -> str:
        con, i = "con", 2
        while con in used or con == output:
            con, i = f"con{i}", i + 1
        used.add(con)
        return cls.to_code(params, inputs, output, con=con)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        """The `with` block of `to_code`: pick out the values, then compare the regenerated code."""
        if not (
            isinstance(stmt, ast.With)
            and len(stmt.items) == 1
            and isinstance(con_var := stmt.items[0].optional_vars, ast.Name)
            and isinstance(closing := stmt.items[0].context_expr, ast.Call)
            and len(closing.args) == 1
            and isinstance(connect := closing.args[0], ast.Call)
            and connect.args
            and isinstance(uri := connect.args[0], ast.BinOp)
            and isinstance(as_uri := uri.left, ast.Call)
            and isinstance(as_uri.func, ast.Attribute)
            and isinstance(resolve := as_uri.func.value, ast.Call)
            and isinstance(resolve.func, ast.Attribute)
            and isinstance(path_call := resolve.func.value, ast.Call)
            and len(path_call.args) == 1
            and len(stmt.body) == 2  # noqa: PLR2004
            and (assign := base.assignment(stmt.body[1])) is not None
            and isinstance(value := assign[1], ast.Call)
            and base.dotted_name(value.func) == "pd.read_sql_query"
            and len(value.args) == 2  # noqa: PLR2004
        ):
            return None
        try:
            query = base.literal_value(value.args[0])
            path = base.literal_value(path_call.args[0])
            kwargs = {kw.arg: base.literal_value(kw.value) for kw in value.keywords if kw.arg}
        except ValueError:
            return None
        params = cls.Params(path=path, query=query, **kwargs)
        expected = ast.parse(cls.to_code(params, [], assign[0], con=con_var.id)).body[0]
        if ast.dump(expected) != ast.dump(stmt):
            return None
        return base.Match(params, (), assign[0])

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        """Only the first chunk of the query's rows is fetched (read-only, no ATTACH)."""
        uri = pathlib.Path(params.path).resolve().as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as con:
            con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
            chunks = pd.read_sql_query(
                params.query, con, chunksize=max(n, 1), **cls._kwargs(params)
            )
            first = next(iter(chunks), None)
        if first is None or first.empty:
            return None  # no rows: the full read builds the empty frame's types
        return first.head(n)


_NON_TABULAR_VEGA = frozenset({
    "annual-precip",
    "earthquakes",
    "graticule",
    "londonBoroughs",
    "londonTubeLines",
    "miserables",
    "us-10m",
    "volcano",
    "world-110m",
})


@dataclass(frozen=True, slots=True)
class VegaDatasetInfo:
    """Catalog entry for one tabular dataset from `vega_datasets`."""

    name: str
    is_local: bool
    file_format: str
    description: str


@functools.cache
def vega_catalog() -> tuple[VegaDatasetInfo, ...]:
    """Tabular datasets exposed by `vega_datasets` (bundled offline entries first)."""
    try:
        raw_info: dict[str, dict[str, Any]] = vega_datasets.core.Dataset._dataset_info
    except ImportError:
        return ()
    entries: list[VegaDatasetInfo] = []
    for name, meta in raw_info.items():
        fmt = str(meta.get("format", ""))
        if fmt not in {"csv", "tsv", "json"} or name in _NON_TABULAR_VEGA:
            continue
        desc = " ".join(str(meta.get("description") or "").split())
        entries.append(
            VegaDatasetInfo(
                name=name,
                is_local=bool(meta.get("is_local", False)),
                file_format=fmt,
                description=desc,
            )
        )
    entries.sort(key=lambda item: (not item.is_local, item.name))
    return tuple(entries)


class ReadVegaDataset(base.Op):
    """Load one of the built-in or online tabular datasets from `vega_datasets`."""

    id = "read_vega_dataset"
    title = _("Sample dataset (Vega)")
    description = _("Load a built-in or online sample dataset from Vega Datasets.")
    category = categories.SOURCE
    icon = "mdi.database-search-outline"
    n_inputs = 0
    imports = ("import vega_datasets",)
    requires = ("vega_datasets",)
    extra = "samples"

    class Params(base.Params):
        dataset: str = Field(
            "cars",
            title=N_("Dataset"),
            description=N_(
                "Name of the Vega sample dataset (e.g. cars, seattle-weather, stocks, airports)."
            ),
            min_length=1,
            json_schema_extra={"widget": "vega_dataset"},
        )
        dtype_backend: DtypeBackend = _dtype_backend_field()

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        result = vega_datasets.data(params.dataset)
        if not frames.is_frame(result):
            msg = f"{params.dataset!r} is not a tabular dataset"
            raise base.OpError(msg)
        return result.convert_dtypes(dtype_backend=params.dtype_backend)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        name = base.literal(params.dataset)
        backend = base.literal(params.dtype_backend)
        return f"{output} = vega_datasets.data({name}).convert_dtypes(dtype_backend={backend})"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "convert_dtypes"
            and isinstance(value.func.value, ast.Call)
            and base.dotted_name(value.func.value.func) == "vega_datasets.data"
            and len(value.func.value.args) == 1
            and not value.func.value.keywords
        ):
            return None
        try:
            dataset = base.literal_value(value.func.value.args[0])
            kwargs = {kw.arg: base.literal_value(kw.value) for kw in value.keywords if kw.arg}
        except ValueError:
            return None
        if not isinstance(dataset, str) or not set(kwargs) <= {"dtype_backend"}:
            return None
        return base.Match(cls.Params(dataset=dataset, **kwargs), (), output)


class InlineData(base.Op):
    """A small table typed in (or pasted) by the user, stored in the project."""

    id = "inline_data"
    title = _("Table data")
    description = _("A table given as columns of values.")
    category = categories.SOURCE
    icon = "mdi.table-edit"
    n_inputs = 0

    class Params(base.Params):
        data: dict[str, list[Any]] = Field(title=N_("Columns"))

        @field_validator("data", mode="before")
        @classmethod
        def _missing_to_none(cls, data: Any) -> Any:
            """NaN / pd.NA -> None (missing values in the generated literal)."""
            if not isinstance(data, dict):
                return data
            return {
                k: [
                    None if v is pd.NA or (isinstance(v, float) and math.isnan(v)) else v
                    for v in col
                ]
                if isinstance(col, list)
                else col
                for k, col in data.items()
            }

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        return pd.DataFrame(params.data).convert_dtypes(dtype_backend="pyarrow")

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        data = base.literal(params.data)
        return f'{output} = pd.DataFrame({data}).convert_dtypes(dtype_backend="pyarrow")'

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "convert_dtypes"
            and isinstance(value.func.value, ast.Call)
            and base.dotted_name(value.func.value.func) == "pd.DataFrame"
            and len(value.func.value.args) == 1
        ):
            return None
        try:
            data = base.literal_value(value.func.value.args[0])
        except ValueError:
            return None
        return base.Match(cls.Params(data=data), (), output)
