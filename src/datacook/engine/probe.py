"""Fast, bounded file probing and dialect auto-detection for DataCook readers.

Every prober operates on a bounded prefix (or file footer metadata for Parquet/Feather,
or read-only schema inspection for Excel/SQLite) so even multi-gigabyte files probe in a
few milliseconds without loading full datasets into memory.

Probers are conservative by design: standard files return default parameters so generated
code stays clean and idiomatic.
"""

import codecs
from collections import Counter
import contextlib
from dataclasses import dataclass
import io
import itertools
import math
import pathlib
import re
from typing import TYPE_CHECKING, Any, Literal
lazy import bz2
lazy from compression import zstd
lazy import csv
lazy import gzip
lazy import importlib.util
lazy import json
lazy import lzma
lazy import sqlite3
lazy import zipfile
lazy import zlib

lazy import openpyxl
lazy import pandas as pd
lazy import pyarrow as pa
lazy from pyarrow import ipc
lazy import pyarrow.parquet as pq


if TYPE_CHECKING:
    from collections.abc import Iterable


SAMPLE_BYTES = 65_536
JSON_SAMPLE_BYTES = 262_144
SAMPLE_LINES = 40
EXCEL_SAMPLE_ROWS = 30
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_COMMENT_MARKERS = ("#", "%", ";")

_EXTENSION_COMPRESSION: dict[str, str] = {
    ".gz": "gzip",
    ".bz2": "bz2",
    ".xz": "xz",
    ".zst": "zstd",
    ".zip": "zip",
}

_MAGIC_COMPRESSION: tuple[tuple[bytes, str], ...] = (
    (b"\x1f\x8b", "gzip"),
    (b"BZh", "bz2"),
    (b"\xfd7zXZ\x00", "xz"),
    (b"\x28\xb5\x2f\xfd", "zstd"),
    (b"PK\x03\x04", "zip"),
)

_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

_EURO_DEC_RE = re.compile(r"^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$")
_EURO_DOT_THOUS_DEC_RE = re.compile(r"^[+-]?\d{1,3}(\.\d{3})+,\d+$")
_EURO_DOT_THOUS_INT_RE = re.compile(r"^[+-]?\d{1,3}(\.\d{3})+$")
_EURO_SPACE_THOUS_DEC_RE = re.compile(r"^[+-]?\d{1,3}( \d{3})+,\d+$")
_DOT_DEC_RE = re.compile(r"^[+-]?\d+\.\d+(?:[eE][+-]?\d+)?$")
_US_THOUS_RE = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(?:\.\d+)?$")
_UNDERSCORE_THOUS_RE = re.compile(r"^[+-]?\d{1,3}(_\d{3})+(?:\.\d+)?$")
_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_ISO_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?Z?$")
"""A timestamp pandas parses the same way everywhere: ISO-8601 date and time, no offset."""
_NA_MARKERS = frozenset({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
})  # fmt: skip
_BOOL_VALUES = frozenset({"true", "false"})
_EXCEL_SEP_RE = re.compile(r"^sep=(.)$", re.IGNORECASE)


# --- detection result models -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CsvDetection:
    """Detected CSV dialect settings (`None` encoding = default UTF-8)."""

    encoding: str | None = None
    sep: str = ","
    decimal: str = "."
    thousands: str | None = None
    header: int | Literal["infer"] | None = "infer"
    comment: str | None = None
    skiprows: int | None = None
    quotechar: str = '"'
    escapechar: str | None = None
    doublequote: bool = True
    skipinitialspace: bool = False
    index_col: Literal[False] | None = None
    compression: str | None = "infer"
    timestamp_columns: tuple[str, ...] = ()
    """Columns whose sampled values are all ISO-8601 timestamps of one shape (e.g.
    `2024-05-01 13:45:00`, no UTC offsets): safe to parse as dates while reading."""
    text_columns: tuple[str, ...] = ()
    """Columns that `thousands` would turn into numbers although it separates no thousands in
    them (`01.02.2024`, IP addresses, version numbers): to be read as text."""


@dataclass(frozen=True, slots=True)
class JsonDetection:
    """Detected JSON layout settings."""

    encoding: str | None = None
    orient: Literal["split", "records", "index", "columns", "values", "table"] | None = None
    lines: bool = False
    compression: str | None = "infer"
    engine: Literal["ujson", "pyarrow"] = "ujson"
    """PyArrow for files with whole numbers that a 64-bit float cannot hold (long ids): the
    other engine rounds them in columns with missing values."""


@dataclass(frozen=True, slots=True)
class ExcelDetection:
    """Detected spreadsheet structure and sheet list."""

    sheet_names: tuple[str, ...] = ()
    sheet_name: str | int = 0
    header: int | None = 0
    skiprows: int | None = None
    engine: Literal["openpyxl", "calamine", "xlrd", "pyxlsb", "odf"] | None = None
    text_columns: tuple[str, ...] = ()
    """Columns with a number first and text further down (`number_then_text`): as text."""


@dataclass(frozen=True, slots=True)
class TabularFileDetection:
    """Metadata probed from columnar binary formats (Parquet / Feather)."""

    columns: tuple[str, ...] = ()
    num_rows: int | None = None
    has_index: bool = False
    """The file stores an index with content (a name, or other values than whole numbers):
    pandas reads it as the index, where no step finds it."""
    has_dictionaries: bool = False
    """Some columns are stored as dictionaries (categories of pandas, polars, R)."""


@dataclass(frozen=True, slots=True)
class SqliteDetection:
    """Tables/views probed from a SQLite database."""

    tables: tuple[str, ...] = ()
    query: str | None = None


# --- compression & encoding helpers ------------------------------------------------------


def detect_compression(raw_head: bytes) -> str | None:
    """Identify compression format from magic bytes (`None` if uncompressed)."""
    for magic, name in _MAGIC_COMPRESSION:
        if raw_head.startswith(magic):
            return name
    return None


def _effective_suffix(path: pathlib.Path) -> str:
    """File suffix ignoring trailing compression extension (e.g. `.tsv.gz` -> `.tsv`)."""
    suffixes = [s.lower() for s in path.suffixes]
    if len(suffixes) >= 2 and suffixes[-1] in _EXTENSION_COMPRESSION:  # noqa: PLR2004
        return suffixes[-2]
    return suffixes[-1] if suffixes else ""


def _read_zip_prefix(path: pathlib.Path, max_bytes: int) -> bytes:
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir() or info.filename.startswith("__MACOSX/"):
                continue
            with zf.open(info, "r") as member:
                return member.read(max_bytes)
    return b""


def read_binary_sample(  # noqa: PLR0911
    path: str | pathlib.Path, max_bytes: int = SAMPLE_BYTES
) -> tuple[bytes, str | None]:
    """Read up to `max_bytes` of (decompressed) content and return `(data, compression)`.

    `compression` is the detected compression algorithm name (`"gzip"`, `"bz2"`, `"xz"`,
    `"zstd"`, `"zip"`) or `None` when uncompressed.
    """
    file_path = pathlib.Path(path)
    with file_path.open("rb") as fh:
        head = fh.read(16)
        if not head:
            return b"", None
        comp = detect_compression(head)
        if comp is None:
            rest = fh.read(max(0, max_bytes - len(head)))
            return head + rest, None
    try:
        if comp == "gzip":
            with gzip.open(file_path, "rb") as fh:
                return fh.read(max_bytes), comp
        if comp == "bz2":
            with bz2.open(file_path, "rb") as fh:
                return fh.read(max_bytes), comp
        if comp == "xz":
            with lzma.open(file_path, "rb") as fh:
                return fh.read(max_bytes), comp
        if comp == "zstd":
            with zstd.open(file_path, "rb") as fh:
                return fh.read(max_bytes), comp
        if comp == "zip":
            return _read_zip_prefix(file_path, max_bytes), comp
    except (
        OSError,
        EOFError,
        zlib.error,
        lzma.LZMAError,
        zipfile.BadZipFile,
        zstd.ZstdError,
        RuntimeError,
        NotImplementedError,
    ):
        with file_path.open("rb") as fh:
            return fh.read(max_bytes), None
    return b"", None


def _compression_param(path: pathlib.Path, detected: str | None) -> str | None:
    """Return `"infer"` when extension inference matches, `None` if plain with compressed suffix."""
    inferred = _EXTENSION_COMPRESSION.get(path.suffix.lower())
    if detected is None:
        return None if inferred is not None else "infer"
    return "infer" if inferred == detected else detected


def _detect_bomless_utf16(raw: bytes) -> str | None:
    if len(raw) < 4:  # noqa: PLR2004
        return None
    even = raw[0::2]
    odd = raw[1::2]
    even_null = even.count(0) / len(even)
    odd_null = odd.count(0) / len(odd)
    even_len = len(raw) - (len(raw) % 2)
    if odd_null >= 0.4 and even_null < 0.05:  # noqa: PLR2004
        with contextlib.suppress(UnicodeDecodeError):
            raw[:even_len].decode("utf-16-le")
            return "utf-16-le"
    if even_null >= 0.4 and odd_null < 0.05:  # noqa: PLR2004
        with contextlib.suppress(UnicodeDecodeError):
            raw[:even_len].decode("utf-16-be")
            return "utf-16-be"
    return None


def detect_encoding(raw: bytes) -> str | None:  # noqa: PLR0911
    """Guess a file's text encoding from a raw byte prefix (`None` = standard UTF-8)."""
    if not raw:
        return None
    for bom, name in _BOMS:
        if raw.startswith(bom):
            return name
    if (utf16 := _detect_bomless_utf16(raw)) is not None:
        return utf16
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        # Handle a prefix that cut right through a multi-byte UTF-8 sequence at the end.
        if exc.reason == "unexpected end of data" and exc.start > 0:
            try:
                raw[: exc.start].decode("utf-8")
            except UnicodeDecodeError:
                pass
            else:
                return None
    else:
        return None
    # Windows-1252 assigns 0x80..0x9F to printable punctuation (e.g. euro sign, smart quotes).
    if any(0x80 <= b <= 0x9F for b in raw):  # noqa: PLR2004
        try:
            raw.decode("cp1252")
        except UnicodeDecodeError:
            pass
        else:
            return "cp1252"
    return "iso-8859-1"


def _decode_sample(raw: bytes, encoding: str | None) -> str:
    return raw.decode(encoding or "utf-8", errors="replace")


# --- CSV probing -------------------------------------------------------------------------


def _parse_csv_rows(
    text: str,
    sep: str,
    *,
    quotechar: str = '"',
    escapechar: str | None = None,
    doublequote: bool = True,
    skipinitialspace: bool = False,
    limit: int = SAMPLE_LINES,
) -> list[list[str]]:
    if sep == r"\s+":
        rows: list[list[str]] = []
        quote = re.escape(quotechar)
        token = re.compile(rf"{quote}((?:[^{quote}]|{quote}{quote})*){quote}(?!\S)|(\S+)")
        for line in text.splitlines():
            if line.strip():
                found = token.finditer(line)
                doubled = quotechar * 2
                rows.append([m[2] or m[1].replace(doubled, quotechar) for m in found])
                if len(rows) >= limit:
                    break
        return rows
    reader = csv.reader(
        io.StringIO(text),
        delimiter=sep,
        quotechar=quotechar,
        escapechar=escapechar,
        doublequote=doublequote,
        skipinitialspace=skipinitialspace,
    )
    rows = []
    try:
        for row in reader:
            if row and any(c.strip() for c in row):
                rows.append(row)
                if len(rows) >= limit:
                    break
    except csv.Error:
        pass
    return rows


def _detect_quoting(lines: list[str]) -> tuple[str, str | None, bool]:
    """Detect `(quotechar, escapechar, doublequote)` from sample lines."""
    sample = "\n".join(lines[:SAMPLE_LINES])
    dq_fields = len(re.findall(r'(?:^|[,;\t|])\s*"[^"\n]*"(?=\s*(?:[,;\t|]|$))', sample, re.M))
    sq_fields = len(re.findall(r"(?:^|[,;\t|])\s*'[^'\n]*'(?=\s*(?:[,;\t|]|$))", sample, re.M))
    quotechar = "'" if sq_fields > 0 and sq_fields > dq_fields * 2 else '"'

    escaped = f"\\{quotechar}"
    doubled = quotechar * 2
    unescaped_sample = re.sub(r"\\.", "", sample)
    if escaped in sample and doubled not in unescaped_sample:
        # Confirm backslash-quote appears inside a quoted region (not e.g. Windows path `"C:\"`).
        pattern = (
            r'"(?:[^"\\\n]|\\.)*\\"(?:[^"\\\n]|\\.)*"'
            if quotechar == '"'
            else r"'(?:[^'\\\n]|\\.)*\\'(?:[^'\\\n]|\\.)*'"
        )
        if re.search(pattern, sample):
            return quotechar, "\\", False
    return quotechar, None, True


def _row_counts(
    lines: list[str],
    sep: str,
    quotechar: str,
    escapechar: str | None,
    doublequote: bool,
) -> list[int]:
    rows = _parse_csv_rows(
        "\n".join(lines),
        sep,
        quotechar=quotechar,
        escapechar=escapechar,
        doublequote=doublequote,
    )
    return [len(r) for r in rows]


def _detect_delimiter(
    lines: list[str],
    suffix: str,
    *,
    quotechar: str = '"',
    escapechar: str | None = None,
    doublequote: bool = True,
) -> str:
    if not lines:
        return "\t" if suffix == ".tsv" else ","
    best_sep = ","
    best_score: tuple[int, int, float, int, int] = (-1, 0, 0.0, 0, 0)
    # Preference tie-breaker: TSV favors tab, otherwise comma -> semicolon -> tab -> pipe.
    order = ("\t", ",", ";", "|") if suffix == ".tsv" else CANDIDATE_DELIMITERS
    for rank, sep in enumerate(order):
        counts = _row_counts(lines, sep, quotechar, escapechar, doublequote)
        if not counts:
            continue
        # Score on the best suffix (allowing up to a short preamble of metadata lines).
        best_for_sep: tuple[int, int, float, int] = (-1, 0, 0.0, 0)
        max_skip = min(10, max(0, len(counts) - 2))
        for start in range(max_skip + 1):
            tail = counts[start:]
            if len(tail) < 2 and start > 0:  # noqa: PLR2004
                break
            mode_cols, mode_freq = Counter(tail).most_common(1)[0]
            if mode_cols < 2:  # noqa: PLR2004
                continue
            consistency = mode_freq / len(tail)
            consistent_flag = 1 if consistency >= 0.8 else 0  # noqa: PLR2004
            no_skip_flag = 1 if start == 0 else 0
            cand = (consistent_flag, no_skip_flag, round(consistency, 3), mode_cols)
            best_for_sep = max(best_for_sep, cand)
        if best_for_sep[0] < 0:
            continue
        score = (*best_for_sep, -rank)
        if score > best_score:
            best_score = score
            best_sep = sep
    if best_score[0] >= 0:
        return best_sep
    # Fallback: whitespace-separated tables when no standard delimiter splits columns.
    non_empty = [line for line in lines if line.strip()][:SAMPLE_LINES]
    if len(non_empty) >= 2:  # noqa: PLR2004
        space_rows = _parse_csv_rows(
            "\n".join(non_empty),
            " ",
            quotechar=quotechar,
            escapechar=escapechar,
            doublequote=doublequote,
        )
        has_multi_space = any("" in r for r in space_rows)
        if space_rows and not has_multi_space:
            space_counts = [len(r) for r in space_rows]
            mode_cols, mode_freq = Counter(space_counts).most_common(1)[0]
            if mode_cols >= 2 and mode_freq / len(space_counts) >= 0.9:  # noqa: PLR2004
                return " "
        ws_counts = [len(re.split(r"\s+", line.strip())) for line in non_empty]
        if ws_counts:
            mode_cols, mode_freq = Counter(ws_counts).most_common(1)[0]
            if mode_cols >= 2 and mode_freq / len(ws_counts) >= 0.9:  # noqa: PLR2004
                return r"\s+"
    return "\t" if suffix == ".tsv" else ","


def _detect_comment_rows(
    raw_lines: list[str],
    sep: str,
    *,
    quotechar: str = '"',
    escapechar: str | None = None,
    doublequote: bool = True,
) -> int | None:
    """Count physical lines before the table, including blanks in a comment preamble.

    A pandas `comment` character also cuts unquoted values, even past the sampled prefix.
    Only skip the lines we saw.
    """
    positions = [i for i, line in enumerate(raw_lines) if line.strip()][:SAMPLE_LINES]
    non_empty = [raw_lines[i] for i in positions]
    if len(non_empty) < 2:  # noqa: PLR2004
        return None
    for char in _COMMENT_MARKERS:
        if char == sep:
            continue
        leading = 0
        for line in non_empty:
            if line.lstrip().startswith(char):
                leading += 1
            else:
                break
        if leading == 0 or leading >= len(non_empty):
            continue
        data_lines = non_empty[leading:]
        data_counts = _row_counts(data_lines, sep, quotechar, escapechar, doublequote)
        if not data_counts:
            continue
        data_cols = Counter(data_counts).most_common(1)[0][0]
        if data_cols < 2:  # noqa: PLR2004
            continue
        # Full-width lines right above the data (`#id,name,val`) are the header, not comments.
        start = leading
        while start and _row_counts(
            [non_empty[start - 1]], sep, quotechar, escapechar, doublequote
        ) == [data_cols]:
            start -= 1
        return positions[start] if start else None
    return None


def _skip_comment_block(
    lines: list[str], quotechar: str, escapechar: str | None, doublequote: bool
) -> list[str]:
    """The lines after a possible comment block, to detect the delimiter on.

    A leading `;` can also be the header of a table whose first column has no name (pandas
    writes its index like this: `;a;b`): right above the data, with as many `;` columns.
    Two columns are not enough to tell it from `; text`, so then no space may follow.
    """

    def first_without(markers: tuple[str, ...]) -> int:
        return next((i for i, s in enumerate(lines) if not s.lstrip().startswith(markers)), 0)

    start = first_without(_COMMENT_MARKERS)
    header = lines[start - 1] if start else ""
    if header.startswith(";"):
        counts = _row_counts(lines[start:], ";", quotechar, escapechar, doublequote)
        columns = Counter(counts).most_common(1)[0][0] if counts else 0
        same = _row_counts([header], ";", quotechar, escapechar, doublequote) == [columns]
        if same and (columns > 2 or not header[1:2].isspace()):  # noqa: PLR2004
            start -= 1
    return lines[start:]


def _detect_skiprows(  # noqa: PLR0911
    raw_lines: list[str],
    sep: str,
    *,
    quotechar: str = '"',
    escapechar: str | None = None,
    doublequote: bool = True,
) -> int | None:
    """Detect leading uncommented metadata/title lines before the main table block."""
    if len(raw_lines) < 3 or sep == r"\s+":  # noqa: PLR2004
        return None
    line_cols: list[tuple[int, int]] = []  # (physical_line_index, col_count)
    cells: dict[int, list[str]] = {}
    for idx, line in enumerate(raw_lines[:SAMPLE_LINES]):
        if not line.strip():
            continue
        parsed = _parse_csv_rows(
            line,
            sep,
            quotechar=quotechar,
            escapechar=escapechar,
            doublequote=doublequote,
            limit=1,
        )
        if parsed:
            line_cols.append((idx, len(parsed[0])))
            cells[idx] = parsed[0]
    if len(line_cols) < 3:  # noqa: PLR2004
        return None
    counts = [c for _idx, c in line_cols]
    mode_cols, mode_freq = Counter(counts).most_common(1)[0]
    if mode_cols < 2 or mode_freq < 2:  # noqa: PLR2004
        return None
    # Find the first non-empty line with `mode_cols` columns.
    first_table_pos = next((i for i, (_idx, c) in enumerate(line_cols) if c == mode_cols), 0)
    if first_table_pos == 0 or first_table_pos > 15:  # noqa: PLR2004
        return None
    preamble = line_cols[:first_table_pos]
    table = line_cols[first_table_pos:]
    if len(table) < 2:  # noqa: PLR2004
        return None
    table_consistent = sum(1 for _idx, c in table if c in (mode_cols, mode_cols + 1)) / len(table)
    if table_consistent < 0.85:  # noqa: PLR2004
        return None
    if all(c < mode_cols for _idx, c in preamble):
        # Do not skip lines that appear to be a multiline quoted header record.
        for phys_idx, _c in preamble:
            line = raw_lines[phys_idx]
            if line.count(quotechar) % 2 == 1:
                return None
        # A header line of its own width: pandas takes the unnamed first column as the index.
        header_idx, width = preamble[-1]
        if (
            width == mode_cols - 1
            and table[0][0] == header_idx + 1
            and all(c < width for _idx, c in preamble[:-1])
            and all(cell.strip() for cell in cells[header_idx])
            and _is_narrow_header(cells[header_idx], [cells[idx] for idx, _c in table])
        ):
            return header_idx or None
        return table[0][0]
    return None


def _detect_trailing_delimiter(rows: list[list[str]]) -> bool:
    """Detect data rows with a trailing empty field (`header=N`, `data=N+1` ending in `""`)."""
    if len(rows) < 2:  # noqa: PLR2004
        return False
    header_len = len(rows[0])
    if header_len < 2:  # noqa: PLR2004
        return False
    data = rows[1:]
    trailing = sum(1 for r in data if len(r) == header_len + 1 and r[-1] == "")
    return trailing >= 1 and trailing / len(data) >= 0.8  # noqa: PLR2004


def _has_unquoted_space_before_quote(line: str, sep: str, quotechar: str) -> bool:
    """True if `sep + ' ' + quotechar` occurs outside of an already-open quoted field."""
    in_quote = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_quote:
            if ch == quotechar:
                if i + 1 < n and line[i + 1] == quotechar:
                    i += 2
                    continue
                in_quote = False
            i += 1
            continue
        if ch == sep and i + 2 < n and line[i + 1] == " " and line[i + 2] == quotechar:
            return True
        if ch == quotechar:
            in_quote = True
        i += 1
    return False


def _detect_skipinitialspace(
    raw_lines: list[str],
    sep: str,
    quotechar: str,
    *,
    escapechar: str | None = None,
    doublequote: bool = True,
) -> bool:
    """Detect consistent single-space padding right after `sep` (e.g. `a, b, c`)."""
    if sep in (" ", r"\s+") or len(raw_lines) < 2:  # noqa: PLR2004
        return False
    rows = _parse_csv_rows(
        "\n".join(raw_lines[:SAMPLE_LINES]),
        sep,
        quotechar=quotechar,
        escapechar=escapechar,
        doublequote=doublequote,
    )
    if len(rows) < 2:  # noqa: PLR2004
        return False
    # Check both unquoted leading spaces and space-before-quote patterns in raw lines.
    after_sep_cells = 0
    leading_space_cells = 0
    for row in rows:
        for cell in row[1:]:
            if not cell:
                continue
            after_sep_cells += 1
            if cell.startswith(" "):
                leading_space_cells += 1
    if after_sep_cells >= 2 and leading_space_cells / after_sep_cells >= 0.8:  # noqa: PLR2004
        return True
    # Space immediately before a quoted field (e.g. `1, "hello"`): csv.reader keeps the quote.
    quoted_with_space = sum(
        1
        for line in raw_lines[:SAMPLE_LINES]
        if _has_unquoted_space_before_quote(line, sep, quotechar)
    )
    return quoted_with_space >= 2  # noqa: PLR2004


def _detect_decimal(  # noqa: PLR0911
    rows: list[list[str]], sep: str, *, has_header: bool = True
) -> tuple[str, str | None]:
    """Detect decimal and thousands separators from numeric cells."""
    data_rows = rows[1:] if has_header and len(rows) >= 2 else rows  # noqa: PLR2004
    if not data_rows:
        return ".", None
    euro_dec = 0
    euro_dot_thous = 0
    euro_dot_thous_ints = 0
    euro_space_thous = 0
    dot_dec = 0
    dot_zeros = 0
    us_comma_thous = 0
    underscore_thous = 0
    for row in data_rows:
        for cell in row:
            val = cell.strip()
            if not val:
                continue
            if sep != "," and _EURO_DOT_THOUS_DEC_RE.match(val):
                euro_dec += 1
                euro_dot_thous += 1
            elif sep != "," and _EURO_SPACE_THOUS_DEC_RE.match(val):
                euro_dec += 1
                euro_space_thous += 1
            elif sep != "," and _EURO_DEC_RE.match(val):
                euro_dec += 1
            elif _US_THOUS_RE.match(val):
                us_comma_thous += 1
                if "." in val:
                    dot_dec += 1
            elif _UNDERSCORE_THOUS_RE.match(val):
                underscore_thous += 1
                if "." in val:
                    dot_dec += 1
            elif sep != "," and _EURO_DOT_THOUS_INT_RE.match(val):
                euro_dot_thous_ints += 1
            elif _DOT_DEC_RE.match(val):
                dot_dec += 1
                if re.fullmatch(r"[+-]?0\.0+", val):
                    dot_zeros += 1
    # A column of 0.0 should not outweigh explicit amounts such as 1.234,56.
    if euro_dot_thous:
        dot_dec -= dot_zeros
    if sep != "," and euro_dec > 0 and euro_dec > dot_dec:
        if euro_dot_thous > 0 or euro_dot_thous_ints > 0:
            return ",", "."
        if euro_space_thous > 0:
            return ",", " "
        return ",", None
    if us_comma_thous > 0 and us_comma_thous > euro_dec:
        return ".", ","
    if underscore_thous > 0:
        return ".", "_"
    return ".", None


def _check_thousands(
    rows: list[list[str]], header: int | str | None, decimal: str, thousands: str, *, partial: bool
) -> tuple[str | None, tuple[str, ...]]:
    """The thousands separator (None: do not use it) and the columns to read as text with it.

    pandas removes the separator wherever that leaves a number, not only between groups of
    three digits: `01.02.2024` becomes 1022024. Columns with such cells are read as text, also
    those that hold other text (pandas infers the types of a large file part by part). This
    takes a unique column name. The separator is dropped if a column without one would become
    numbers throughout, or if no column needs the separator. With only part of the file,
    require evidence for the separator in the column itself.
    """
    sep, point = re.escape(thousands), re.escape(decimal)
    tail = rf"(?:{point}\d*)?(?:[eE][+-]?\d+)?"
    number = re.compile(
        rf"[+-]?(?:\d+{tail}|{point}\d+(?:[eE][+-]?\d+)?|inf|infinity)", re.IGNORECASE
    )
    group = r"\d{2,3}" if thousands == "," else r"\d{3}"  # also Indian lakhs: 12,34,567
    # `0.0` is 0 with and without the separator, and so is `0.000,00`.
    zeros = rf"0{sep}0+|0(?:{sep}000)+{point}0*"
    grouped = re.compile(rf"[+-]?(?:[1-9]\d{{0,2}}(?:{sep}{group})*{sep}\d{{3}}{tail}|{zeros})")
    data = rows if header is None else rows[1:]
    names = [name or f"Unnamed: {i}" for i, name in enumerate(rows[0])]  # as pandas names them
    if header is None or any(len(row) > len(names) for row in data):
        names = []  # no header row, or the first column is the index
    in_use = False
    text: list[str] = []
    for i, column in enumerate(itertools.zip_longest(*data, fillvalue="")):
        cells = [cell for value in column if (cell := value.strip()) not in _NA_MARKERS]
        numbers = [cell for cell in cells if number.fullmatch(cell.replace(thousands, ""))]
        separated = [cell for cell in numbers if thousands in cell]
        if not separated:
            continue
        # A lone 1.000 among text or only 0.000 in the sample cannot establish the
        # column's format. Otherwise pandas can turn a later 0.500 into 500.
        ambiguous = partial and (
            len(numbers) != len(cells)
            or (
                all(cell.lstrip("+-").startswith("0") for cell in separated)
                and not any(decimal in cell for cell in numbers)
            )
        )
        if not ambiguous and all(grouped.fullmatch(cell) for cell in separated):
            in_use = True
        elif i < len(names) and names.count(names[i]) == 1:
            text.append(names[i])
        elif ambiguous or len(numbers) == len(cells):
            return None, ()
    return (thousands, tuple(text)) if in_use else (None, ())


def _is_data_like_cell(cell: str) -> bool:
    """True when `cell` looks unmistakably like a typed data value rather than a column header."""
    val = cell.strip()
    if not val:
        return False
    return bool(_NUMERIC_RE.match(val) or _ISO_DATE_RE.match(val) or val.lower() in _BOOL_VALUES)


def _cell_kind(cell: Any) -> str | None:
    """`"year"`, `"number"`, `"bool"` or `"date"` of a data-like cell, else None."""
    if not _cell_is_data_value(cell):
        return None
    text = str(cell).strip()
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if not isinstance(cell, (int, float)) and not _NUMERIC_RE.match(text):
        return "date"
    return "year" if re.fullmatch(r"(?:19|20)\d\d", text) else "number"


def _is_narrow_header(header: list[Any], rows: list[list[Any]]) -> bool:
    """Whether a line with fewer cells than the `rows` right below it holds their names.

    Else it is a title or metadata line. The names are unique and no values, and the first
    row is data: it has a number, a date or true / false in a column that goes on like that
    (not so the years or months of a header row above other values). One name alone counts
    only if the first row would be taken for the header otherwise.
    """
    names = [str(v).strip() for v in header if not _cell_is_empty(v)]
    first, *others = rows
    if (
        not names
        or len(set(names)) < len(names)
        or any(_cell_is_data_value(v) for v in header)
        or (len(names) == 1 and all(_cell_is_data_value(v) for v in first))
    ):
        return False
    for i, cell in enumerate(first):
        if (kind := _cell_kind(cell)) is None:
            continue
        below = next((row[i] for row in others if i < len(row) and not _cell_is_empty(row[i])), "")
        goes_on = _cell_kind(below) == kind or (kind == "number" and _cell_kind(below) == "year")
        if goes_on or _cell_is_empty(below):
            return True
    return False


def _detect_header(rows: list[list[str]]) -> int | Literal["infer"] | None:
    """Return `None` only when row 0 is unmistakably data values rather than column names."""
    if len(rows) < 2:  # noqa: PLR2004
        return "infer"
    first = [c.strip() for c in rows[0]]
    if not first or not all(first):
        return "infer"
    if all(_is_data_like_cell(c) for c in first):
        return None
    return "infer"


def _detect_timestamp_columns(rows: list[list[str]], header: int | str | None) -> tuple[str, ...]:
    """Header names of the columns whose sampled values are all ISO timestamps of one shape.

    One shape (the same text with every digit replaced) means one format, which pandas
    infers from the first value; missing-value markers are skipped. Columns with a UTC
    offset are left out (mixed offsets, e.g. across DST, make pandas keep the text).
    """
    if header != "infer" or len(rows) < 2:  # noqa: PLR2004
        return ()
    names = rows[0]
    if len(set(names)) < len(names):
        return ()
    # one name less than the data has columns: the first column is the index
    offset = int(max(map(len, rows[1:])) == len(names) + 1)
    found = []
    for i, name in enumerate(names, offset):
        values = [r[i].strip() for r in rows[1:] if i < len(r)]
        values = [v for v in values if v not in _NA_MARKERS]
        if not name.strip() or not values:
            continue
        if all(_ISO_TIMESTAMP_RE.match(v) for v in values) and (
            len({re.sub(r"\d", "0", v) for v in values}) == 1
        ):
            found.append(name)
    return tuple(found)


def detect_csv(
    path: str | pathlib.Path, *, sample: tuple[bytes, str | None] | None = None
) -> CsvDetection:
    """Inspect the beginning of a CSV/TSV/TXT file (compressed or plain) and suggest options.

    `sample`: the file's `read_binary_sample(path)` if the caller has read it already (it
    is used up to `SAMPLE_BYTES`).
    """
    file_path = pathlib.Path(path)
    try:
        raw, detected_comp = sample or read_binary_sample(file_path, SAMPLE_BYTES)
    except OSError:
        return CsvDetection()
    raw = raw[:SAMPLE_BYTES]
    if not raw:
        return CsvDetection()
    compression = _compression_param(file_path, detected_comp)
    encoding = detect_encoding(raw)
    text = _decode_sample(raw, encoding)
    raw_lines = text.splitlines()
    # Drop the last line when the prefix likely truncated mid-line.
    dropped_last = len(raw_lines) > 2 and not text.endswith(("\n", "\r"))  # noqa: PLR2004
    if dropped_last:
        raw_lines = raw_lines[:-1]
    if not any(line.strip() for line in raw_lines):
        return CsvDetection(encoding=encoding, compression=compression)

    suffix = _effective_suffix(file_path)

    # Check Excel's `sep=;` first-line directive.
    excel_sep: str | None = None
    base_skip = 0
    if raw_lines and (m := _EXCEL_SEP_RE.match(raw_lines[0].strip())):
        excel_sep = m.group(1)
        base_skip = 1
        raw_lines = raw_lines[1:]

    non_empty = [line for line in raw_lines if line.strip()][:SAMPLE_LINES]
    quotechar, escapechar, doublequote = _detect_quoting(non_empty)

    comment_rows = None
    skiprows: int | None = base_skip or None

    if excel_sep is not None:
        sep = excel_sep
    else:
        # Try without the possible preamble first. A leading `;` can otherwise win
        # as a delimiter when the same marker also appears in the data.
        sep = _detect_delimiter(
            _skip_comment_block(non_empty, quotechar, escapechar, doublequote),
            suffix,
            quotechar=quotechar,
            escapechar=escapechar,
            doublequote=doublequote,
        )
        comment_rows = _detect_comment_rows(
            raw_lines,
            sep,
            quotechar=quotechar,
            escapechar=escapechar,
            doublequote=doublequote,
        )
        if comment_rows is None:
            sep = _detect_delimiter(
                non_empty,
                suffix,
                quotechar=quotechar,
                escapechar=escapechar,
                doublequote=doublequote,
            )

    if comment_rows is not None:
        skiprows = comment_rows
        active_lines = raw_lines[comment_rows:]
    else:
        active_lines = raw_lines
        prelim_rows = _parse_csv_rows(
            "\n".join(active_lines[:SAMPLE_LINES]),
            sep,
            quotechar=quotechar,
            escapechar=escapechar,
            doublequote=doublequote,
        )
        if not _detect_trailing_delimiter(prelim_rows):
            extra_skip = _detect_skiprows(
                active_lines,
                sep,
                quotechar=quotechar,
                escapechar=escapechar,
                doublequote=doublequote,
            )
            if extra_skip is not None:
                skiprows = base_skip + extra_skip
                active_lines = active_lines[extra_skip:]

    skipinitialspace = _detect_skipinitialspace(
        active_lines, sep, quotechar, escapechar=escapechar, doublequote=doublequote
    )
    rows = _parse_csv_rows(
        "\n".join(active_lines[:SAMPLE_LINES]),
        sep,
        quotechar=quotechar,
        escapechar=escapechar,
        doublequote=doublequote,
        skipinitialspace=skipinitialspace,
    )

    first = next((line for line in active_lines if line.strip(" ")), "")
    if len(sep) == 1 and sep in first and not first.replace(sep, "").strip():
        rows.insert(0, first.split(sep))  # `;;`: pandas takes it as a header without names
    if rows and "\r\n" in text and not re.search(r"(?<!\r)\n", text):
        rows[0] = [name.replace("\n", "\r\n") for name in rows[0]]  # inside quotes, as in the file

    index_col: Literal[False] | None = None
    if _detect_trailing_delimiter(rows):
        index_col = False
        rows = [rows[0], *(r[:-1] if len(r) == len(rows[0]) + 1 else r for r in rows[1:])]

    header = _detect_header(rows)
    decimal, thousands = _detect_decimal(rows, sep, has_header=header is not None)
    text_columns: tuple[str, ...] = ()
    if thousands is not None:
        partial = dropped_last or len(raw) >= SAMPLE_BYTES or len(active_lines) > SAMPLE_LINES
        thousands, text_columns = _check_thousands(
            rows, header, decimal, thousands, partial=partial
        )
    return CsvDetection(
        encoding=encoding,
        sep=sep,
        decimal=decimal,
        thousands=thousands,
        header=header,
        skiprows=skiprows,
        quotechar=quotechar,
        escapechar=escapechar,
        doublequote=doublequote,
        skipinitialspace=skipinitialspace,
        index_col=index_col,
        compression=compression,
        timestamp_columns=_detect_timestamp_columns(rows, header),
        text_columns=text_columns,
    )


# --- JSON probing ------------------------------------------------------------------------


def _is_jsonl(text: str, suffix: str, *, truncated: bool = False) -> bool:  # noqa: PLR0911
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if truncated and len(raw_lines) >= 2 and not text.endswith(("\n", "\r")):  # noqa: PLR2004
        raw_lines = raw_lines[:-1]
    lines = raw_lines
    if not lines:
        return suffix in {".jsonl", ".ndjson"}
    if len(lines) == 1:
        if suffix in {".jsonl", ".ndjson"} or truncated:
            try:
                obj = json.loads(lines[0])
            except ValueError:
                return False
            return isinstance(obj, (dict, list))
        return False
    # Check if the first several lines each parse independently as JSON objects/arrays.
    parsed = 0
    for line in lines[:10]:
        try:
            obj = json.loads(line)
        except ValueError:
            return False
        if not isinstance(obj, (dict, list)):
            return False
        parsed += 1
    return parsed >= 2  # noqa: PLR2004


def _is_seq_int_keys(keys: list[str]) -> bool:
    if not keys:
        return False
    try:
        nums = [int(k) for k in keys]
    except ValueError:
        return False
    return nums == list(range(len(nums))) or (len(nums) >= 2 and nums == sorted(nums))  # noqa: PLR2004


def _type_homogeneity(groups: list[list[Any]]) -> float:
    """Average fraction of non-null values sharing the dominant type per group."""
    scores: list[float] = []
    for values in groups:
        types = [type(v) for v in values if v is not None]
        if not types:
            continue
        top = Counter(types).most_common(1)[0][1]
        scores.append(top / len(types))
    return sum(scores) / len(scores) if scores else 0.0


def _classify_json_dict(  # noqa: PLR0911
    entries: dict[str, Any],
) -> Literal["split", "index", "columns", "table"] | None:
    keys = set(entries)
    if (
        keys <= {"schema", "data"}
        and "schema" in entries
        and isinstance(entries["schema"], dict)
        and "fields" in entries["schema"]
        and ("data" not in entries or isinstance(entries["data"], list))
    ):
        return "table"
    if (
        keys <= {"columns", "index", "data"}
        and "columns" in entries
        and isinstance(entries["columns"], list)
        and ("data" not in entries or isinstance(entries["data"], list))
    ):
        return "split"
    if not entries:
        return None
    values = list(entries.values())
    if all(isinstance(v, dict) for v in values):
        outer_keys = list(entries)
        inner_key_sets = [list(v) for v in values if v]
        if not inner_key_sets:
            return None
        first_inner = inner_key_sets[0]
        outer_seq = _is_seq_int_keys(outer_keys)
        inner_seq = _is_seq_int_keys(first_inner)
        if outer_seq and not inner_seq:
            return "index"
        if inner_seq and not outer_seq:
            return "columns"
        # Compare type homogeneity along outer keys (columns) vs inner keys (index).
        by_outer = [list(v.values()) for v in values]
        all_inner_keys = list(dict.fromkeys(k for v in values for k in v))
        by_inner = [[v.get(k) for v in values if k in v] for k in all_inner_keys]
        outer_h = _type_homogeneity(by_outer)
        inner_h = _type_homogeneity(by_inner)
        if inner_h > outer_h + 0.15:
            return "index"
        return "columns"
    if all(isinstance(v, list) for v in values):
        return "columns"
    return None


def _probe_json_prefix(  # noqa: PLR0911
    text: str,
) -> Literal["split", "records", "index", "columns", "values", "table"] | None:
    """Inspect the root JSON value using bounded decoding (handles truncated large files)."""
    decoder = json.JSONDecoder()
    idx = 0
    length = len(text)
    while idx < length and text[idx].isspace():
        idx += 1
    if idx >= length:
        return None
    # Fast path: whole sample is valid JSON.
    try:
        root = json.loads(text)
    except ValueError:
        root = None
    if isinstance(root, list):
        if not root:
            return "records"
        if isinstance(root[0], dict):
            return "records"
        if isinstance(root[0], list):
            return "values"
        return None
    if isinstance(root, dict):
        return _classify_json_dict(root)

    # Truncated large file: inspect leading elements/entries with `raw_decode`.
    first = text[idx]
    idx += 1
    while idx < length and text[idx].isspace():
        idx += 1
    if idx >= length:
        return None
    if first == "[":
        try:
            elem, _ = decoder.raw_decode(text, idx)
        except ValueError:
            return None
        if isinstance(elem, dict):
            return "records"
        if isinstance(elem, list):
            return "values"
        return None
    if first == "{":
        entries: dict[str, Any] = {}
        for _ in range(20):
            while idx < length and text[idx] in " \t\r\n,":
                idx += 1
            if idx >= length or text[idx] == "}":
                break
            try:
                key, idx = decoder.raw_decode(text, idx)
            except ValueError:
                break
            if not isinstance(key, str):
                break
            while idx < length and text[idx].isspace():
                idx += 1
            if idx >= length or text[idx] != ":":
                break
            idx += 1
            while idx < length and text[idx].isspace():
                idx += 1
            try:
                val, idx = decoder.raw_decode(text, idx)
            except ValueError:
                # Key like `"data": [...]` truncated mid-array: inspect first token.
                if key in ("data", "columns", "index") and idx < length and text[idx] == "[":
                    entries[key] = []
                break
            entries[key] = val
        return _classify_json_dict(entries)
    return None


_LONG_INTEGER = re.compile(r'(?<![\w.+\-"])-?\d{16,19}(?![\w.+\-"])')


def _json_engine(
    text: str, encoding: str | None, compression: str | None
) -> Literal["ujson", "pyarrow"]:
    """`JsonDetection.engine` for the sample `text` (PyArrow reads UTF-8 only)."""
    if encoding is not None or compression in ("xz", "zip"):
        return "ujson"
    numbers = [int(number) for number in _LONG_INTEGER.findall(text)]
    if any(not -(2**63) <= n < 2**63 for n in numbers):
        return "ujson"  # PyArrow reads 64-bit integers only
    return "pyarrow" if any(int(float(n)) != n for n in numbers) else "ujson"


def detect_json(
    path: str | pathlib.Path, *, sample: tuple[bytes, str | None] | None = None
) -> JsonDetection:
    """Inspect a JSON / JSONL / NDJSON file (compressed or plain) and suggest reader options.

    `sample`: the file's `read_binary_sample(path)` if the caller has read it already (it
    is used up to `JSON_SAMPLE_BYTES`).
    """
    file_path = pathlib.Path(path)
    try:
        raw, detected_comp = sample or read_binary_sample(file_path, JSON_SAMPLE_BYTES)
    except OSError:
        return JsonDetection()
    raw = raw[:JSON_SAMPLE_BYTES]
    if not raw:
        return JsonDetection()
    compression = _compression_param(file_path, detected_comp)
    encoding = detect_encoding(raw)
    text = _decode_sample(raw, encoding)
    suffix = _effective_suffix(file_path)
    if _is_jsonl(text, suffix, truncated=len(raw) >= JSON_SAMPLE_BYTES):
        return JsonDetection(
            encoding=encoding,
            orient="records",
            lines=True,
            compression=compression,
            engine=_json_engine(text, encoding, detected_comp),
        )
    orient = _probe_json_prefix(text)
    return JsonDetection(
        encoding=encoding,
        orient=orient,
        lines=False,
        compression=compression,
        engine=_json_engine(text, encoding, detected_comp) if orient == "records" else "ujson",
    )


# --- Excel / Spreadsheet probing ---------------------------------------------------------


type ExcelEngineName = Literal["openpyxl", "calamine", "xlrd", "pyxlsb", "odf"]

EXCEL_ENGINE_MODULES: dict[ExcelEngineName, str] = {
    "openpyxl": "openpyxl",
    "calamine": "python_calamine",
    "xlrd": "xlrd",
    "pyxlsb": "pyxlsb",
    "odf": "odf",
}

_EXCEL_SUFFIX_ENGINES: dict[str, tuple[ExcelEngineName, ...]] = {
    ".xlsx": ("openpyxl", "calamine"),
    ".xlsm": ("openpyxl", "calamine"),
    ".xls": ("xlrd", "calamine"),
    ".xlsb": ("pyxlsb", "calamine"),
    ".ods": ("odf", "calamine"),
}


def available_excel_engines() -> tuple[ExcelEngineName, ...]:
    """Return pandas Excel engine names whose backing package is importable."""
    return tuple(
        engine
        for engine, module in EXCEL_ENGINE_MODULES.items()
        if importlib.util.find_spec(module) is not None
    )


def choose_excel_engine(
    path: str | pathlib.Path,
) -> tuple[ExcelEngineName | None, bool]:
    """Return `(engine_param, is_available)` for `path`.

    `engine_param` is `None` when pandas' default engine for the suffix is installed (so
    generated code omits `engine=...`), or an explicit fallback like `"calamine"` or
    `"openpyxl"` (when a `.xls` file is actually ZIP/OOXML).
    """
    file_path = pathlib.Path(path)
    suffix = file_path.suffix.lower()
    installed = set(available_excel_engines())
    # Handle `.xls` files that are actually `.xlsx` (OOXML ZIP).
    if suffix == ".xls":
        with contextlib.suppress(OSError), file_path.open("rb") as fh:
            if fh.read(4) == b"PK\x03\x04":
                if "openpyxl" in installed:
                    return "openpyxl", True
                if "calamine" in installed:
                    return "calamine", True
    preferred = _EXCEL_SUFFIX_ENGINES.get(suffix, ("openpyxl", "calamine"))
    for idx, eng in enumerate(preferred):
        if eng in installed:
            if idx == 0:
                return None, True
            return eng, True
    return None, False


def _cell_is_empty(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return not val.strip()
    return isinstance(val, float) and math.isnan(val)


def _cell_is_data_value(val: Any) -> bool:
    if _cell_is_empty(val):
        return False
    if isinstance(val, (int, float, bool)):
        return True
    if isinstance(val, str):
        return _is_data_like_cell(val)
    # datetime / date / Timestamp objects from openpyxl or pandas
    return hasattr(val, "year") and hasattr(val, "month")


def _analyze_sheet_rows(rows: list[list[Any]]) -> tuple[int | None, int | None]:
    """Infer `(skiprows, header)` from the first rows of a spreadsheet sheet."""
    indexed: list[tuple[int, list[Any], int]] = []  # (row_idx, row, non_empty_count)
    for idx, row in enumerate(rows):
        non_empty = sum(1 for v in row if not _cell_is_empty(v))
        if non_empty > 0:
            indexed.append((idx, row, non_empty))
    if not indexed:
        return None, 0

    skiprows: int | None = None
    first_row_idx, first_row, _ = indexed[0]
    if len(indexed) >= 3:  # noqa: PLR2004
        widths = [w for _i, _r, w in indexed]
        mode_w, mode_freq = Counter(widths).most_common(1)[0]
        if mode_w >= 2 and mode_freq >= 2:  # noqa: PLR2004
            start_pos = next((p for p, (_i, _r, w) in enumerate(indexed) if w == mode_w), 0)
            if 0 < start_pos <= 15:  # noqa: PLR2004
                preamble = indexed[:start_pos]
                table = indexed[start_pos:]
                # Keep a single-row header with one blank cell (e.g. pandas default to_excel index).
                is_sparse_header = False
                if len(preamble) == 1:
                    p_idx, p_row, p_w = preamble[0]
                    p_cells = [v for v in p_row if not _cell_is_empty(v)]
                    adjacent = table[0][0] == p_idx + 1
                    has_leading_blank = bool(p_row) and _cell_is_empty(p_row[0])
                    if (
                        adjacent
                        and p_w >= mode_w - 1
                        and (p_w >= 2 or has_leading_blank)  # noqa: PLR2004
                        and p_cells
                        and not any(_cell_is_data_value(v) for v in p_cells)
                    ):
                        is_sparse_header = True
                p_idx, p_row, p_w = preamble[-1]
                if (
                    not is_sparse_header
                    and p_w >= 2  # noqa: PLR2004
                    and table[0][0] == p_idx + 1
                    and all(w < p_w for _i, _r, w in preamble[:-1])
                    and _is_narrow_header(p_row, [r for _i, r, _w in table])
                ):
                    # more columns without a name: the title lines above it are skipped
                    is_sparse_header = True
                    first_row_idx, first_row = p_idx, p_row
                    indexed = indexed[start_pos - 1 :]
                if (
                    not is_sparse_header
                    and len(table) >= 2  # noqa: PLR2004
                    and all(w < mode_w for _i, _r, w in preamble)
                ):
                    skiprows = table[0][0]
                    first_row_idx, first_row, _ = table[0]
                    indexed = table
    if skiprows is None and first_row_idx > 0:
        skiprows = first_row_idx

    # Check if the first table row is pure data (no header).
    non_empty_cells = [v for v in first_row if not _cell_is_empty(v)]
    if (
        len(indexed) >= 2  # noqa: PLR2004
        and non_empty_cells
        and all(_cell_is_data_value(v) for v in non_empty_cells)
    ):
        return skiprows, None
    return skiprows, 0


def number_then_text(values: Iterable[Any]) -> bool:
    """Whether a column starts with a whole number or bool and has text or dates further down.

    pandas cannot turn such a column into an Arrow one (with the text first it can).
    """
    first, *others = itertools.chain(values, [None, None])
    whole = isinstance(first, int) or (isinstance(first, float) and first.is_integer())
    return whole and any(
        not isinstance(v, (int, float))
        and not _cell_is_empty(v)
        and not (isinstance(v, str) and (v in _NA_MARKERS or _NUMERIC_RE.match(v.strip())))
        for v in others
    )


def _sheet_text_columns(
    rows: list[list[Any]], skiprows: int | None, header: int | None
) -> tuple[str, ...]:
    """The columns of the sampled rows to read as text (`number_then_text`), by their names."""
    table = [row for row in rows[skiprows or 0 :] if any(not _cell_is_empty(v) for v in row)]
    if not table:
        return ()
    names: list[Any] = [str(i) for i in range(len(table[0]))]
    if header is not None:
        names, *table = table
    return tuple(
        name
        for i, name in enumerate(names)
        if isinstance(name, str)
        and name.strip()
        and names.count(name) == 1
        and number_then_text(row[i] if i < len(row) else None for row in table)
    )


def detect_excel(  # noqa: PLR0911
    path: str | pathlib.Path, sheet_name: str | int = 0
) -> ExcelDetection:
    """Inspect an Excel / ODS workbook: sheet names, engine, leading rows, and header."""
    file_path = pathlib.Path(path)
    if not file_path.is_file():
        return ExcelDetection(sheet_name=sheet_name)
    engine, ok = choose_excel_engine(file_path)
    if not ok:
        return ExcelDetection(sheet_name=sheet_name, engine=engine)

    # Fast read-only openpyxl path for .xlsx / .xlsm (and OOXML .xls).
    use_openpyxl = engine == "openpyxl" or (
        engine is None and file_path.suffix.lower() in {".xlsx", ".xlsm"}
    )
    if use_openpyxl and importlib.util.find_spec("openpyxl") is not None:
        try:
            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            try:
                names = tuple(wb.sheetnames)
                if not names:
                    return ExcelDetection(sheet_names=(), sheet_name=sheet_name, engine=engine)
                if isinstance(sheet_name, int):
                    chosen = names[sheet_name] if 0 <= sheet_name < len(names) else names[0]
                else:
                    chosen = sheet_name if sheet_name in names else names[0]
                ws = wb[chosen]
                rows = [
                    list(row)
                    for _, row in zip(range(EXCEL_SAMPLE_ROWS), ws.iter_rows(values_only=True))
                ]
            finally:
                wb.close()
            skiprows, header = _analyze_sheet_rows(rows)
            resolved_sheet: str | int = (
                sheet_name
                if (isinstance(sheet_name, str) and sheet_name in names)
                or (isinstance(sheet_name, int) and 0 <= sheet_name < len(names))
                else 0
            )
            return ExcelDetection(
                sheet_names=names,
                sheet_name=resolved_sheet,
                header=header,
                skiprows=skiprows,
                engine=engine,
                text_columns=_sheet_text_columns(rows, skiprows, header),
            )
        except Exception:  # noqa: BLE001
            pass

    # Generic pandas.ExcelFile fallback (.xls, .xlsb, .ods, calamine).
    try:
        with pd.ExcelFile(file_path, engine=engine) as xf:
            names = tuple(str(n) for n in xf.sheet_names)
            if not names:
                return ExcelDetection(sheet_names=(), sheet_name=sheet_name, engine=engine)
            target = (
                sheet_name
                if (isinstance(sheet_name, str) and sheet_name in names)
                or (isinstance(sheet_name, int) and 0 <= sheet_name < len(names))
                else 0
            )
            sample_df = pd.read_excel(xf, sheet_name=target, header=None, nrows=EXCEL_SAMPLE_ROWS)
        rows = sample_df.values.tolist()
        skiprows, header = _analyze_sheet_rows(rows)
        return ExcelDetection(
            sheet_names=names,
            sheet_name=target,
            header=header,
            skiprows=skiprows,
            engine=engine,
            text_columns=_sheet_text_columns(rows, skiprows, header),
        )
    except Exception:  # noqa: BLE001
        return ExcelDetection(sheet_name=sheet_name, engine=engine)


# --- Parquet & Feather probing -----------------------------------------------------------


def _has_index(schema: pa.Schema) -> bool:
    """`TabularFileDetection.has_index` from the metadata pandas writes.

    Unnamed row numbers (what a filter leaves) do not count, nor names that a column has.
    """
    try:
        metadata = json.loads((schema.metadata or {}).get(b"pandas", b"{}"))
        stored = metadata.get("index_columns", [])
        entries = {c["field_name"]: c for c in metadata.get("columns", [])}
    except AttributeError, KeyError, TypeError, ValueError:
        return False  # not what pandas writes
    names = {c["name"] for field, c in entries.items() if field not in stored}
    found = False
    for index in stored:
        entry = index if isinstance(index, dict) else entries.get(index, {})
        name = entry.get("name")
        if name is not None and name in names:
            return False
        kind = "int64" if isinstance(index, dict) else str(entry.get("pandas_type"))
        numbers = re.fullmatch(r"u?int\d+", kind) is not None
        found |= name is not None or not numbers
    return found


def _has_dictionaries(schema: pa.Schema) -> bool:
    return any(pa.types.is_dictionary(kind) for kind in schema.types)


def detect_parquet(path: str | pathlib.Path) -> TabularFileDetection:
    """Read schema columns and total row count from a Parquet file footer (zero data read)."""
    file_path = pathlib.Path(path)
    if not file_path.is_file():
        return TabularFileDetection()
    try:
        pf = pq.ParquetFile(file_path)
        names = tuple(pf.schema_arrow.names)
        num_rows = pf.metadata.num_rows if pf.metadata is not None else None
        has_index = _has_index(pf.schema_arrow)
        return TabularFileDetection(
            columns=names,
            num_rows=num_rows,
            has_index=has_index,
            has_dictionaries=_has_dictionaries(pf.schema_arrow),
        )
    except Exception:  # noqa: BLE001
        return TabularFileDetection()


def detect_feather(path: str | pathlib.Path) -> TabularFileDetection:
    """Read schema columns from a Feather / Arrow IPC file footer (zero data read)."""
    file_path = pathlib.Path(path)
    if not file_path.is_file():
        return TabularFileDetection()
    try:
        with pa.memory_map(str(file_path), "r") as source:
            reader = ipc.open_file(source)
            names = tuple(reader.schema.names)
            has_index = _has_index(reader.schema)
            has_dictionaries = _has_dictionaries(reader.schema)
        return TabularFileDetection(
            columns=names, has_index=has_index, has_dictionaries=has_dictionaries
        )
    except Exception:  # noqa: BLE001
        return TabularFileDetection()


# --- SQLite probing ----------------------------------------------------------------------


def quote_sql_ident(name: str) -> str:
    """Quote a SQLite table/view identifier safely with double quotes."""
    return '"' + name.replace('"', '""') + '"'


def detect_sqlite(path: str | pathlib.Path) -> SqliteDetection:
    """List tables and views in a SQLite database (read-only) and suggest a default query."""
    file_path = pathlib.Path(path)
    if not file_path.is_file():
        return SqliteDetection()
    try:
        uri = f"{file_path.resolve().as_uri()}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as con:
            cur = con.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                "ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END, name"
            )
            tables = tuple(row[0] for row in cur.fetchall())
    except sqlite3.Error:
        return SqliteDetection()
    query = f"SELECT * FROM {quote_sql_ident(tables[0])}" if tables else None
    return SqliteDetection(tables=tables, query=query)


# --- reader params -----------------------------------------------------------------------


def detected_params(detection: object) -> dict[str, Any]:
    """The reader params a detection suggests (`{}`: none).

    The reader dialog fills its form with them; the agent server's `open` uses them as is.
    """
    match detection:
        case CsvDetection():
            return {
                "sep": detection.sep,
                "decimal": detection.decimal,
                "thousands": detection.thousands,
                "encoding": detection.encoding,
                "header": detection.header,
                "comment": detection.comment,
                "skiprows": detection.skiprows,
                "quotechar": detection.quotechar,
                "escapechar": detection.escapechar,
                "doublequote": detection.doublequote,
                "skipinitialspace": detection.skipinitialspace,
                "index_col": detection.index_col,
                "compression": detection.compression,
                # ISO timestamps as dates: the C parser keeps them as text otherwise
                "parse_dates": list(detection.timestamp_columns) or None,
                "dtype": dict.fromkeys(detection.text_columns, "string[pyarrow]") or None,
            }
        case JsonDetection():
            return {
                "orient": detection.orient,
                "lines": detection.lines,
                "encoding": detection.encoding,
                "compression": detection.compression,
                "engine": detection.engine,
            }
        case ExcelDetection():
            return {
                "sheet_name": detection.sheet_name,
                "header": detection.header,
                "skiprows": detection.skiprows,
                "engine": detection.engine,
                "dtype": dict.fromkeys(detection.text_columns, "string") or None,
            }
        case TabularFileDetection():
            return {
                "reset_index": detection.has_index,
                "categories": detection.has_dictionaries,
            }
        case SqliteDetection() if detection.query:
            return {"query": detection.query}
    return {}


def detect(op_id: str, path: str | pathlib.Path) -> object | None:  # noqa: PLR0911
    """The `detect_*` result for reader op `op_id` on `path` (None: nothing to detect)."""
    match op_id:
        case "read_csv":
            return detect_csv(path)
        case "read_json":
            return detect_json(path)
        case "read_excel":
            return detect_excel(path)
        case "read_parquet":
            return detect_parquet(path)
        case "read_feather":
            return detect_feather(path)
        case "read_sqlite":
            return detect_sqlite(path)
    return None
