"""No value changes or gets lost without a word: readers, writers, column types."""

import datetime as dt
import decimal
import gzip
import json
import os
import sys
from typing import TYPE_CHECKING, Any
import zipfile

import pandas as pd
import pyarrow as pa
import pytest

from datacook.engine import Session, files, parser, probe, project
from datacook.engine.formats import FormatRegistry
from datacook.engine.ops import (
    OpRecord,
    base,
    columns,
    combine,
    dates,
    groups,
    reshape,
    rows as row_ops,
    sources,
    strings,
    timeseries,
)
from datacook.engine.ops.base import OpError


if TYPE_CHECKING:
    import pathlib


SNOWFLAKE = 1234567890123456789
"""An id as Discord and X use them: more digits than a 64-bit float holds."""


def compute(session: Session, record: OpRecord, *parents: Any) -> pd.DataFrame:
    """The step's frame, after checking that its code gives the same and is read back."""
    node = session.add(record, [parent.id for parent in parents])
    frame = session.materialize(node.id)
    code = session.code([node.id])
    namespace: dict[str, Any] = {}
    exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["df"], frame)
    assert parser.parse(code, session.registry).records[-1] == record
    return frame


# --- JSON import --------------------------------------------------------------------------

REPLIES = [{"id": 1, "reply_to": None}, {"id": 2, "reply_to": SNOWFLAKE}, {"id": SNOWFLAKE}]


@pytest.mark.parametrize("lines", [False, True])
@pytest.mark.parametrize("backend", ["pyarrow", "numpy_nullable"])
def test_json_ids_keep_their_digits(
    session: Session, tmp_path: pathlib.Path, lines: bool, backend: str
) -> None:
    path = tmp_path / ("m.jsonl" if lines else "m.json")
    text = "\n".join(map(json.dumps, REPLIES)) if lines else json.dumps(REPLIES)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(OpError, match=f"'reply_to': {SNOWFLAKE} would become .*PyArrow"):
        session.materialize(
            session.add(
                sources.ReadJson.record(path=str(path), lines=lines, dtype_backend=backend)
            ).id
        )
    detected = probe.detected_params(probe.detect_json(path))
    assert detected["engine"] == "pyarrow"
    record = sources.ReadJson.record(path=str(path), dtype_backend=backend, **detected)
    frame = compute(session, record)
    assert frame["id"].tolist() == [1, 2, SNOWFLAKE]
    assert frame["reply_to"].isna().tolist() == [True, False, True]
    assert int(frame["reply_to"].iloc[1]) == SNOWFLAKE


@pytest.mark.parametrize(
    ("data", "orient"),
    [
        ({"id": [SNOWFLAKE, None]}, None),
        ({"id": {"a": SNOWFLAKE, "b": None}}, "columns"),
        ({"a": {"id": SNOWFLAKE}, "b": {"id": None}}, "index"),
        ({"columns": ["id"], "data": [[SNOWFLAKE], [None]]}, "split"),
    ],
)
def test_json_layouts_never_round_ids(
    session: Session, tmp_path: pathlib.Path, data: Any, orient: str | None
) -> None:
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    node = session.add(sources.ReadJson.record(path=str(path), orient=orient))
    with pytest.raises(OpError, match="would become"):
        session.materialize(node.id)


def test_json_numbers_a_float_holds_are_read_as_before(
    session: Session, tmp_path: pathlib.Path
) -> None:
    """Long numbers that are exact, or in columns without gaps, are no reason to refuse."""
    path = tmp_path / "ok.json"
    rows = [{"id": SNOWFLAKE, "ns": 1_700_000_000_000_000_000}, {"id": SNOWFLAKE + 1, "ns": None}]
    path.write_text(json.dumps(rows), encoding="utf-8")
    frame = compute(session, sources.ReadJson.record(path=str(path)))
    assert frame["id"].tolist() == [SNOWFLAKE, SNOWFLAKE + 1]
    assert int(frame["ns"].iloc[0]) == 1_700_000_000_000_000_000


def test_json_records_through_arrow_with_encoding_and_compression(
    session: Session, tmp_path: pathlib.Path
) -> None:
    rows = [{"name": "Łukasz", "id": None}, {"name": "Müller", "id": SNOWFLAKE}]
    text = json.dumps(rows, ensure_ascii=False)
    utf16 = tmp_path / "utf16.json"
    utf16.write_text(text, encoding="utf-16")
    zipped = tmp_path / "zipped.json.gz"
    zipped.write_bytes(gzip.compress(text.encode()))
    for record in (
        sources.ReadJson.record(path=str(utf16), engine="pyarrow", encoding="utf-16"),
        sources.ReadJson.record(path=str(zipped), engine="pyarrow"),
        sources.ReadJson.record(path=str(zipped), engine="pyarrow", compression="gzip"),
    ):
        result = compute(session, record)
        assert result["name"].tolist() == ["Łukasz", "Müller"]
        assert int(result["id"].iloc[1]) == SNOWFLAKE


def test_json_engine_is_proposed_for_long_ids_only(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "x.json"
    for rows, engine in (
        ([{"a": 1}, {"a": 1.2345678901234567890}], "ujson"),
        ([{"a": "1234567890123456789"}], "ujson"),
        ([{"a": 2**63 + 1}], "ujson"),  # more than Arrow's integers hold
        ([{"a": -SNOWFLAKE}], "pyarrow"),
    ):
        path.write_text(json.dumps(rows), encoding="utf-8")
        assert probe.detect_json(path).engine == engine, rows


# --- exports ------------------------------------------------------------------------------


def write(session: Session, frame: pd.DataFrame, path: pathlib.Path, **options: Any) -> None:
    """Export `frame` (through a Parquet file, which keeps the types)."""
    source = path.with_name("source.parquet")
    frame.to_parquet(source)
    node = session.add(sources.ReadParquet.record(path=str(source)))
    FormatRegistry().write(session, node.id, path, **options)


def names(folder: pathlib.Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_a_failed_csv_export_keeps_the_source_file(
    session: Session, tmp_path: pathlib.Path
) -> None:
    """The file the first step reads: without it the project cannot be computed again."""
    path = tmp_path / "orders.csv"
    old = "id,name\n1,Müller\n2,Łukasz\n".encode()
    path.write_bytes(old)
    node = session.add(sources.ReadCsv.record(path=str(path)))
    with pytest.raises(UnicodeEncodeError):
        FormatRegistry().write(session, node.id, path, encoding="cp1252")
    assert path.read_bytes() == old
    assert names(tmp_path) == ["orders.csv"]  # no temporary files left


def test_a_failed_excel_export_keeps_the_workbook(session: Session, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "report.xlsx"
    pd.DataFrame({"keep": [1, 2, 3]}).to_excel(path, index=False)
    old = path.read_bytes()
    frame = pd.DataFrame({"t": pd.to_datetime(["2024-01-01"]).tz_localize("UTC")})
    with pytest.raises(ValueError, match="timezones"):
        write(session, frame, path)
    assert path.read_bytes() == old
    assert names(tmp_path) == ["report.xlsx", "source.parquet"]


@pytest.mark.parametrize("name", ["x.csv", "x.csv.zip", "x.json", "x.parquet", "x.feather"])
def test_exports_replace_the_old_file(session: Session, tmp_path: pathlib.Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"old" * 10_000)
    write(session, pd.DataFrame({"a": [1, 2]}), path)
    op = FormatRegistry().reader_for(path)
    assert session.materialize(session.add(op.record(path=str(path))).id)["a"].tolist() == [1, 2]
    assert names(tmp_path) == sorted(["source.parquet", name])
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            assert archive.namelist() == ["x.csv"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions and links")
def test_exports_keep_permissions_and_links(session: Session, tmp_path: pathlib.Path) -> None:
    real = tmp_path / "data" / "real.csv"
    real.parent.mkdir()
    real.write_text("old", encoding="utf-8")
    real.chmod(0o640)
    link = tmp_path / "link.csv"
    link.symlink_to(real)
    write(session, pd.DataFrame({"a": [1]}), link)
    assert link.is_symlink()
    assert real.read_text(encoding="utf-8") == "a\n1\n"
    assert real.stat().st_mode & 0o777 == 0o640
    twin = tmp_path / "twin.csv"
    os.link(real, twin)
    write(session, pd.DataFrame({"a": [2]}), real)
    assert twin.read_text(encoding="utf-8") == "a\n2\n"
    new = tmp_path / "new.csv"
    write(session, pd.DataFrame({"a": [3]}), new)
    plain = tmp_path / "plain"
    plain.touch()
    assert new.stat().st_mode == plain.stat().st_mode


def test_export_to_a_folder_that_does_not_exist(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match="nowhere"):
        files.write_text(tmp_path / "nowhere" / "x.py", "x = 1")
    files.write_text(tmp_path / "x.py", "x = 1")
    with pytest.raises(UnicodeEncodeError):
        files.write_text(tmp_path / "x.py", "x = '\ud800'")
    assert (tmp_path / "x.py").read_text(encoding="utf-8") == "x = 1"


NUMBERS = [2 / 3, 3.14159e-11, 1e-20, 12345.678901234567, 1e22, -0.5, None]


@pytest.mark.parametrize("orient", ["records", "columns", "index", "split", "values", "table"])
def test_json_export_keeps_every_float(
    session: Session, tmp_path: pathlib.Path, orient: str
) -> None:
    path = tmp_path / "x.json"
    frame = pd.DataFrame({
        "x": pd.array(NUMBERS, dtype="double[pyarrow]"),
        "f32": pd.array([0.1] * 7, dtype="float[pyarrow]"),
        "s": ['"float-1"', "é", None, "a", "b", "c", "d"],
        "n": range(7),
    })
    write(session, frame, path, orient=orient)
    data = json.loads(path.read_text(encoding="utf-8"))
    match orient:
        case "records":
            rows = [list(row.values()) for row in data]
        case "columns":
            rows = [list(row) for row in zip(*(column.values() for column in data.values()))]
        case "index":
            rows = [list(row.values()) for row in data.values()]
        case "split":
            rows = data["data"]
        case "values":
            rows = data
        case _:
            assert {f["name"]: f["type"] for f in data["schema"]["fields"]}["x"] == "number"
            rows = [[row[name] for name in ("x", "f32", "s", "n")] for row in data["data"]]
    expected = zip(NUMBERS, [0.1] * 7, frame["s"].tolist(), range(7))
    assert rows == [[x, f, s if isinstance(s, str) else None, n] for x, f, s, n in expected]


def test_json_export_of_plain_numbers_looks_as_before(
    session: Session, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "x.jsonl.gz"
    write(session, pd.DataFrame({"x": [45.67, 2.0, 0.1]}), path, lines=True)
    assert gzip.decompress(path.read_bytes()).split() == [
        b'{"x":45.67}',
        b'{"x":2.0}',
        b'{"x":0.1}',
    ]
    write(session, pd.DataFrame({"x": [2 / 3]}), path, double_precision=2)
    assert gzip.decompress(path.read_bytes()) == b'{"x":0.67}\n'


@pytest.mark.parametrize(
    ("time", "text"),
    [
        ("2024-01-01 10:00:00.123456", "2024-01-01T10:00:00.123456"),
        ("2024-01-01 10:00:00.123456789", "2024-01-01T10:00:00.123456789"),
        ("2024-01-01 10:00:00.120", "2024-01-01T10:00:00.120"),
        ("2024-01-01 10:00:00.123456+00:00", "2024-01-01T10:00:00.123456Z"),
    ],
)
def test_json_export_keeps_fractions_of_seconds(
    session: Session, tmp_path: pathlib.Path, time: str, text: str
) -> None:
    path = tmp_path / "x.json"
    frame = pd.DataFrame({"t": [pd.Timestamp(time), pd.NaT], "x": [1.5, 2.5]})
    write(session, frame, path)
    assert [row["t"] for row in json.loads(path.read_text(encoding="utf-8"))] == [text, None]
    write(session, frame, path, date_unit="s")
    assert json.loads(path.read_text(encoding="utf-8"))[0]["t"][:19] == "2024-01-01T10:00:00"
    write(session, frame, path, date_format="epoch")
    epoch = json.loads(path.read_text(encoding="utf-8"))[0]["t"]
    assert epoch == pd.Timestamp(time).value // 1_000_000  # milliseconds, as pandas


# --- column types -------------------------------------------------------------------------


def arrow(values: list[Any], dtype: pa.DataType) -> Any:
    return pd.array(values, dtype=pd.ArrowDtype(dtype))


def load(session: Session, folder: pathlib.Path, frame: pd.DataFrame) -> Any:
    """A step reading `frame` from a Parquet file (keeps the types)."""
    path = folder / "table.parquet"
    frame.to_parquet(path)
    return session.add(sources.ReadParquet.record(path=str(path)))


@pytest.mark.parametrize("name", ["string", "str", "string[pyarrow]"])
def test_select_text_columns_by_type(session: Session, tmp_path: pathlib.Path, name: str) -> None:
    table = load(
        session,
        tmp_path,
        pd.DataFrame({
            "name": arrow(["Anna"], pa.string()),
            "long": arrow(["Bo"], pa.large_string()),
            "n": arrow([1], pa.int64()),
        }),
    )
    for params, expected in (
        ({"include": [name]}, ["name", "long"]),
        ({"include": [name, "number"]}, ["name", "long", "n"]),
        ({"include": ["number"], "exclude": [name]}, ["n"]),
        ({"exclude": [name]}, ["n"]),
    ):
        frame = compute(session, columns.SelectDtypes.record(**params), table)
        assert list(frame.columns) == expected, params
    numpy = pd.DataFrame({"s": ["a"], "n": [1]})
    params = columns.SelectDtypes.Params(include=["string"])
    assert list(columns.SelectDtypes.apply(params, numpy).columns) == ["s"]


def test_select_text_code_that_selects_none_stays_custom_code(session: Session) -> None:
    code = (
        'df = pd.read_parquet("x.parquet", dtype_backend="pyarrow")\n\n'
        'df = df.select_dtypes(include=["string"])\n'
    )
    assert parser.parse(code, session.registry).records[1].op_id == "custom_code"


# --- decimals -----------------------------------------------------------------------------


def aggregation(func: str) -> list[dict[str, str]]:
    return [{"column": "price", "func": func}]


@pytest.mark.parametrize(
    "record",
    [
        combine.GroupByAggregate.record(by=["g"], aggregations=aggregation("mean")),
        timeseries.Resample.record(time_column="t", rule="1D", aggregations=aggregation("mean")),
        reshape.Pivot.record(index=["g"], columns="g", values="price"),
        groups.GroupTransform.record(by=["g"], columns=["price"], func="mean"),
        groups.GroupTransform.record(by=["g"], columns=["price"], func="zscore"),
        groups.GroupTransform.record(by=["g"], columns=["price"], func="share"),
        groups.FilterGroups.record(
            by=["g"], column="price", func="mean", comparison=">", value=1.5
        ),
        groups.FilterGroupsByExpression.record(by=["g"], expr="price_mean > 1.5"),
    ],
    ids=lambda record: record.op_id,
)
def test_means_of_decimals_are_not_rounded(
    session: Session, tmp_path: pathlib.Path, record: OpRecord
) -> None:
    """1, 2, 2 without decimal places: the mean is 1.67, Arrow gives 2."""
    prices = [decimal.Decimal(n) for n in (1, 2, 2)]
    table = load(
        session,
        tmp_path,
        pd.DataFrame({
            "g": arrow(["a"] * 3, pa.string()),
            "t": arrow([pd.Timestamp("2024-01-01")] * 3, pa.timestamp("us")),
            "price": arrow(prices, pa.decimal128(10, 0)),
        }),
    )
    with pytest.raises(OpError, match=r"'price' is decimal128\(10, 0\).*places \(0\).*double"):
        session.materialize(session.add(record, [table.id]).id)
    floats = session.add(
        columns.ChangeDtypes.record(dtype={"price": "double[pyarrow]"}), [table.id]
    )
    compute(session, record, floats)


def test_other_aggregates_of_decimals(session: Session, tmp_path: pathlib.Path) -> None:
    prices = [decimal.Decimal("1.00"), decimal.Decimal("1.01"), decimal.Decimal("1.01")]
    frame = pd.DataFrame({"g": arrow(["a"] * 3, pa.string()), "price": prices})
    frame["price"] = arrow(prices, pa.decimal128(10, 2))
    table = load(session, tmp_path, frame)
    record = combine.GroupByAggregate.record(by=["g"], aggregations=aggregation("sum"))
    assert compute(session, record, table)["price_sum"].tolist() == [decimal.Decimal("3.02")]
    summary = groups.summarize(frame, groups.GroupKeys(by=["g"]), stats_column="price")
    assert summary.frame["mean"].tolist() == [pytest.approx(1.0066666)]
    fine = pd.DataFrame({"g": ["a"] * 2, "price": arrow(prices[:2], pa.decimal128(38, 18))})
    record = combine.GroupByAggregate.record(by=["g"], aggregations=aggregation("mean"))
    assert compute(session, record, load(session, tmp_path, fine))["price_mean"].tolist() == [
        decimal.Decimal("1.005")
    ]


# --- merge keys ---------------------------------------------------------------------------

DAYS = [dt.date(2024, 1, 1), dt.date(2024, 1, 2)]
TIMES = [pd.Timestamp(day) for day in DAYS]
KEYS = {
    "text": arrow([str(day) for day in DAYS], pa.string()),
    "large text": arrow([str(day) for day in DAYS], pa.large_string()),
    "category": pd.Categorical([str(day) for day in DAYS]),
    "date": arrow(DAYS, pa.date32()),
    "time": arrow(TIMES, pa.timestamp("us")),
    "utc": arrow([t.tz_localize("UTC") for t in TIMES], pa.timestamp("us", "UTC")),
    "berlin": arrow([t.tz_localize("UTC") for t in TIMES], pa.timestamp("ns", "Europe/Berlin")),
    "numpy": pd.Series(TIMES),
    "int": arrow([1, 2], pa.int64()),
    "float": arrow([1.0, 2.0], pa.float64()),
    "duration": arrow([dt.timedelta(1), dt.timedelta(2)], pa.duration("us")),
}
MATCHING = [
    {"text", "large text", "category"},
    {"date", "time"},
    {"utc", "berlin"},
    {"int", "float"},
]


@pytest.mark.parametrize("left", KEYS)
def test_merge_matches_or_says_why_not(left: str) -> None:
    for right, key in KEYS.items():
        frames = [
            pd.DataFrame({"k": KEYS[left], "a": [1, 2]}),
            pd.DataFrame({"key": key, "b": [3, 4]}),
        ]
        params = combine.Merge.Params(left_on=["k"], right_on=["key"])
        if left == right or any({left, right} <= group for group in MATCHING):
            assert combine.Merge.apply(params, *frames)["b"].tolist() == [3, 4], right
            continue
        with pytest.raises(OpError, match=r"key columns: 'k' is .*'key' is .*Convert one"):
            combine.Merge.apply(params, *frames)


def test_merge_after_converting_the_text_keys(session: Session, tmp_path: pathlib.Path) -> None:
    (tmp_path / "orders.csv").write_text("day,n\n2024-01-01,5\n2024-01-02,6\n", encoding="utf-8")
    orders = session.add(sources.ReadCsv.record(path=str(tmp_path / "orders.csv")))
    days = load(session, tmp_path, pd.DataFrame({"day": KEYS["time"], "w": [1, 2]}))
    record = combine.Merge.record(how="left", on=["day"])
    with pytest.raises(OpError, match="Convert to date / time"):
        session.materialize(session.add(record, [orders.id, days.id]).id)
    converted = session.add(dates.ToDatetime.record(columns=["day"]), [orders.id])
    with pytest.raises(OpError, match="Infer data types"):
        session.materialize(session.add(record, [converted.id, days.id]).id)
    inferred = session.add(columns.ConvertDtypes.record(), [converted.id])
    assert compute(session, record, inferred, days)["w"].tolist() == [1, 2]


def test_merge_with_keys_that_are_all_missing() -> None:
    left = pd.DataFrame({"k": KEYS["text"]})
    right = pd.DataFrame({"k": arrow([None], pa.timestamp("us")), "b": [1]})
    result = combine.Merge.apply(combine.Merge.Params(how="left"), left, right)
    assert result["b"].isna().all()


# --- the index in Parquet and Feather files -----------------------------------------------


def opened(session: Session, path: pathlib.Path) -> pd.DataFrame:
    """The file as the reader dialog and the agent tool open it (checked against its code)."""
    op = FormatRegistry().reader_for(path)
    params = probe.detected_params(probe.detect(op.id, path))
    record = op.record(path=str(path), **params)
    frame = compute(session, record)
    head = op.apply_head(record.params, 2)
    assert head is not None
    pd.testing.assert_frame_equal(head, frame.head(2))
    return frame


@pytest.mark.parametrize("suffix", [".parquet", ".feather"])
@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (pd.date_range("2024-01-01", periods=3, name="time"), ["time"]),
        (pd.date_range("2024-01-01", periods=3), ["index"]),
        (pd.Index(["x", "y", "z"]), ["index"]),
        (pd.Index([7, 3, 5], name="id"), ["id"]),
        (pd.RangeIndex(3, name="id"), ["id"]),
        (pd.MultiIndex.from_tuples([(1, 5), (1, 6), (2, 5)], names=["a", "b"]), ["a", "b"]),
        (pd.RangeIndex(3), []),
        (pd.Index([7, 3, 5]), []),  # row numbers after a filter or a sort
        (pd.date_range("2024-01-01", periods=3, name="v"), []),  # a column has that name
    ],
    ids=["time", "times", "texts", "id", "range", "two", "default", "rows", "taken"],
)
def test_a_stored_index_becomes_columns(
    session: Session, tmp_path: pathlib.Path, suffix: str, index: pd.Index, expected: list[str]
) -> None:
    path = tmp_path / f"x{suffix}"
    frame = pd.DataFrame({"v": [1, 2, 3], "w": [4, 5, 6]}, index=index)
    frame.to_parquet(path) if suffix == ".parquet" else frame.to_feather(path)
    result = opened(session, path)
    assert list(result.columns) == [*expected, "v", "w"]
    if expected:
        assert isinstance(result.index, pd.RangeIndex)
        assert result[expected[0]].tolist() == index.get_level_values(0).tolist()
    op = FormatRegistry().reader_for(path)
    subset = compute(session, op.record(path=str(path), columns=["w"], reset_index=bool(expected)))
    # pandas adds the index of a Parquet file to a selection
    assert list(subset.columns) == ([*expected, "w"] if suffix == ".parquet" else ["w"])
    if expected and suffix == ".feather":
        chosen = op.record(path=str(path), columns=[expected[0], "w"], reset_index=True)
        assert list(compute(session, chosen).columns) == [expected[0], "w"]


def test_time_index_can_be_used_and_exported(session: Session, tmp_path: pathlib.Path) -> None:
    index = pd.date_range("2024-01-01", periods=2, freq="12h", name="time")
    pd.DataFrame({"v": [1, 2]}, index=index).to_parquet(tmp_path / "x.parquet")
    record = sources.ReadParquet.record(path=str(tmp_path / "x.parquet"), reset_index=True)
    node = session.add(record)
    daily = timeseries.Resample.record(
        time_column="time", rule="1D", aggregations=[{"column": "v", "func": "sum"}]
    )
    assert compute(session, daily, node)["v_sum"].tolist() == [3]
    FormatRegistry().write(session, node.id, tmp_path / "x.csv")
    lines = (tmp_path / "x.csv").read_text(encoding="utf-8").splitlines()
    assert lines[:2] == ["time,v", "2024-01-01 00:00:00,1"]


def test_steps_of_older_projects_keep_the_index(session: Session, tmp_path: pathlib.Path) -> None:
    """Their params do not name the option: the table must not change."""
    pd.DataFrame({"v": [1]}, index=pd.Index(["a"], name="k")).to_parquet(tmp_path / "x.parquet")
    frame = compute(session, sources.ReadParquet.record(path=str(tmp_path / "x.parquet")))
    assert list(frame.columns) == ["v"]
    assert frame.index.tolist() == ["a"]


# --- categories in Parquet and Feather files ----------------------------------------------


@pytest.mark.parametrize("suffix", [".parquet", ".feather"])
@pytest.mark.parametrize("ordered", [False, True])
def test_categories_are_read_as_categories(
    session: Session, tmp_path: pathlib.Path, suffix: str, ordered: bool
) -> None:
    path = tmp_path / f"x{suffix}"
    sizes = pd.CategoricalDtype(["S", "M", "L"], ordered=ordered)
    frame = pd.DataFrame({
        "size": pd.Categorical(["L", "S", None, "M", "L"], dtype=sizes),
        "v": [1, 2, 3, 4, None],
        "t": pd.Timestamp("2024-01-01"),
    })
    frame.to_parquet(path) if suffix == ".parquet" else frame.to_feather(path)
    result = opened(session, path)
    assert result["size"].dtype == sizes
    assert result["size"].astype(object).tolist()[:2] == ["L", "S"]
    assert [str(d) for d in result.dtypes[1:]] == ["double[pyarrow]", "timestamp[us][pyarrow]"]
    op = FormatRegistry().reader_for(path)
    chosen = op.record(path=str(path), columns=["v", "size"], categories=True)
    assert list(compute(session, chosen).columns) == ["v", "size"]
    # sorting follows the categories; groups of rows that are gone do not come back
    table = session.add(op.record(path=str(path), categories=True))
    ordered_rows = compute(session, row_ops.SortRows.record(by=["size"]), table)
    assert ordered_rows["size"].dropna().tolist() == ["S", "M", "L", "L"]
    rest = session.add(row_ops.FilterRows.record(expr="v < 4"), [table.id])
    record = combine.GroupByAggregate.record(
        by=["size"], aggregations=[{"column": "v", "func": "min"}]
    )
    assert compute(session, record, rest)["size"].tolist() == ["S", "L"]


def test_categories_in_the_index_and_in_other_backends(
    session: Session, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "x.parquet"
    frame = pd.DataFrame({"k": pd.Categorical(["b", "a"], categories=["b", "a"]), "v": [1, 2]})
    frame.set_index("k").to_parquet(path)
    result = opened(session, path)
    assert result["k"].dtype == frame["k"].dtype
    params = sources.ReadParquet.Params(
        path=str(path), dtype_backend="numpy_nullable", categories=True
    )
    assert not params.categories  # these types have categories without the option
    with pytest.raises(ValueError, match="engine on automatic"):
        sources.ReadParquet.Params(path=str(path), engine="fastparquet", categories=True)


# --- column names -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["years.xlsx", "years.json", "split.json"])
def test_numbers_and_dates_as_column_names(
    session: Session, tmp_path: pathlib.Path, name: str
) -> None:
    path = tmp_path / name
    options: dict[str, Any] = {}
    match name:
        case "years.xlsx":
            names = ["region", 2023, dt.datetime(2024, 1, 1)]
            expected = ["region", "2023", "2024-01-01 00:00:00"]
            pd.DataFrame([["N", 1, 2]], columns=names).to_excel(path, index=False)
        case "years.json":
            expected = ["2022", "2023"]
            path.write_text('[{"2022": 0, "2023": 1}]', encoding="utf-8")
        case _:
            expected = ["2022", "2023"]
            path.write_text('{"columns": ["2022", "2023"], "data": [[0, 1]]}', encoding="utf-8")
            options["orient"] = "split"
    op = FormatRegistry().reader_for(path)
    record = op.record(path=str(path), **options)
    assert list(compute(session, record).columns) == expected
    table = session.add(record)
    renamed = compute(session, columns.RenameColumns.record(columns={"2023": "sales"}), table)
    assert "sales" in renamed.columns
    chosen = compute(session, columns.SelectColumns.record(columns=["2023"]), table)
    assert chosen["2023"].tolist() == [1]


def test_scripts_of_older_versions_read_excel_and_json(session: Session) -> None:
    code = 'df = pd.read_excel("x.xlsx", dtype_backend="pyarrow")\n'
    assert parser.parse(code, session.registry).records == [sources.ReadExcel.record(path="x.xlsx")]
    code = 'df = pd.read_json("x.json", dtype_backend="pyarrow")\n'
    assert parser.parse(code, session.registry).records == [sources.ReadJson.record(path="x.json")]
    named = sources.ReadExcel.Params(path="x.xlsx", names=["a", "b"])
    assert "rename" not in sources.ReadExcel.to_code(named, [], "df")


# --- options from the extension -----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "options", "text"),
    [
        ("x.tsv", {}, "a\tb\n1\tx\n2\ty\n"),
        ("x.TSV", {"sep": ";"}, "a;b\n1;x\n2;y\n"),
        ("x.csv", {}, "a,b\n1,x\n2,y\n"),
        ("x.jsonl", {}, '{"a":1,"b":"x"}\n{"a":2,"b":"y"}\n'),
        ("x.ndjson", {}, '{"a":1,"b":"x"}\n{"a":2,"b":"y"}\n'),
        ("x.jsonl", {"lines": False}, '[{"a":1,"b":"x"},{"a":2,"b":"y"}]'),
        ("x.jsonl", {"orient": "values"}, '[[1,"x"],[2,"y"]]'),
        ("x.json", {}, '[{"a":1,"b":"x"},{"a":2,"b":"y"}]'),
    ],
)
def test_exports_follow_the_extension(
    session: Session, tmp_path: pathlib.Path, name: str, options: dict[str, Any], text: str
) -> None:
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    write(session, frame, tmp_path / name, **options)
    assert (tmp_path / name).read_text(encoding="utf-8") == text
    write(session, frame, tmp_path / f"{name}.gz", **options)
    zipped = gzip.decompress((tmp_path / f"{name}.gz").read_bytes()).decode()
    assert zipped.replace("\r\n", "\n") == text


# --- files of older versions --------------------------------------------------------------


@pytest.mark.parametrize("op", ["groupby_aggregate", "resample"])
def test_projects_with_two_aggregations_of_one_name_open(session: Session, op: str) -> None:
    """Version 2.15.0 saved them; the second one won, in the place of the first."""
    total = {"func": "sum", "name": "total"}
    aggregations = [
        {"column": "v", **total},
        {"column": "v", "func": "max", "name": None},
        {"column": "w", **total},
    ]
    keys = {"by": ["k"]} if op == "groupby_aggregate" else {"time_column": "t", "rule": "1D"}
    data = {"k": ["x", "x"], "v": [1, 2], "w": [4, 5]}
    step = {"id": "b", "op": op, "params": {**keys, "aggregations": aggregations}}
    source = {"id": "a", "op": "inline_data", "params": {"data": data}, "parents": []}
    nodes = [source, {**step, "parents": ["a"]}]
    project.from_dict(session, {"format": project.FORMAT, "version": 1, "nodes": nodes})
    params: Any = session["b"].record.params
    assert [(a.output_name, a.column) for a in params.aggregations] == [
        ("total", "w"),
        ("v_max", "v"),
    ]
    if op == "groupby_aggregate":
        assert session.materialize("b").to_dict("list") == {"k": ["x"], "total": [9], "v_max": [2]}
    with pytest.raises(ValueError, match="same result name"):  # new steps: still refused
        session.registry[op].record(**keys, aggregations=aggregations)


# --- dates without a time ---------------------------------------------------------------------


def days(**params: Any) -> dict[str, Any]:
    return {"time_column": "day", **params}


@pytest.mark.parametrize(
    "record",
    [
        timeseries.Resample.record(**days(rule="1W", aggregations=[{"column": "v"}])),
        timeseries.Resample.record(**days(rule="1W", by=["g"], aggregations=[{"column": "v"}])),
        timeseries.Upsample.record(**days(rule="1D")),
        timeseries.Rolling.record(**days(window="7D", columns=["v"])),
        timeseries.ToleranceBands.record(**days(window="7D", columns=["v"])),
        groups.GroupTransform.record(**days(freq="7D", columns=["v"], func="sum")),
        groups.FilterGroups.record(**days(freq="7D", value=0)),
        groups.GetGroups.record(**days(freq="7D", keys=[["2024-01-01"]], key_types=["timestamp"])),
    ],
    ids=lambda record: record.op_id,
)
def test_steps_that_need_times_name_a_date_column(
    session: Session, tmp_path: pathlib.Path, record: OpRecord
) -> None:
    table = load(
        session,
        tmp_path,
        pd.DataFrame({"day": KEYS["date"], "g": ["a", "a"], "v": arrow([1, 2], pa.int64())}),
    )
    with pytest.raises(OpError, match=r"'day' holds dates .*Convert to date / time"):
        session.materialize(session.add(record, [table.id]).id)
    convert = dates.ToDatetime.record(columns=["day"])
    compute(session, convert, table)
    compute(session, record, session.add(convert, [table.id]))


def test_dates_can_be_converted_from_the_column_menu() -> None:
    target = base.column_target(dates.ToDatetime)
    assert target is not None
    assert target.accepts("datetime")


def test_windows_of_rows_take_a_date_column(session: Session, tmp_path: pathlib.Path) -> None:
    table = load(session, tmp_path, pd.DataFrame({"day": KEYS["date"], "v": [1, 2]}))
    record = timeseries.Rolling.record(**days(window=2, columns=["v"], func="sum"))
    assert compute(session, record, table)["v"].iloc[1] == 3


# --- splitting text ------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["arrow", "str"])
def test_split_at_whitespace_ignores_it_at_the_ends(dtype: str) -> None:
    texts = [" Anna Lee", "Bo Ray ", "\tCy  Ng\n", None]
    column = arrow(texts, pa.string()) if dtype == "arrow" else pd.Series(texts, dtype="str")
    frame = pd.DataFrame({"name": column})
    for n in (-1, 1):
        result = strings.Split.apply(strings.Split.Params(column="name", n=n), frame)
        assert list(result.columns) == ["name", "name_0", "name_1"]
        assert result["name_0"].tolist()[:3] == ["Anna", "Bo", "Cy"]
        assert result["name_1"].tolist()[:3] == ["Lee", "Ray", "Ng"]
    comma = strings.Split.apply(strings.Split.Params(column="name", pat=" "), frame)
    assert comma["name_0"].iloc[0] == ""  # a given separator counts everywhere


def test_split_code_without_strip_stays_custom_code(session: Session) -> None:
    code = (
        'df = pd.read_csv("x.csv", dtype_backend="pyarrow")\n\n'
        'df = df.assign(**df["s"].str.split(expand=True).add_prefix("s_"))\n'
    )
    assert parser.parse(code, session.registry).records[1].op_id == "custom_code"
