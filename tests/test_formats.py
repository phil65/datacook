"""Format registry, readers / writers round trips, project files."""

import contextlib
import json
import os
import pathlib
import sqlite3

import pandas as pd
import pytest

from datacook.engine import Session, parser, project
from datacook.engine.formats import FormatRegistry, WriteJson
from datacook.engine.ops import rows, sources


@pytest.fixture
def formats() -> FormatRegistry:
    return FormatRegistry()


def test_registry_lists_basic_formats(formats: FormatRegistry) -> None:
    by_id = {f.id: f for f in formats.formats()}
    assert set(by_id) >= {
        "csv",
        "parquet",
        "excel",
        "json",
        "feather",
        "clipboard",
        "sqlite",
        "script",
        "project",
    }
    assert by_id["csv"].reader is sources.ReadCsv
    assert by_id["csv"].writer is not None
    assert by_id["excel"].extra == "excel"
    assert by_id["sqlite"].writer is None
    assert formats.reader_for("a/b.PARQUET") is sources.ReadParquet
    assert formats.reader_for("a/b.csv.gz") is sources.ReadCsv
    assert formats.reader_for("a/b.tsv.bz2") is sources.ReadCsv
    assert formats.reader_for("a/b.jsonl.zst") is sources.ReadJson
    assert formats.reader_for("a/b.xls") is sources.ReadExcel
    assert formats.reader_for("a/b.xlsb") is sources.ReadExcel
    assert formats.reader_for("a/b.ods") is sources.ReadExcel
    assert formats.writer_for("x.py").id == "script"
    assert formats.writer_for("x.json").id == "json"
    assert formats.writer_for("x.feather").id == "feather"
    assert formats.writer_for("x.csv.gz").id == "csv"
    assert formats.writer_for("x.jsonl.gz").id == "json"
    with pytest.raises(KeyError, match="no reader"):
        formats.reader_for("x.unknown")
    with pytest.raises(KeyError, match="no reader"):
        formats.reader_for("x.parquet.gz")


@pytest.mark.parametrize("suffix", [".csv", ".csv.gz", ".json", ".feather", ".parquet", ".xlsx"])
def test_write_read_roundtrip(
    suffix: str, frame, formats: FormatRegistry, session: Session, tmp_path: pathlib.Path
) -> None:
    src = session.add(sources.InlineData.record(data=frame.to_dict("list")))
    path = tmp_path / f"data{suffix}"
    formats.write(session, src.id, path)
    node = formats.read(session, path)
    result = session.materialize(node.id)
    assert result.columns.tolist() == frame.columns.tolist()
    assert result["k"].tolist() == frame["k"].tolist()
    assert result["s"].isna().tolist() == frame["s"].isna().tolist()
    assert all(isinstance(dt, pd.ArrowDtype) for dt in result.dtypes)
    # the generated code reads the file the same way
    namespace: dict = {}
    exec(session.code([node.id]), namespace)
    pd.testing.assert_frame_equal(namespace["df"], result)


def test_feather_and_json_readers(
    frame, formats: FormatRegistry, session: Session, tmp_path
) -> None:
    frame.to_feather(tmp_path / "a.feather")
    frame.to_json(tmp_path / "a.jsonl", orient="records", lines=True)
    feather = session.materialize(formats.read(session, tmp_path / "a.feather").id)
    pd.testing.assert_frame_equal(feather, frame)
    node = formats.read(session, tmp_path / "a.jsonl", lines=True)
    assert "lines=True" in session.code([node.id])
    assert session.materialize(node.id)["s"].tolist()[:2] == ["a", "b"]


def test_sqlite_reader(session: Session, tmp_path) -> None:
    db = tmp_path / "data.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE t (a INTEGER, b TEXT)")
        con.executemany("INSERT INTO t VALUES (?, ?)", [(1, "x"), (2, "y")])
    con.close()
    record = sources.ReadSqlite.record(path=str(db), query="SELECT * FROM t WHERE a > 1")
    node = session.add(record)
    assert session.materialize(node.id).to_dict("list") == {"a": [2], "b": ["y"]}
    text = session.code([node.id])
    assert "import sqlite3" in text
    assert parser.parse(text, session.registry).records == [record]
    # two readers in one script: each gets its own connection variable
    other = session.add(sources.ReadSqlite.record(path=str(db), query="SELECT b FROM t"))
    text = session.code()
    assert "as con:" in text
    assert "as con2:" in text
    assert parser.parse(text, session.registry).records == [record, other.record]
    namespace: dict = {}
    exec(text, namespace)
    assert namespace["df2"].to_dict("list") == {"b": ["x", "y"]}


def _sqlite_namespace() -> dict[str, object]:
    return {"pd": pd, "sqlite3": sqlite3, "pathlib": pathlib, "contextlib": contextlib}


def _sqlite_names(db: pathlib.Path) -> list[str]:
    with contextlib.closing(sqlite3.connect(db)) as con:
        return [row[0] for row in con.execute("SELECT name FROM sqlite_master")]


@pytest.mark.parametrize(
    "query", ["DROP TABLE t", "DELETE FROM t", "ATTACH 'other.db' AS o", "VACUUM INTO 'copy.db'"]
)
def test_sqlite_reader_is_read_only(
    query: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither the op nor its generated code changes the database or creates files."""
    # special characters of URIs in the path ('?' is not allowed in Windows file names)
    folder = tmp_path / ("a b#%" if os.name == "nt" else "a b?#%")
    folder.mkdir()
    db = folder / "data.db"
    with contextlib.closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE t (a INTEGER)")
        con.execute("INSERT INTO t VALUES (1)")
    monkeypatch.chdir(folder)
    params = sources.ReadSqlite.Params(path=str(db), query=query)
    with pytest.raises(Exception):  # noqa: B017, PT011
        sources.ReadSqlite.apply(params)
    with pytest.raises(Exception):  # noqa: B017, PT011
        exec(sources.ReadSqlite.to_code(params, [], "df"), _sqlite_namespace())
    assert _sqlite_names(db) == ["t"]
    assert sorted(p.name for p in folder.iterdir()) == ["data.db"]
    read = sources.ReadSqlite.Params(path=str(db), query="SELECT * FROM t")
    assert sources.ReadSqlite.apply(read)["a"].tolist() == [1]


def test_sqlite_reader_does_not_create_a_missing_file(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "missing.db"
    params = sources.ReadSqlite.Params(path=str(db), query="SELECT 1")
    with pytest.raises(sqlite3.OperationalError):
        sources.ReadSqlite.apply(params)
    with pytest.raises(sqlite3.OperationalError):
        exec(sources.ReadSqlite.to_code(params, [], "df"), _sqlite_namespace())
    assert not db.exists()


def test_vega_dataset_reader(session: Session) -> None:
    if not sources.ReadVegaDataset.available():
        pytest.skip("vega-datasets extra not installed")
    catalog = sources.vega_catalog()
    names = {item.name for item in catalog}
    assert {"cars", "seattle-weather", "stocks", "airports"} <= names
    # Non-tabular TopoJSON/graph/PNG entries are excluded
    assert not (names & {"world-110m", "us-10m", "miserables", "7zip"})
    # Bundled offline datasets appear first
    assert catalog[0].is_local

    record = sources.ReadVegaDataset.record(dataset="seattle-weather")
    node = session.add(record)
    result = session.materialize(node.id)
    assert len(result) > 1000
    assert {"date", "temp_max", "weather"} <= set(result.columns)

    code = session.code([node.id])
    assert "import vega_datasets" in code
    assert 'vega_datasets.data("seattle-weather")' in code
    namespace: dict = {}
    exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["df"], result)
    assert parser.parse(code, session.registry).records == [record]


def test_clipboard_reader(session: Session, monkeypatch) -> None:
    calls = []

    def fake_read_clipboard(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame({"a": [1]})

    monkeypatch.setattr(pd, "read_clipboard", fake_read_clipboard)
    node = session.add(sources.ReadClipboard.record())
    assert session.materialize(node.id)["a"].tolist() == [1]
    assert calls == [{"dtype_backend": "pyarrow"}]
    text = session.code([node.id])
    assert 'df = pd.read_clipboard(dtype_backend="pyarrow")' in text
    assert parser.parse(text, session.registry).records == [node.record]


def test_reader_code_roundtrip(session: Session) -> None:
    for record in [
        sources.ReadCsv.record(path="x.csv", sep=";", decimal=","),
        sources.ReadCsv.record(
            path="x.csv",
            sep=";",
            decimal=",",
            thousands=".",
            encoding="cp1252",
            header=None,
            skiprows=2,
            nrows=50,
            na_values=["-", "?"],
            keep_default_na=False,
            comment="#",
            quotechar="'",
            skipinitialspace=True,
            skip_blank_lines=False,
            on_bad_lines="skip",
        ),
        sources.ReadCsv.record(path="x.csv", header=1),
        sources.ReadCsv.record(
            path="x.csv",
            usecols=["a", "b"],
            names=["c1", "c2"],
            index_col=False,
            skipfooter=1,
            na_filter=False,
            true_values=["yes"],
            false_values=["no"],
            parse_dates=["c1"],
            date_format="%Y-%m-%d",
            dayfirst=True,
            quoting=3,
            doublequote=False,
            escapechar="\\",
            compression="gzip",
            encoding_errors="replace",
            engine="python",
            low_memory=False,
            float_precision="round_trip",
            dtype={"c1": "string"},
        ),
        sources.ReadParquet.record(path="x.parquet", columns=["a"], engine="pyarrow"),
        sources.ReadFeather.record(path="x.arrow", columns=["a"], use_threads=False),
        sources.ReadJson.record(
            path="x.json",
            orient="records",
            lines=True,
            encoding="utf-8",
            compression="gzip",
            nrows=25,
            dtype={"a": "string"},
            precise_float=True,
            encoding_errors="replace",
        ),
        sources.ReadJson.record(
            path="x.json",
            orient="records",
            lines=True,
            engine="pyarrow",
        ),
        sources.ReadJson.record(path="x.json", orient="values"),
        sources.ReadJson.record(path="x.json", engine="pyarrow"),
        sources.ReadJson.record(path="x.json", engine="pyarrow", dtype_backend="numpy_nullable"),
        sources.ReadJson.record(
            path="a/longer/path/to/the/export.json",
            engine="pyarrow",
            compression="gzip",
            encoding="utf-16",
            encoding_errors="replace",
        ),
        sources.ReadExcel.record(
            path="x.xlsx",
            sheet_name="Data",
            header=None,
            skiprows=2,
            usecols="A:C",
            nrows=50,
            na_values=["-"],
            keep_default_na=False,
            decimal=",",
            thousands=".",
            comment="#",
            parse_dates=["date"],
            dtype={"zip": "string"},
            engine="openpyxl",
        ),
        sources.ReadExcel.record(
            path="x.xlsx",
            sheet_name="Data",
            skipfooter=1,
            engine="openpyxl",
        ),
        sources.ReadClipboard.record(sep="\t", decimal=",", header=None, thousands="."),
        sources.ReadSqlite.record(
            path="x.db",
            query="SELECT * FROM t",
            coerce_float=False,
            parse_dates=["ts"],
            dtype={"id": "string"},
        ),
    ]:
        node = session.add(record)
        assert parser.parse(session.code([node.id]), session.registry).records == [record]
    assert 'pd.read_csv("x.csv", sep=";", decimal=",", dtype_backend="pyarrow")' in session.code()


def test_read_csv_advanced_options_apply_matches_code(
    session: Session, tmp_path: pathlib.Path
) -> None:
    csv_path = tmp_path / "messy.csv"
    csv_path.write_bytes(
        "# metadata\na; b; c\n1.000,5; -; ok\n2.500,25; N/A; yes\n".encode("cp1252")
    )
    record = sources.ReadCsv.record(
        path=str(csv_path),
        sep=";",
        decimal=",",
        thousands=".",
        encoding="cp1252",
        comment="#",
        na_values=["-"],
        skipinitialspace=True,
    )
    node = session.add(record)
    result = session.materialize(node.id)
    assert list(result.columns) == ["a", "b", "c"]
    assert result["a"].tolist() == [1000.5, 2500.25]
    assert result["b"].isna().tolist() == [True, True]
    namespace: dict = {}
    exec(session.code([node.id]), namespace)
    pd.testing.assert_frame_equal(namespace["df"], result)


def test_read_csv_header_none_stringifies_columns(session: Session, tmp_path: pathlib.Path) -> None:
    csv_path = tmp_path / "no_header.csv"
    csv_path.write_text("1,2.5\n3,4.5\n", encoding="utf-8")
    record = sources.ReadCsv.record(path=str(csv_path), header=None)
    node = session.add(record)
    result = session.materialize(node.id)
    assert list(result.columns) == ["0", "1"]
    code = session.code([node.id])
    assert ".rename(columns=str)" in code
    namespace: dict = {}
    exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["df"], result)
    assert parser.parse(code, session.registry).records == [record]


def test_read_json_and_excel_advanced_options_match_code(
    session: Session, tmp_path: pathlib.Path
) -> None:
    # JSON values orient stringifies integer columns
    jvals = tmp_path / "vals.json"
    jvals.write_text("[[1, 2.5], [3, 4.5]]", encoding="utf-8")
    rec_j = sources.ReadJson.record(path=str(jvals), orient="values")
    n_j = session.add(rec_j)
    res_j = session.materialize(n_j.id)
    assert list(res_j.columns) == ["0", "1"]
    code_j = session.code([n_j.id])
    assert ".rename(columns=str)" in code_j
    ns: dict = {}
    exec(code_j, ns)
    pd.testing.assert_frame_equal(ns["df"], res_j)
    assert parser.parse(code_j, session.registry).records == [rec_j]

    # ReadJson validation: nrows requires lines=True, the pyarrow engine records or lines
    with pytest.raises(ValueError, match="nrows"):
        sources.ReadJson.Params(path="a.json", nrows=10)
    with pytest.raises(ValueError, match="PyArrow"):
        sources.ReadJson.Params(path="a.json", orient="columns", engine="pyarrow")
    with pytest.raises(ValueError, match="date_unit, precise_float: not supported"):
        sources.ReadJson.Params(path="a.json", engine="pyarrow", date_unit="ms", precise_float=True)

    # Excel header=None stringifies columns + usecols / skiprows / na_values
    xp = tmp_path / "book.xlsx"
    pd.DataFrame({"a": [1, 2, 3], "b": ["-", "ok", "yes"], "c": [10, 20, 30]}).to_excel(
        xp, index=False
    )
    rec_x = sources.ReadExcel.record(
        path=str(xp), header=None, skiprows=1, usecols="A:B", na_values=["-"]
    )
    n_x = session.add(rec_x)
    res_x = session.materialize(n_x.id)
    assert list(res_x.columns) == ["0", "1"]
    assert res_x["1"].isna().tolist() == [True, False, False]
    code_x = session.code([n_x.id])
    ns_x: dict = {}
    exec(code_x, ns_x)
    pd.testing.assert_frame_equal(ns_x["df"], res_x)
    assert parser.parse(code_x, session.registry).records == [rec_x]


def test_writers_expanded_options(
    frame, formats: FormatRegistry, session: Session, tmp_path: pathlib.Path
) -> None:
    src = session.add(sources.InlineData.record(data=frame.to_dict("list")))

    # WriteCsv: header=False, na_rep, sep=";"
    csv_out = tmp_path / "custom.csv"
    formats.write(session, src.id, csv_out, sep=";", header=False, na_rep="MISSING")
    raw_csv = csv_out.read_text(encoding="utf-8")
    assert "MISSING" in raw_csv
    assert "k;x;i;s" not in raw_csv

    # WriteJson: JSON lines + validation
    jl_out = tmp_path / "out.jsonl"
    formats.write(session, src.id, jl_out, orient="records", lines=True)
    assert len(jl_out.read_text(encoding="utf-8").splitlines()) == len(frame)

    from datacook.engine.formats import WriteJson

    with pytest.raises(ValueError, match="records"):
        WriteJson.Params(orient="columns", lines=True)
    with pytest.raises(ValueError, match="indentation"):
        WriteJson.Params(orient="records", lines=True, indent=2)

    # WriteFeather with zstd compression
    ft_out = tmp_path / "out.feather"
    formats.write(session, src.id, ft_out, compression="zstd")
    pd.testing.assert_frame_equal(pd.read_feather(ft_out, dtype_backend="pyarrow"), frame)

    # WriteExcel with autofilter + startrow
    xl_out = tmp_path / "out.xlsx"
    formats.write(session, src.id, xl_out, autofilter=True, startrow=1, na_rep="N/A")
    read_back = pd.read_excel(xl_out, skiprows=1, dtype_backend="pyarrow")
    assert list(read_back.columns) == list(frame.columns)


def test_script_writer(frame, formats: FormatRegistry, session: Session, tmp_path) -> None:
    src = session.add(sources.InlineData.record(data=frame.to_dict("list")))
    head = session.add(rows.Head.record(n=2), [src])
    formats.write(session, head.id, tmp_path / "out.py")
    namespace: dict = {}
    exec((tmp_path / "out.py").read_text(), namespace)
    pd.testing.assert_frame_equal(namespace["df"], session.materialize(head.id))


def test_project_roundtrip(frame, formats: FormatRegistry, session: Session, tmp_path) -> None:
    frame.to_csv(tmp_path / "in.csv", index=False)
    src = formats.read(session, tmp_path / "in.csv")
    a = session.add(rows.SortRows.record(by=["x"]), [src], name="sorted", comment="by x")
    session.add(rows.Head.record(n=2), [a])
    path = tmp_path / "p.datacook"
    formats.write(session, a.id, path)
    data = json.loads(path.read_text())
    assert data["format"] == "datacook-project"
    assert data["version"] == project.VERSION
    assert data["nodes"][1]["op"] == "sort_rows"
    with Session() as loaded:
        project.load(loaded, path)
        assert loaded.nodes() == session.nodes()
        assert loaded.code() == session.code()
        last = loaded.nodes()[-1].id
        pd.testing.assert_frame_equal(loaded.materialize(last), session.materialize(last))


def test_project_errors(session: Session) -> None:
    with pytest.raises(project.ProjectError, match="not a DataCook"):
        project.from_dict(session, {"format": "x"})
    with pytest.raises(project.ProjectError, match="not a DataCook"):
        project.from_dict(session, [])  # type: ignore[arg-type]
    with pytest.raises(project.ProjectError, match="version"):
        project.from_dict(session, {"format": project.FORMAT, "version": True, "nodes": []})
    with pytest.raises(project.ProjectError, match="version"):
        project.from_dict(session, {"format": project.FORMAT, "version": 99, "nodes": []})
    with pytest.raises(project.ProjectError, match="list"):
        project.from_dict(session, {"format": project.FORMAT, "version": 1, "nodes": "bad"})
    bad = {"format": project.FORMAT, "version": 1, "nodes": [{"id": "a", "op": "nope"}]}
    with pytest.raises(project.ProjectError, match="nope"):
        project.from_dict(session, bad)


def test_reader_validation_and_compression_matching(
    formats: FormatRegistry, session: Session
) -> None:
    with pytest.raises(ValueError, match="nrows"):
        sources.ReadCsv.Params(path="a.csv", nrows=10, skipfooter=1)
    with pytest.raises(ValueError, match="nrows"):
        sources.ReadCsv.Params(path="a.csv", nrows=10, engine="pyarrow")
    with pytest.raises(ValueError, match="nrows"):
        sources.ReadJson.Params(path="a.jsonl", lines=True, nrows=10, engine="pyarrow")
    with pytest.raises(ValueError, match="nrows"):
        sources.ReadExcel.Params(path="a.xlsx", nrows=10, skipfooter=1)

    assert formats.reader_for("data.csv.gz") is sources.ReadCsv
    with pytest.raises(KeyError, match="no reader"):
        formats.reader_for("data.parquet.gz")
    assert formats.writer_for("data.csv.gz") is not None
    with pytest.raises(KeyError, match="no writer"):
        formats.writer_for("data.parquet.gz")

    # .rename(columns=str) on header="infer" must not be recognized as ReadCsv.
    code = (
        'df = pd.read_csv("init.csv", dtype_backend="pyarrow")\n\n'
        'df = pd.read_csv("x.csv", dtype_backend="pyarrow").rename(columns=str)\n'
    )
    parsed = parser.parse(code, session.registry)
    assert parsed.records[1].op_id == "custom_code"


def test_zero_still_means_none_for_skiprows_and_indent() -> None:
    """The forms' spin boxes show None at their minimum (`ge=1`); 0 is still read as None."""
    assert sources.ReadCsv.Params(path="x.csv", skiprows=0).skiprows is None
    assert sources.ReadExcel.Params(path="x.xlsx", skiprows=0).skiprows is None
    assert sources.ReadClipboard.Params(skiprows=0).skiprows is None
    assert WriteJson.Params(indent=0).indent is None
