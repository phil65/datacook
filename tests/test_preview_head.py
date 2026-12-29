"""Previews compute only the rows they show (`Op.apply_head`), exactly.

For every op with a head path: `apply_head(params, n, df)` must equal
`apply(params, df).head(n)` (values, dtypes, index), on Arrow and NumPy frames with ties,
missing values at the start or end, NaN, non-unique indexes, and for `n` from 0 to more
than the rows. `Session.evaluate(..., head=n)` uses the path and returns the same head.
"""

import contextlib
import io
import pathlib
import sqlite3

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from datacook.engine import Session, frames
from datacook.engine.ops import OpError, dates, missing, rows, sources, strings


N = 300
HEADS = [0, 1, 5, 37, N + 10]


def _arrow_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    nulls = rng.random(N) < 0.1
    df = pd.DataFrame({
        "i": pd.array(rng.integers(0, 20, N), dtype="int64[pyarrow]"),  # many ties
        # + 0.0: no -0.0 (pandas' multi-key sort of Arrow floats fails on 0.0 and -0.0)
        "f": pd.array(rng.normal(size=N).round(1) + 0.0, dtype="double[pyarrow]"),
        "s": pd.array(rng.choice(["ab", "Cd", " x ", "yz"], N), dtype="large_string[pyarrow]"),
        "u": pd.array(rng.choice(["ab", "cd"], N), dtype="string[pyarrow]"),
        "t": pd.array(
            pd.date_range("2024-01-01", periods=N, freq="17h").to_numpy()[rng.permutation(N)],
            dtype="timestamp[ns][pyarrow]",
        ),
        "tz": pd.array(
            pd.date_range("2024-03-30", periods=N, freq="h", tz="Europe/Berlin"),
            dtype=pd.ArrowDtype(pa.timestamp("ns", "Europe/Berlin")),
        ),
        "b": pd.array(rng.random(N) < 0.5, dtype="bool[pyarrow]"),
    })
    # missing values only after the first rows (dtype-changing ops would show it)
    for column in ("i", "f", "s", "t"):
        df.loc[nulls & (np.arange(N) > 40), column] = None
    return df


def _numpy_frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "i": rng.integers(0, 20, N),
            "f": rng.normal(size=N).round(1) + 0.0,
            "s": rng.choice(["ab", "Cd", "yz"], N),  # pandas 3 `str` (NaN semantics)
            "o": pd.Series(rng.choice(["x", "y"], N), dtype=object),
            "c": pd.Categorical(rng.choice(["lo", "hi"], N)),
            "m": pd.array(rng.integers(0, 5, N), dtype="Int64"),
            "t": pd.date_range("2024-01-01", periods=N, freq="D"),
        },
    )
    df.loc[[60, 70, 200], ["f", "s", "t"]] = None  # not in the first rows
    df.loc[[80], "m"] = pd.NA
    return df.set_axis(pd.Index([f"r{i % 50}" for i in range(N)], name="key"))  # not unique


def _nan_frame() -> pd.DataFrame:
    """An Arrow float column with NaN values (not nulls) and nulls."""
    values = pa.array([3.0, float("nan"), None, 1.0, 2.0, float("nan"), 0.5] * 20)
    return pd.DataFrame({"f": pd.arrays.ArrowExtensionArray(values), "k": range(140)})


def _chunked_frame() -> pd.DataFrame:
    """Arrow columns of several chunks (like a Parquet file with row groups)."""
    df = _arrow_frame()
    return pd.concat([df.iloc[a : a + 70] for a in range(0, N, 70)])


FRAMES = {"arrow": _arrow_frame, "numpy": _numpy_frame, "chunked": _chunked_frame}


def _same_head(op, params, df: pd.DataFrame, n: int) -> pd.DataFrame | None:
    head = op.apply_head(params, n, df)
    expected = op.apply(params, df).head(n)
    if head is not None:
        pd.testing.assert_frame_equal(head, expected, check_exact=True)
        assert list(head.dtypes) == list(expected.dtypes)
    return head


SORTS = [
    {"by": ["i"]},  # arrow: stable; numpy: quicksort (full order, head taken)
    {"by": ["i"], "ascending": False},
    {"by": ["f"]},
    {"by": ["f"], "na_position": "first"},
    {"by": ["f"], "ascending": False, "na_position": "first"},
    {"by": ["s"], "ascending": False},
    {"by": ["t"]},
    {"by": ["i", "f"], "ascending": [False, True]},
    {"by": ["i", "s"], "na_position": "first", "ignore_index": True},
    {"by": ["i"], "kind": "stable"},
    {"by": ["i"], "kind": "mergesort", "ascending": False, "ignore_index": True},
    {"by": ["f"], "kind": "stable", "na_position": "first"},
]


@pytest.mark.parametrize("kind", FRAMES)
@pytest.mark.parametrize("params", SORTS, ids=str)
def test_sort_head(kind: str, params: dict) -> None:
    df = FRAMES[kind]()
    record = rows.SortRows.record(**params)
    for n in HEADS:
        assert _same_head(rows.SortRows, record.params, df, n) is not None


@pytest.mark.parametrize("kind", FRAMES)
def test_sort_head_more_keys(kind: str) -> None:
    df = FRAMES[kind]()
    numpy_keys = (["o"], ["c"], ["m"], ["c", "i"], ["m", "s"])
    for by in numpy_keys if kind == "numpy" else (["b"], ["tz"]):
        for ascending in (True, False):
            params = rows.SortRows.Params(by=by, ascending=ascending)
            for n in HEADS:
                _same_head(rows.SortRows, params, df, n)


def test_sort_head_with_nan_values() -> None:
    df = _nan_frame()
    for ascending in (True, False):
        for na_position in ("first", "last"):
            params = rows.SortRows.Params(by=["f"], ascending=ascending, na_position=na_position)
            for n in HEADS:
                _same_head(rows.SortRows, params, df, n)


def test_sort_head_uses_top_k_for_stable_sorts(monkeypatch: pytest.MonkeyPatch) -> None:
    found: list[bool] = []
    top_k = frames.top_k_candidates

    def spy(*args, **kwargs):
        result = top_k(*args, **kwargs)
        found.append(result is not None)
        return result

    monkeypatch.setattr(frames, "top_k_candidates", spy)
    df = _arrow_frame()
    _same_head(rows.SortRows, rows.SortRows.Params(by=["f"], ascending=False), df, 5)
    assert found == [True]
    numpy = _numpy_frame()
    _same_head(rows.SortRows, rows.SortRows.Params(by=["i"]), numpy, 5)  # unstable: no top-k
    _same_head(rows.SortRows, rows.SortRows.Params(by=["i", "f"]), numpy, 5)
    assert found == [True, True]


def test_top_k_candidates_contain_the_first_rows() -> None:
    rng = np.random.default_rng(5)
    for _ in range(20):
        values = rng.integers(0, 30, 500).astype(float)
        values[rng.random(500) < 0.2] = np.nan
        column = pd.Series(pd.array(values, dtype="double[pyarrow]"))
        column[column.isna()] = None
        for ascending in (True, False):
            for na_position in ("first", "last"):
                for n in (1, 10, 100):
                    found = frames.top_k_candidates(
                        column, n, ascending=ascending, na_position=na_position
                    )
                    order = column.sort_values(
                        ascending=ascending, na_position=na_position, kind="stable"
                    ).index[:n]
                    if found is not None:
                        assert set(order) <= set(found)


def test_sort_head_errors_like_apply() -> None:
    df = _arrow_frame()
    for params in (
        rows.SortRows.Params(by=["nope"]),
        rows.SortRows.Params(by=["i", "f"], ascending=[True]),
    ):
        with pytest.raises((KeyError, ValueError)):
            rows.SortRows.apply(params, df)
        head = rows.SortRows.apply_head(params, 5, df)
        assert head is None  # the full op runs (and raises)


FILTERS = [
    (rows.FilterRows, {"expr": "f > 0"}),
    (rows.FilterRows, {"expr": "i == 2 or s == 'ab'"}),
    (rows.FilterRows, {"expr": "i > 100"}),
    (rows.FilterIsIn, {"column": "s", "values": ["ab", "yz"]}),
    (rows.FilterIsIn, {"column": "i", "values": [1, 2], "invert": True}),
    (strings.FilterText, {"column": "s", "mode": "contains", "pat": "b"}),
    (strings.FilterText, {"column": "s", "mode": "startswith", "pat": "a", "invert": True}),
    (rows.Sample, {"n": 50}),
    (rows.Sample, {"frac": 0.5, "replace": True, "random_state": 4}),
    (rows.DropDuplicates, {}),
    (rows.DropDuplicates, {"subset": ["s"], "keep": "last"}),
    (rows.DropDuplicates, {"subset": ["s", "i"], "keep": False, "ignore_index": True}),
    (missing.DropMissing, {}),
    (missing.DropMissing, {"subset": ["f"], "how": "all", "ignore_index": True}),
    (missing.FilterMissing, {}),
    (missing.FilterMissing, {"columns": ["f", "s"], "how": "all"}),
]


@pytest.mark.parametrize("kind", FRAMES)
@pytest.mark.parametrize(("op", "params"), FILTERS, ids=str)
def test_filter_heads(kind: str, op, params: dict) -> None:
    df = FRAMES[kind]()
    record = op.record(**params)
    for n in HEADS:
        assert _same_head(op, record.params, df, n) is not None


def test_filter_head_errors_like_apply() -> None:
    df = _arrow_frame()
    for expr in ("i + 1", "nope > 1"):
        params = rows.FilterRows.Params(expr=expr)
        with pytest.raises(Exception) as expected:  # noqa: PT011
            rows.FilterRows.apply(params, df)
        head = None
        with contextlib.suppress(type(expected.value)):  # the same error, or None
            head = rows.FilterRows.apply_head(params, 5, df)
        assert head is None  # (then `apply` runs and raises)


ROWWISE = [
    (strings.ChangeCase, {"columns": ["s", "u"], "case": "upper"}),
    (strings.Strip, {"columns": ["s"]}),
    (strings.Replace, {"columns": ["s"], "pat": "[a-c]", "repl": "_", "regex": True}),
    (strings.Slice, {"columns": ["s"], "start": 1}),
    (strings.Pad, {"columns": ["s"], "width": 5, "fillchar": "0"}),
    (strings.Length, {"columns": ["s", "u"]}),
    (strings.Repeat, {"columns": ["s"], "repeats": 3}),
    (strings.Test, {"columns": ["s"], "mode": "contains", "pat": "b"}),
    (dates.DatetimeParts, {"column": "t", "parts": ["year", "month", "day_of_week", "hour"]}),
    (dates.DatetimeParts, {"column": "t", "parts": ["day_name", "month_name"]}),
    (dates.Strftime, {"columns": ["t"], "date_format": "%d.%m.%Y"}),
    (dates.TzConvert, {"columns": ["tz"], "tz": "UTC"}),
]


@pytest.mark.parametrize("kind", ["arrow", "chunked"])
@pytest.mark.parametrize(("op", "params"), ROWWISE, ids=str)
def test_rowwise_heads_on_arrow_columns(kind: str, op, params: dict) -> None:
    df = FRAMES[kind]()
    record = op.record(**params)
    for n in HEADS:
        assert (_same_head(op, record.params, df, n) is not None) == (n > 0)


@pytest.mark.parametrize("pat", [r"(?P<word>[a-z]+)-(?P<number>[0-9]+)", r"(?P<word>\w+)-(\d+)"])
def test_extract_head(pat: str) -> None:
    """The first chunk has no matches. The groups still determine all output columns."""
    values = pd.array([None, "!", "Müller-1", "abc-42", None], dtype="large_string[pyarrow]")
    df = pd.DataFrame({"s": values}, index=[1, 1, 2, 2, 3])
    df = pd.concat([df.iloc[:2], df.iloc[2:]])
    df.columns = pd.Index(["s"], dtype=object)  # a one-row assignment keeps this dtype
    params = strings.Extract.Params(column="s", pat=pat)
    for n in (0, 1, 2, 4, 10):
        assert (_same_head(strings.Extract, params, df, n) is not None) == (n > 1)


def test_rowwise_heads_skip_other_dtypes() -> None:
    """NumPy / NaN-semantics columns: the result dtype can depend on later rows."""
    df = _numpy_frame()
    for op, params in (
        (strings.Length, {"columns": ["s"]}),  # `str`: float64 with NaN, int64 without
        (strings.ChangeCase, {"columns": ["o"]}),
        (dates.DatetimeParts, {"column": "t", "parts": ["year"]}),  # float64 with NaT
    ):
        assert op.apply_head(op.record(**params).params, 5, df) is None
    assert strings.Extract.apply_head(strings.Extract.Params(column="s", pat="(.)"), 5, df) is None
    # why: the dtype would differ (int64 on the head, float64 with the NaN of later rows)
    params = strings.Length.Params(columns=["s"])
    expected = strings.Length.apply(params, df).head(5)
    assert strings.Length.apply(params, df.head(5))["s_len"].dtype != expected["s_len"].dtype


def test_ops_without_a_head_path_return_none() -> None:
    df = _arrow_frame()
    assert strings.Split.apply_head(strings.Split.Params(column="s", pat="b"), 2, df) is None


# --- session --------------------------------------------------------------------------------


@pytest.fixture
def session(tmp_path):
    path = tmp_path / "data.parquet"
    _arrow_frame().to_parquet(path)
    with Session() as s:
        yield s, s.add(sources.ReadParquet.record(path=str(path)))


@pytest.mark.parametrize(
    "record",
    [
        rows.SortRows.record(by=["f"], ascending=False),
        rows.FilterRows.record(expr="i > 3"),
        strings.ChangeCase.record(columns=["s"], case="upper"),
        rows.Head.record(n=50),  # no head path: full op, then its head
    ],
    ids=lambda r: r.op_id,
)
def test_session_evaluate_head(session, record, monkeypatch: pytest.MonkeyPatch) -> None:
    s, source = session
    full = s.evaluate(record, [source])
    op = s.registry[record.op_id]
    called: list[int] = []
    original = op.apply_head.__func__

    def spy(cls, params, n, *inputs):
        called.append(n)
        return original(cls, params, n, *inputs)

    monkeypatch.setattr(op, "apply_head", classmethod(spy))
    head = s.evaluate(record, [source], head=7)
    assert called == [7]
    pd.testing.assert_frame_equal(head, full.head(7), check_exact=True)


def test_extract_preview_rows(session, monkeypatch: pytest.MonkeyPatch) -> None:
    s, source = session
    record = strings.Extract.record(column="u", pat=r"(?P<word>\w+)")
    full = s.evaluate(record, [source])
    seen: list[int] = []
    apply = strings.Extract.apply

    def spy(cls, params, frame):
        seen.append(len(frame))
        return apply(params, frame)

    monkeypatch.setattr(strings.Extract, "apply", classmethod(spy))
    head = s.evaluate(record, [source], head=7)
    assert seen == [7]
    pd.testing.assert_frame_equal(head, full.head(7), check_exact=True)


def test_session_evaluate_head_errors_are_op_errors(session) -> None:
    s, source = session
    with pytest.raises(OpError):
        s.evaluate(rows.FilterRows.record(expr="nope > 1"), [source], head=5)
    with pytest.raises(OpError, match="capture groups"):
        s.evaluate(strings.Extract.record(column="s", pat="no group"), [source], head=5)


def test_drop_duplicates_head_checks_a_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """keep="first": a growing prefix is enough (also when it has to grow)."""
    monkeypatch.setattr(rows, "PREFIX_ROWS", 8)
    seen: list[int] = []
    mask = rows.DropDuplicates._mask.__func__

    def spy(cls, params, frame):
        seen.append(len(frame))
        return mask(cls, params, frame)

    monkeypatch.setattr(rows.DropDuplicates, "_mask", classmethod(spy))
    for make in FRAMES.values():
        df = make()
        for subset in (["s"], ["i", "s"], None):
            params = rows.DropDuplicates.Params(subset=subset)
            for n in (1, 3, 5, 40):
                seen.clear()
                assert _same_head(rows.DropDuplicates, params, df, n) is not None
                assert seen[0] < N  # a prefix first


def _many_values_frame(kind: str) -> pd.DataFrame:
    """Columns with many distinct values (each about 3 times), so a prefix narrows."""
    rng = np.random.default_rng(5)
    n = 2000
    k = rng.integers(0, n // 3, n)
    f = (k % 7 - 3) * 0.5  # 0.0 and -0.0, NaN below
    f[rng.random(n) < 0.05] = np.nan
    f[k % 11 == 0] = -0.0
    df = pd.DataFrame({
        "k": k,
        "s": [f"v{v}" for v in k],
        "f": f,
        "o": pd.Series([v % 5 if v % 2 else float(v % 5) for v in k], dtype=object),
        "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(k, unit="h"),
        "m": pd.array(k % 400, dtype="Int64"),
        "b": k % 2 == 0,
    })
    df.loc[rng.random(n) < 0.05, ["s", "t", "m"]] = None
    df.loc[3, ["s", "m"]] = None  # missing values in the prefix too
    if kind == "numpy":
        return df.set_axis(pd.Index([f"r{i % 97}" for i in range(n)]))  # not unique
    arrow = frames.to_arrow_dtypes(df.drop(columns=["o"])).assign(o=df["o"])
    if kind == "chunked":
        return pd.concat([arrow.iloc[a : a + 300] for a in range(0, n, 300)])
    return arrow


@pytest.mark.parametrize("kind", ["numpy", "arrow", "chunked"])
@pytest.mark.parametrize("keep", ["last", False])
@pytest.mark.parametrize(
    "subset",
    [["k"], ["s"], ["t"], ["m"], ["k", "f"], ["s", "o", "b"], ["f"], ["o"], None],
    ids=str,
)
def test_drop_duplicates_last_head_narrows(
    monkeypatch: pytest.MonkeyPatch, kind: str, keep: str | bool, subset: list[str] | None
) -> None:
    """keep="last" / False: a prefix plus the rows that can equal its rows, exactly."""
    monkeypatch.setattr(rows, "NARROW_PREFIX_ROWS", 16)
    found: list[bool] = []
    narrow = rows.DropDuplicates._prefix_kept_last.__func__

    def spy(cls, params, frame, n):
        result = narrow(cls, params, frame, n)
        found.append(result is not None)
        return result

    monkeypatch.setattr(rows.DropDuplicates, "_prefix_kept_last", classmethod(spy))
    df = _many_values_frame(kind)
    for ignore_index in (False, True):
        params = rows.DropDuplicates.Params(subset=subset, keep=keep, ignore_index=ignore_index)
        for n in (0, 1, 3, 5, 40, 3000):
            assert _same_head(rows.DropDuplicates, params, df, n) is not None
    narrows = subset not in (["f"], ["o"])
    assert any(found) == narrows  # floats / objects alone are not narrowed on


def test_drop_duplicates_last_head_gives_up_early(monkeypatch: pytest.MonkeyPatch) -> None:
    """keep="last" where the first rows are never the last of their values: one round."""
    monkeypatch.setattr(rows, "NARROW_PREFIX_ROWS", 16)
    taken: list[int] = []
    take = frames.take_rows

    def spy(frame, positions):
        taken.append(len(positions))
        return take(frame, positions)

    monkeypatch.setattr(frames, "take_rows", spy)
    df = pd.DataFrame({"k": pd.array(np.arange(20_000) % 1000, dtype="int64[pyarrow]")})
    params = rows.DropDuplicates.Params(subset=["k"], keep="last")
    assert rows.DropDuplicates._prefix_kept_last(params, df, 5) is None
    assert len(taken) <= 1
    _same_head(rows.DropDuplicates, params, df, 5)  # the whole frame is checked instead


# --- readers: the preview reads only the start of the file ----------------------------------

R = 500  # rows of the reader files (several Parquet row groups / Feather record batches)
READER_HEADS = [0, 1, 7, R + 10]


def _reader_frame() -> pd.DataFrame:
    """Types every format stores; missing values only after the first rows."""
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "i": rng.integers(-50, 50, R),
        "f": rng.normal(size=R).round(3),
        "s": rng.choice(["alpha", "beta", "gamma, delta", 'q"uote'], R),
        "b": rng.random(R) < 0.5,
        "t": pd.date_range("2024-01-01", periods=R, freq="37min"),
    })
    df.loc[[300, 410], ["f", "s"]] = None
    return df


def _write_readers(tmp_path) -> dict[str, str]:
    """One file per format (and variant); keys name them."""
    import sqlite3

    df = _reader_frame()
    paths = {}
    paths["parquet"] = str(tmp_path / "plain.parquet")
    df.to_parquet(paths["parquet"], row_group_size=64)
    # a RangeIndex not starting at 0, with a name: restored from the pandas metadata
    paths["parquet_range"] = str(tmp_path / "range.parquet")
    df.set_axis(pd.RangeIndex(10, 10 + 2 * R, 2, name="row")).to_parquet(
        paths["parquet_range"], row_group_size=64
    )
    paths["parquet_index"] = str(tmp_path / "index.parquet")  # a stored index column
    df.set_index("s").assign(c=pd.Categorical(df["s"].fillna("x"))).to_parquet(
        paths["parquet_index"], row_group_size=64
    )
    paths["feather"] = str(tmp_path / "data.feather")
    df.to_feather(paths["feather"], chunksize=64)
    paths["csv"] = str(tmp_path / "data.csv")
    df.to_csv(paths["csv"], index=False)
    paths["csv_gz"] = str(tmp_path / "data.csv.gz")
    df.to_csv(paths["csv_gz"], index=False, sep=";")
    paths["jsonl"] = str(tmp_path / "data.jsonl")
    df.to_json(paths["jsonl"], orient="records", lines=True, date_format="iso")
    paths["xlsx"] = str(tmp_path / "data.xlsx")
    df.head(120).to_excel(paths["xlsx"], index=False)
    paths["sqlite"] = str(tmp_path / "data.sqlite")
    with contextlib.closing(sqlite3.connect(paths["sqlite"])) as con:
        df.assign(t=df["t"].astype(str)).to_sql("data", con, index=False)
    return paths


READER_CASES = [
    ("parquet", sources.ReadParquet, {}),
    ("parquet", sources.ReadParquet, {"columns": ["s", "i"], "dtype_backend": "numpy_nullable"}),
    ("parquet_range", sources.ReadParquet, {}),
    ("parquet_range", sources.ReadParquet, {"columns": ["t"]}),
    ("parquet_index", sources.ReadParquet, {}),
    ("parquet_index", sources.ReadParquet, {"columns": ["c", "f"]}),
    ("feather", sources.ReadFeather, {}),
    ("feather", sources.ReadFeather, {"columns": ["t", "s"], "dtype_backend": "numpy_nullable"}),
    ("csv", sources.ReadCsv, {}),
    ("csv", sources.ReadCsv, {"usecols": ["s", "f"], "dtype_backend": "numpy_nullable"}),
    ("csv", sources.ReadCsv, {"sep": None, "engine": "python", "nrows": 3}),  # user's nrows
    ("csv", sources.ReadCsv, {"engine": "pyarrow"}),
    ("csv", sources.ReadCsv, {"engine": "pyarrow", "usecols": ["t", "i"], "index_col": "i"}),
    ("csv", sources.ReadCsv, {"engine": "pyarrow", "dtype_backend": "numpy_nullable"}),
    ("csv_gz", sources.ReadCsv, {"engine": "pyarrow", "sep": ";", "header": None}),
    ("jsonl", sources.ReadJson, {"lines": True}),
    ("jsonl", sources.ReadJson, {"lines": True, "dtype_backend": "numpy_nullable"}),
    ("xlsx", sources.ReadExcel, {}),
    ("xlsx", sources.ReadExcel, {"usecols": "A:C", "skiprows": 2, "header": None}),
    ("sqlite", sources.ReadSqlite, {"query": "SELECT * FROM data"}),
    ("sqlite", sources.ReadSqlite, {"query": "SELECT s, t FROM data", "parse_dates": ["t"]}),
    (
        "sqlite",
        sources.ReadSqlite,
        {"query": "SELECT i, f FROM data", "dtype_backend": "numpy_nullable", "dtype": "string"},
    ),
]


@pytest.fixture(scope="module")
def reader_files(tmp_path_factory) -> dict[str, str]:
    return _write_readers(tmp_path_factory.mktemp("readers"))


@pytest.mark.parametrize(("file", "op", "params"), READER_CASES, ids=str)
def test_reader_heads_equal_the_full_read(
    reader_files, file: str, op, params: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, "CSV_PREFIX_BYTES", 512)  # the prefix has to grow
    record = op.Params(path=reader_files[file], **params)
    full = op.apply(record)
    for n in READER_HEADS:
        head = op.apply_head(record, n)
        assert head is not None, n
        pd.testing.assert_frame_equal(head, full.head(n), check_exact=True)
        assert list(head.dtypes) == list(full.dtypes)


def test_reader_heads_read_only_the_start(reader_files, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reader call gets only the start of the file or is asked for the shown rows only.

    Parquet, Feather, PyArrow CSV: a buffer of the first rows; the others: `nrows`, SQLite
    `chunksize`.
    """
    monkeypatch.setattr(sources, "CSV_PREFIX_BYTES", 512)
    calls: list[tuple[str, object, dict]] = []
    for name in ("read_parquet", "read_feather", "read_csv", "read_json", "read_excel"):
        original = getattr(pd, name)

        def spy(source, *args, __name=name, __original=original, **kwargs):
            calls.append((__name, source, kwargs))
            return __original(source, *args, **kwargs)

        monkeypatch.setattr(pd, name, spy)
    original_sql = pd.read_sql_query

    def sql_spy(query, con, **kwargs):
        calls.append(("read_sql_query", query, kwargs))
        return original_sql(query, con, **kwargs)

    monkeypatch.setattr(pd, "read_sql_query", sql_spy)
    cases = [
        ("parquet", sources.ReadParquet, {}),
        ("feather", sources.ReadFeather, {}),
        ("csv", sources.ReadCsv, {"engine": "pyarrow"}),
        ("csv", sources.ReadCsv, {}),
        ("jsonl", sources.ReadJson, {"lines": True}),
        ("xlsx", sources.ReadExcel, {}),
        ("sqlite", sources.ReadSqlite, {"query": "SELECT * FROM data"}),
    ]
    size = pathlib.Path(reader_files["csv"]).stat().st_size
    with Session() as s:
        for file, op, params in cases:
            calls.clear()
            head = s.evaluate(op.record(path=reader_files[file], **params), head=4)
            assert len(head) == 4
            [(_name, source, kwargs)] = calls
            if op is sources.ReadSqlite:
                assert kwargs["chunksize"] == 4
            elif "engine" in params or op in {sources.ReadParquet, sources.ReadFeather}:
                assert isinstance(source, io.BytesIO), op.id
                assert len(source.getvalue()) < size
            else:
                assert source == reader_files[file]
                assert kwargs["nrows"] == 4


def test_reader_heads_fall_back_to_the_full_read(tmp_path) -> None:
    """None (the full read) where the start of the file is not enough or not safe to cut."""
    path = tmp_path / "data.csv"
    _reader_frame().to_csv(path, index=False)
    for params in (
        {"skipfooter": 1},
        {"engine": "pyarrow", "encoding": "utf-16"},
        {"engine": "pyarrow", "compression": "zip"},
    ):
        csv_params = sources.ReadCsv.Params(path=str(path), **params)
        assert sources.ReadCsv.apply_head(csv_params, 5) is None
    json_params = sources.ReadJson.Params(path=str(path), lines=False)
    assert sources.ReadJson.apply_head(json_params, 5) is None
    tar = tmp_path / "data.csv.tar"
    tar.write_bytes(b"")
    tar_params = sources.ReadCsv.Params(path=str(tar), engine="pyarrow")
    assert sources.ReadCsv.apply_head(tar_params, 5) is None


def test_sqlite_head_is_read_only(tmp_path: pathlib.Path) -> None:
    """The preview of a query must not change the database (as the full read, #8)."""
    db = tmp_path / "test.db"
    with contextlib.closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE t(a INTEGER)")
        con.execute("INSERT INTO t VALUES (1)")
        con.commit()
    params = sources.ReadSqlite.Params(path=str(db), query="DELETE FROM t RETURNING a")
    with pytest.raises(Exception, match="readonly"):
        sources.ReadSqlite.apply_head(params, 5)
    with contextlib.closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT count(*) FROM t").fetchone() == (1,)
    missing = sources.ReadSqlite.Params(path=str(tmp_path / "missing.db"), query="SELECT 1")
    with pytest.raises(Exception):  # noqa: B017, PT011
        sources.ReadSqlite.apply_head(missing, 5)
    assert not (tmp_path / "missing.db").exists()
