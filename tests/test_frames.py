"""Parallel row selection (`frames.take_rows` / `mask_rows`) gives exactly pandas' results.

The row ops (`sort_rows`, `filter_rows`, `filter_isin`, `filter_text`) take or filter the
columns of large frames in threads; small frames use pandas directly. These tests lower the
threshold so that the parallel path runs on small frames of every dtype family and compare
with the plain pandas call of the generated code.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from datacook.engine import frames
from datacook.engine.ops import missing, rows, strings


@pytest.fixture(autouse=True)
def parallel_always(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(frames, "PARALLEL_MIN_ROWS", 1)
    monkeypatch.setattr(frames.os, "cpu_count", lambda: 4)


def _arrow_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "i": pd.array(rng.integers(0, 5, n), dtype="int64[pyarrow]"),
        "f": pd.array(rng.normal(size=n).round(1), dtype="double[pyarrow]"),
        "s": pd.array(rng.choice(["x", "y", "z"], n), dtype="string[pyarrow]"),
        "t": pd.array(
            pd.date_range("2024-01-01", periods=n, freq="h"), dtype="timestamp[ns][pyarrow]"
        ),
        "b": pd.array(rng.random(n) < 0.5, dtype="bool[pyarrow]"),
        "d": pd.arrays.ArrowExtensionArray(pa.array(rng.choice(["p", "q"], n)).dictionary_encode()),
    })
    df.loc[[1, 7, 20], "f"] = None
    df.loc[[2, 9], "s"] = None
    df.loc[[3], "i"] = None
    return df


def _numpy_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "i": rng.integers(0, 5, n),
            "f": rng.normal(size=n).round(1),
            "s": rng.choice(["x", "y", "z"], n),  # pandas 3 default `str`
            "o": pd.Series(rng.choice(["x", "y"], n), dtype=object),
            "c": pd.Categorical(rng.choice(["lo", "hi"], n)),
            "m": pd.array(rng.integers(0, 3, n), dtype="Int64"),
            "t": pd.date_range("2024-01-01", periods=n, freq="D"),
        },
        index=pd.Index([f"r{i % 13}" for i in range(n)], name="key"),  # not unique
    )
    df.loc[df.index[[4, 5]], "f"] = np.nan
    df.loc[df.index[[6]], "m"] = pd.NA
    return df


FRAMES = {"arrow": _arrow_frame, "numpy": _numpy_frame}


def _same(result: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    assert list(result.dtypes) == list(expected.dtypes)


@pytest.mark.parametrize("kind", FRAMES)
@pytest.mark.parametrize(
    "params",
    [
        {"by": ["f"]},
        {"by": ["f"], "ascending": False},
        {"by": ["f"], "na_position": "first"},
        {"by": ["s", "f"], "ascending": [False, True]},
        {"by": ["i"], "kind": "stable"},
        {"by": ["i"], "kind": "mergesort", "ignore_index": True},
        {"by": ["t"]},  # already sorted: shallow copy, no take
        {"by": ["t"], "ignore_index": True},
        {"by": ["i", "i"]},  # duplicate keys: pandas path
    ],
)
def test_sort_rows_matches_pandas(kind: str, params: dict) -> None:
    df = FRAMES[kind]()
    record = rows.SortRows.record(**params)
    expected = df.sort_values(**record.params.model_dump())
    _same(rows.SortRows.apply(record.params, df), expected)


def test_sort_rows_unknown_column_raises_like_pandas() -> None:
    df = _arrow_frame()
    params = rows.SortRows.Params(by=["nope"])
    with pytest.raises(KeyError):
        rows.SortRows.apply(params, df)


@pytest.mark.parametrize("kind", FRAMES)
@pytest.mark.parametrize(
    "expr",
    [
        "f > 0",  # nullable mask on arrow frames: missing counts as False
        "i == 2 and s != 'x'",
        "f != f",  # none / only missing
        "i >= 0",  # keeps everything
        "i > 100",  # keeps nothing
    ],
)
def test_filter_rows_matches_query(kind: str, expr: str) -> None:
    df = FRAMES[kind]()
    _same(rows.FilterRows.apply(rows.FilterRows.Params(expr=expr), df), df.query(expr))


def test_filter_rows_index_name_and_errors_like_query() -> None:
    df = _numpy_frame()
    params = rows.FilterRows.Params(expr="key == 'r3'")
    _same(rows.FilterRows.apply(params, df), df.query("key == 'r3'"))
    for expr in ("i + 1", "new = i + 1"):  # not a row mask: same error as query
        with pytest.raises(Exception) as expected:  # noqa: PT011
            df.query(expr)
        with pytest.raises(type(expected.value)):
            rows.FilterRows.apply(rows.FilterRows.Params(expr=expr), df)


def test_filter_rows_duplicate_columns_uses_query() -> None:
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=["a", "a", "b"])
    _same(rows.FilterRows.apply(rows.FilterRows.Params(expr="b > 3"), df), df.query("b > 3"))


@pytest.mark.parametrize("kind", FRAMES)
@pytest.mark.parametrize("invert", [False, True])
def test_filter_isin_and_text_match_pandas(kind: str, invert: bool) -> None:
    df = FRAMES[kind]()
    mask = df["s"].isin(["x", "z"])
    params = rows.FilterIsIn.Params(column="s", values=["x", "z"], invert=invert)
    _same(rows.FilterIsIn.apply(params, df), df[~mask if invert else mask])
    text = strings.FilterText.Params(mode="startswith", pat="y", column="s", invert=invert)
    tmask = df["s"].str.startswith("y", na=False)
    _same(strings.FilterText.apply(text, df), df[~tmask if invert else tmask])


def test_take_rows_keeps_column_index_and_attrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _arrow_frame()
    df.columns = pd.MultiIndex.from_tuples([(c, "x") for c in df.columns])
    df.attrs["source"] = "test"
    order = np.arange(len(df))[::-1]
    result = frames.take_rows(df, order)
    _same(result, df.take(order))
    assert result.attrs == {"source": "test"}
    monkeypatch.setattr(frames, "PARALLEL_MIN_ROWS", 10**9)
    _same(frames.take_rows(df, order), df.take(order))


def test_large_frames_use_the_thread_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    pool = frames._row_pool()

    class Counting:
        def map(self, fn, items):
            items = list(items)
            calls.append(len(items))
            return pool.map(fn, items)

    monkeypatch.setattr(frames, "_row_pool", Counting)
    df = _arrow_frame()
    rows.SortRows.apply(rows.SortRows.Params(by=["f"]), df)
    rows.FilterRows.apply(rows.FilterRows.Params(expr="f > 0"), df)
    assert calls == [df.shape[1], df.shape[1]]
    monkeypatch.setattr(frames, "PARALLEL_MIN_ROWS", len(df) + 1)
    rows.SortRows.apply(rows.SortRows.Params(by=["f"]), df)
    assert len(calls) == 2


@pytest.mark.parametrize("kind", FRAMES)
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"subset": ["s"]},
        {"subset": ["s", "i"], "keep": "last"},
        {"subset": ["s"], "keep": False, "ignore_index": True},
    ],
)
def test_drop_duplicates_matches_pandas(kind: str, params: dict) -> None:
    df = FRAMES[kind]()
    record = rows.DropDuplicates.record(**params)
    expected = df.drop_duplicates(**record.params.model_dump())
    _same(rows.DropDuplicates.apply(record.params, df), expected)


def test_drop_duplicates_empty_frames_like_pandas() -> None:
    params = rows.DropDuplicates.Params(ignore_index=True)
    for df in (pd.DataFrame(index=[3, 4]), pd.DataFrame({"a": pd.Series([], dtype="int64")})):
        _same(rows.DropDuplicates.apply(params, df), df.drop_duplicates(ignore_index=True))


@pytest.mark.parametrize("kind", FRAMES)
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"how": "all"},
        {"subset": ["f"]},
        {"subset": ["f", "s"], "how": "all", "ignore_index": True},
        {"subset": []},
    ],
)
def test_drop_missing_matches_pandas(kind: str, params: dict) -> None:
    df = FRAMES[kind]()
    record = missing.DropMissing.record(**params)
    _same(missing.DropMissing.apply(record.params, df), df.dropna(**record.params.model_dump()))
    filter_params = missing.FilterMissing.Params(
        how=record.params.how, columns=params.get("subset")
    )
    part = df if filter_params.columns is None else df[filter_params.columns]
    expected = df[getattr(part.isna(), filter_params.how)(axis=1)]
    _same(missing.FilterMissing.apply(filter_params, df), expected)


def test_drop_missing_unknown_column_raises_like_pandas() -> None:
    df = _arrow_frame()
    with pytest.raises(KeyError):
        missing.DropMissing.apply(missing.DropMissing.Params(subset=["nope"]), df)


@pytest.mark.parametrize("kind", FRAMES)
@pytest.mark.parametrize(
    "params",
    [
        {"n": 7},
        {"n": 7, "random_state": 3},
        {"frac": 0.5},
        {"n": 60, "replace": True},
        {"frac": 1.5, "replace": True, "random_state": 9},
        {},
    ],
)
def test_sample_matches_pandas(kind: str, params: dict) -> None:
    df = FRAMES[kind]()
    record = rows.Sample.record(**params)
    expected = df.sample(**record.params.model_dump())
    _same(rows.Sample.apply(record.params, df), expected)


def test_sample_errors_like_pandas() -> None:
    df = _arrow_frame()
    for params in ({"n": 100}, {"n": 2, "frac": 0.1}):
        with pytest.raises(ValueError):  # noqa: PT011
            df.sample(**params)
        with pytest.raises(ValueError):  # noqa: PT011
            rows.Sample.apply(rows.Sample.Params(**params), df)


def test_more_row_ops_use_the_thread_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    pool = frames._row_pool()

    class Counting:
        def map(self, fn, items):
            calls.append("map")
            return pool.map(fn, items)

    monkeypatch.setattr(frames, "_row_pool", Counting)
    df = _arrow_frame()
    rows.DropDuplicates.apply(rows.DropDuplicates.Params(subset=["s"]), df)
    missing.DropMissing.apply(missing.DropMissing.Params(), df)
    missing.FilterMissing.apply(missing.FilterMissing.Params(), df)
    rows.Sample.apply(rows.Sample.Params(n=5), df)
    assert len(calls) == 4


def test_take_few_on_chunked_arrow_columns() -> None:
    whole = _arrow_frame()
    parts = [whole.iloc[a:b] for a, b in ((0, 7), (7, 8), (8, 20), (20, 40))]
    df = pd.concat(parts, ignore_index=True)
    df["u"] = pd.Series(["a", None] * (len(df) // 2), dtype="str")  # NaN-semantics strings
    df.attrs["source"] = "test"
    assert df["s"].array._pa_array.num_chunks == len(parts)
    rng = np.random.default_rng(3)
    for positions in (
        [],
        [0],
        [39, 0, 8, 7, 39, 20],  # unordered, repeated, chunk borders
        rng.permutation(len(df))[:15],
        np.arange(len(df)),
    ):
        result = frames.take_few(df, positions)
        _same(result, df.take(positions))
        assert result.attrs == {"source": "test"}
    numpy = _numpy_frame()
    _same(frames.take_few(numpy, [3, 1]), numpy.take([3, 1]))


def test_profile_samples_long_frames_but_counts_exact_values_on_every_row() -> None:
    n = 10_000
    frame = pd.DataFrame({
        "x": pd.array(np.arange(n, dtype=float), dtype="double[pyarrow]"),
        "s": pd.array(
            [f"v{i % 50}" if i % 10 else None for i in range(n)], dtype="string[pyarrow]"
        ),
        "b": pd.array(np.arange(n) % 2 == 0, dtype="bool[pyarrow]"),
    })
    full, sampled = frames.profile(frame, ["x", "s", "b"])
    assert sampled is None
    assert full["x"]["distinct"] == n
    small, sampled = frames.profile(frame, ["x", "s", "b"], max_rows=1000)
    assert sampled == 1000
    # exact on every row
    assert (small["x"]["min"], small["x"]["max"]) == (0, n - 1)
    assert small["s"]["missing"] == n // 10
    assert small["b"]["true"] == n // 2
    # of the sample, and named so
    assert small["x"]["distinct_in_sample"] == 1000
    assert "distinct" not in small["x"]
    assert sum(small["s"]["top_in_sample"].values()) <= 1000
    assert abs(small["x"]["mean"] - (n - 1) / 2) < n * 0.05


def test_free_in_pieces_frees_every_frame_and_keeps_shared_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frames go one piece (index, column array, Arrow chunk) at a time, each a GIL switch."""
    import threading
    import weakref

    switches: list[float] = []
    sleep, this_thread = frames.time.sleep, threading.get_ident()

    def count(seconds: float) -> None:
        """Only the test's own calls: threads of other tests may still sleep in a loop."""
        if threading.get_ident() == this_thread:
            switches.append(seconds)
        else:
            sleep(seconds)

    monkeypatch.setattr(frames.time, "sleep", count)
    chunked = pa.chunked_array([pa.array([1, 2]), pa.array([3, 4])])
    df = pd.DataFrame({
        "f": np.arange(4.0),
        "s": pd.array(list("abcd"), dtype="string[pyarrow]"),
        "c": pd.array(chunked, dtype=pd.ArrowDtype(pa.int64())),
    })
    shared = df[["s"]]  # copy-on-write: shares the "s" buffers
    series = pd.Series(pd.array([1.5, None], dtype="double[pyarrow]"))
    refs = [weakref.ref(df), weakref.ref(series)]
    pieces = len(frames._pieces(df)) + len(frames._pieces(series))
    objects: list[object] = [df, series, "not a frame"]
    del df, series
    frames.free_in_pieces(objects)
    assert objects == []
    assert all(ref() is None for ref in refs)
    assert len(switches) == pieces >= 1 + 3 + 2 + 1  # index, 3 arrays, 2 chunks of "c", ...
    assert shared["s"].tolist() == list("abcd")
