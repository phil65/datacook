"""Group ops (O4): results, validation, code recognition, the group table, group steps.

apply == exec(to_code), parse(to_code) == record and golden code of every case are in
`tests/test_ops.py` (key columns) and `tests/test_ops_text_time.py` (time windows).
"""

import datetime as dt

import numpy as np
import pandas as pd
import pydantic
import pytest

from datacook.app import groupsteps
from datacook.engine import default_ops, parser
from datacook.engine.ops import OpError, groups
from tests.op_cases_text_time import frame as time_frame


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame({
        "g": ["a", "a", "b", "b", "b", None],
        "h": [1, 2, 1, 1, 2, 1],
        "x": [1.0, 3.0, 10.0, 20.0, 30.0, 5.0],
    }).convert_dtypes(dtype_backend="pyarrow")


def _parse(text: str) -> str:
    return parser.parse(text, default_ops(), ["df"]).records[0].op_id


# --- results -----------------------------------------------------------------------------


def test_get_groups_keeps_row_order(df: pd.DataFrame) -> None:
    out = groups.GetGroups.apply(
        groups.GetGroups.Params(by=["g", "h"], keys=[["b", 1], ["a", 2]]), df
    )
    assert out.index.tolist() == [1, 2, 3]
    dropped = groups.GetGroups.apply(
        groups.GetGroups.Params(by=["g"], keys=[["b"]], invert=True), df
    )
    assert dropped["x"].tolist() == [1.0, 3.0, 5.0]  # a missing key is in no group: kept


def test_get_groups_without_keys(df: pd.DataFrame) -> None:
    params = groups.GetGroups.Params(by=["g", "h"], keys=[["b", 1]], drop_keys=True)
    out = groups.GetGroups.apply(params, df)
    assert out.columns.tolist() == ["x"]
    assert out["x"].tolist() == [10.0, 20.0]
    assert groups.GetGroups.apply_head(params, 1, df).columns.tolist() == ["x"]
    data = time_frame()
    window = groups.GetGroups.Params(
        by=["g"],
        time_column="t",
        freq="1min",
        keys=[["a", "2024-03-31 03:00:00+02:00"]],
        key_types=["value", "timestamp"],
        drop_keys=True,
    )
    kept = groups.GetGroups.apply(window, data)
    assert "g" not in kept.columns
    assert "t" in kept.columns  # the time column is not a key column: it stays
    only_time = groups.GetGroups.Params(
        time_column="t", freq="1min", keys=[["2024-03-31 03:00:00+02:00"]],
        key_types=["timestamp"], drop_keys=True,
    )  # fmt: skip
    assert not only_time.drop_keys  # nothing to drop: canonical False
    steps = groupsteps.extract(groups.GroupKeys(by=["g"]), [("a",)], drop_keys=True)
    assert steps[0].record.params.drop_keys


@pytest.mark.parametrize(
    "text",
    [
        'df = df[pd.MultiIndex.from_frame(df[["g"]]).isin([("a",)])].drop(columns=["x"])',
        'df = df[pd.MultiIndex.from_frame(df[["g"]]).isin([("a",)])].drop(columns="g")',
        'df = df[pd.MultiIndex.from_frame(df[["g"]]).isin([("a",)])].drop(["g"], axis=1)',
    ],
)
def test_dropping_other_columns_stays_custom_code(text: str) -> None:
    assert _parse(text) == "custom_code"


def test_get_groups_typed_keys() -> None:
    frame = pd.DataFrame({
        "d": pd.array([dt.date(2024, 1, 1), dt.date(2024, 1, 2)], dtype="date32[pyarrow]"),
        "v": [1, 2],
    })
    params = groups.GetGroups.Params(by=["d"], keys=[["2024-01-02"]], key_types=["date"])
    assert groups.GetGroups.apply(params, frame)["v"].tolist() == [2]
    code = groups.GetGroups.to_code(params, ["df"], "df")
    assert (
        code == 'df = df[pd.MultiIndex.from_frame(df[["d"]]).isin([(datetime.date(2024, 1, 2),)])]'
    )
    assert groups.GetGroups.imports_for(params) == ("import pandas as pd", "import datetime")


@pytest.mark.parametrize("dtype", ["arrow", "numpy"])
def test_get_groups_of_the_repeated_hour(dtype: str) -> None:
    """The second 02:00 at the end of daylight saving time: the code finds it, too."""
    time = pd.date_range("2024-10-26 23:00", periods=8, freq="30min", tz="UTC")
    data = pd.DataFrame({"s": "a", "t": time.tz_convert("Europe/Berlin"), "v": range(8)})
    if dtype == "arrow":
        data = data.convert_dtypes(dtype_backend="pyarrow")
    hours = {"01:00:00+02:00": [0, 1], "02:00:00+02:00": [2, 3], "02:00:00+01:00": [4, 5]}
    for hour, kept in hours.items():
        params = groups.GetGroups.Params(
            by=["s"],
            time_column="t",
            freq="1h",
            keys=[["a", f"2024-10-27 {hour}"]],
            key_types=["value", "timestamp"],
        )
        assert groups.GetGroups.apply(params, data)["v"].tolist() == kept
        code = groups.GetGroups.to_code(params, ["df"], "df")
        zoned = f'pd.Timestamp("2024-10-27 {hour}").tz_convert(df["t"].dt.tz)'
        assert zoned in code
        namespace = {"pd": pd, "df": data}
        exec(code, namespace)
        assert namespace["df"]["v"].tolist() == kept
        parsed = parser.parse(code, default_ops(), ["df"])
        assert parsed.records == [groups.GetGroups.record(params)]
        # the code up to 2.24 did not find it: imported as custom code, it still does not
        assert _parse(code.replace('.tz_convert(df["t"].dt.tz)', "")) == "custom_code"


def test_filter_groups_by_size_and_mean(df: pd.DataFrame) -> None:
    big = groups.FilterGroups.Params(by=["g"], comparison=">=", value=3)
    assert groups.FilterGroups.apply(big, df)["g"].tolist() == ["b", "b", "b"]
    mean = groups.FilterGroups.Params(by=["g"], func="mean", column="x", comparison="<", value=5)
    assert groups.FilterGroups.apply(mean, df)["x"].tolist() == [1.0, 3.0]  # missing key: dropped


def test_filter_groups_by_duration() -> None:
    data = time_frame()
    params = groups.FilterGroups.Params(
        by=["g"], func="range", column="t", comparison=">", value="1 min", value_type="timedelta"
    )
    out = groups.FilterGroups.apply(params, data)
    assert out["g"].unique().tolist() == ["a", "b"]  # a: 1:50 min, b: 2:50 min
    params = params.model_copy(update={"value": "0 days 00:02:00"})
    assert groups.FilterGroups.apply(params, data)["g"].unique().tolist() == ["b"]


@pytest.mark.parametrize(
    ("func", "expected"),
    [
        ("mean", [2.0, 2.0, 20.0, 20.0, 20.0, None]),
        ("size", [2, 2, 3, 3, 3, None]),
        ("range", [2.0, 2.0, 20.0, 20.0, 20.0, None]),
        ("share", [0.25, 0.75, 1 / 6, 2 / 6, 3 / 6, None]),
        ("cumsum", [1.0, 4.0, 10.0, 30.0, 60.0, None]),
        ("cumcount", [0, 1, 0, 1, 2, None]),
        ("diff", [None, 2.0, None, 10.0, 10.0, None]),
        ("shift", [None, 1.0, None, 10.0, 20.0, None]),
    ],
)
def test_group_transform_values(df: pd.DataFrame, func: str, expected: list) -> None:
    params = groups.GroupTransform.Params(by=["g"], columns=["x"], func=func)
    out = groups.GroupTransform.apply(params, df)
    values = [None if pd.isna(v) else v for v in out[f"x_{func}"]]
    assert values == pytest.approx(expected, nan_ok=True)
    assert out.columns.tolist() == ["g", "h", "x", f"x_{func}"]


def test_group_transform_with_time_window() -> None:
    data = time_frame()
    params = groups.GroupTransform.Params(
        time_column="naive", freq="1min", columns=["epoch"], func="max", suffix="_last"
    )
    out = groups.GroupTransform.apply(params, data)
    assert out["epoch_last"].tolist() == [0, 120, 120, 660, 660, 720]


def test_unknown_columns_are_op_errors(df: pd.DataFrame) -> None:
    with pytest.raises(OpError, match="gone"):
        groups.GroupTransform.apply(groups.GroupTransform.Params(by=["gone"], columns=["x"]), df)
    with pytest.raises(OpError, match="gone"):
        groups.GetGroups.apply(groups.GetGroups.Params(by=["gone"], keys=[[1]]), df)


# --- params --------------------------------------------------------------------------------


def test_group_keys_validation() -> None:
    with pytest.raises(pydantic.ValidationError, match="key columns or a time column"):
        groups.GroupKeys(by=[])
    with pytest.raises(pydantic.ValidationError, match="needs a time window"):
        groups.GroupKeys(time_column="t")
    with pytest.raises(pydantic.ValidationError, match="Not a time window"):
        groups.GroupKeys(time_column="t", freq="every tuesday")
    with pytest.raises(pydantic.ValidationError, match="cannot also be a key"):
        groups.GroupKeys(by=["t"], time_column="t", freq="1D")
    assert groups.GroupKeys(by=["a"], freq="  ").freq is None
    with pytest.raises(pydantic.ValidationError, match="one value per key"):
        groups.GetGroups.Params(by=["a", "b"], keys=[["x"]])
    with pytest.raises(pydantic.ValidationError, match="column to aggregate"):
        groups.FilterGroups.Params(by=["a"], func="mean", value=1)


def test_params_are_canonical() -> None:
    """Values the code cannot tell apart give the same params (parse(to_code) == record)."""
    transform = groups.GroupTransform.Params
    assert transform(by=["a"], columns=["x"], suffix="_mean").suffix == ""
    assert transform(by=["a"], columns=["x"], func="rank", periods=3).periods == 1
    size = groups.FilterGroups.Params(by=["a"], column="x", value=1)
    assert size.column is None
    keys = groups.GetGroups.Params(by=["a"], keys=[[1]], key_types=["value"])
    assert keys.key_types is None
    stamp = groups.GetGroups.Params(by=["t"], keys=[["2024-03-01T12:00"]], key_types=["timestamp"])
    assert stamp.keys == [["2024-03-01 12:00:00"]]


# --- code recognition ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        'df = df[df.groupby(["g"])["x"].transform("mean", engine="numba") > 1]',
        'df = df[df.groupby(["g"], sort=False)["x"].transform("mean") > 1]',
        'df = df[df.groupby(["g"])["x"].transform("mean") > threshold]',
        'df = df.assign(x_mean=df.groupby(["g"])["x"].transform("mean"), y=1)',
        'df = df.assign(x_mean=df.groupby(["g"])["y"].transform("mean"))',
        'df = df.assign(x_mean=df.groupby("g")["x"].transform("mean"))',
        'df = df[pd.MultiIndex.from_frame(df[["g"]]).isin([("a",), (1.5, "b")])]',
        'df = df[pd.MultiIndex.from_frame(df[["g"]]).isin([("a",), (pd.Timestamp("2024"),)])]',
    ],
)
def test_other_code_stays_custom_code(text: str) -> None:
    assert _parse(text) == "custom_code"


# --- group table ------------------------------------------------------------------------------


def test_summarize_keys_size_span_and_stats() -> None:
    data = time_frame()
    keys = groups.GroupKeys(by=["g"])
    table = groups.summarize(data, keys, span_column="t", stats_column="x")
    assert table.n_keys == 1
    assert table.groups == 2
    assert table.rows == 6
    assert table.stats == ("count", "mean", "std", "min", "max", "sum")
    frame = table.frame
    assert frame.columns.tolist()[:5] == ["g", "size", "start", "end", "duration"]
    assert frame["g"].tolist() == ["a", "b"]
    assert frame["size"].tolist() == [3, 3]
    assert frame["duration"].tolist() == [pd.Timedelta("110s"), pd.Timedelta("170s")]
    assert frame["mean"].tolist() == pytest.approx([6.5 / 3, 5.0])


def test_summarize_time_windows_skip_empty_ones_and_cap() -> None:
    data = time_frame()
    keys = groups.GroupKeys(time_column="naive", freq="1min")
    full = groups.summarize(data, keys)
    assert full.groups == 4  # 00:59, 01:00, 01:01, 01:03 (01:02 has no rows)
    assert full.frame["size"].tolist() == [1, 2, 2, 1]
    assert not full.truncated
    table = groups.summarize(data, keys, limit=2)
    assert table.groups == 4
    assert table.truncated
    assert table.frame["naive"].tolist() == full.frame["naive"].tolist()[:2]


def test_summarize_key_named_like_a_statistic() -> None:
    frame = pd.DataFrame({"size": ["a", "b", "a"], "v": [1, 2, 3]})
    table = groups.summarize(frame, groups.GroupKeys(by=["size"]), stats_column="size")
    assert table.frame.columns.tolist() == ["size", "size", "count", "nunique"]
    assert table.frame.iloc[:, 1].tolist() == [2, 1]


def test_keep_and_drop_groups_of_key_columns() -> None:
    keys = groups.GroupKeys(by=["g", "h"])
    step = groupsteps.keep(keys, [("b", 1), ("a", 2)])
    assert step.name == "2 groups"
    assert step.record == groups.GetGroups.record(by=["g", "h"], keys=[["b", 1], ["a", 2]])
    drop = groupsteps.keep(keys, [("a", 1)], invert=True)
    assert drop.name == "Without a, 1"
    assert drop.record.params.invert
    steps = groupsteps.extract(keys, [("b", 1), ("a", 2)])
    assert [s.name for s in steps] == ["b, 1", "a, 2"]


def test_time_window_steps_are_one_get_groups_step() -> None:
    keys = groups.GroupKeys(by=["g"], time_column="t", freq="1D")
    first = pd.Timestamp("2024-01-01")
    third = pd.Timestamp("2024-01-03")
    step = groupsteps.keep(keys, [("a", first), ("b", third)], invert=True)
    assert step.record == groups.GetGroups.record(
        by=["g"],
        time_column="t",
        freq="1D",
        keys=[["a", "2024-01-01 00:00:00"], ["b", "2024-01-03 00:00:00"]],
        key_types=["value", "timestamp"],
        invert=True,
    )
    only_time = groups.GroupKeys(time_column="t", freq="1D")
    step = groupsteps.keep(only_time, [(first,)])
    assert step.name == "2024-01-01"
    assert step.record.params.keys == [["2024-01-01 00:00:00"]]


def test_unusable_selections() -> None:
    keys = groups.GroupKeys(by=["g"])
    with pytest.raises(groupsteps.SelectionError, match="Select one or more"):
        groupsteps.keep(keys, [])
    with pytest.raises(groupsteps.SelectionError, match="different types"):
        groupsteps.keep(keys, [(1,), (pd.Timestamp("2024-01-01"),)])
    with pytest.raises(groupsteps.SelectionError, match="missing"):
        groupsteps.keep(keys, [(float("nan"),)])


# --- review fixes -------------------------------------------------------------------------------


def test_negative_periods_read_back() -> None:
    record = groups.GroupTransform.record(by=["k"], columns=["x"], func="shift", periods=-2)
    code = groups.GroupTransform.to_code(record.params, ["df"], "df")
    assert code == 'df = df.assign(x_shift=df.groupby(["k"])["x"].shift(-2))'
    assert parser.parse(code, default_ops(), ["df"]).records == [record]


@pytest.mark.parametrize("arrow", [True, False])
def test_size_filter_without_any_key(arrow: bool) -> None:
    frame = pd.DataFrame({"k": [None, None], "t": [pd.NaT, pd.NaT], "x": [1.0, 2.0]})
    frame = frame.astype({"k": "float64", "t": "datetime64[ns]"})
    if arrow:
        frame = frame.convert_dtypes(dtype_backend="pyarrow")
    for params in (
        groups.FilterGroups.Params(by=["k"], comparison=">=", value=1),
        groups.FilterGroups.Params(time_column="t", freq="1D", comparison=">=", value=1),
    ):
        assert groups.FilterGroups.apply(params, frame).empty
        namespace = {"pd": pd, "df": frame}
        exec(groups.FilterGroups.to_code(params, ["df"], "df"), namespace)
        assert namespace["df"].empty


@pytest.mark.parametrize("arrow", [True, False])
@pytest.mark.parametrize(("func", "column"), [("size", None), ("nunique", "x"), ("mean", "x")])
def test_not_equal_drops_rows_of_no_group(arrow: bool, func: str, column: str | None) -> None:
    frame = pd.DataFrame({"g": ["a", "a", "b", None], "x": [1.0, 3.0, 10.0, 5.0]})
    if arrow:
        frame = frame.convert_dtypes(dtype_backend="pyarrow")
    params = groups.FilterGroups.Params(
        by=["g"], func=func, column=column, comparison="!=", value=1
    )
    out = groups.FilterGroups.apply(params, frame)
    assert out["g"].notna().all()
    record = groups.FilterGroups.record(params)
    code = groups.FilterGroups.to_code(params, ["df"], "df")
    assert ".pipe(lambda v: v.notna() & (v != 1))" in code
    assert parser.parse(code, default_ops(), ["df"]).records == [record]
    namespace = {"pd": pd, "df": frame}
    exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["df"], out)


def test_unknown_key_types_are_validation_errors() -> None:
    with pytest.raises(pydantic.ValidationError):
        groups.GetGroups.Params(by=["d"], keys=[["2024-01-01"]], key_types=["datetime"])
    with pytest.raises(pydantic.ValidationError, match="one type per key"):
        groups.GetGroups.Params(by=["a", "b"], keys=[[1, 2]], key_types=["value"])


# --- exact time windows (property test) -----------------------------------------------------------

FREQS = (
    *(freq for freq, _label in groupsteps.WINDOWS),
    "1W",
    "W-MON",
    "1ME",
    "1QE",
    "1YE",
    "2W",
    "1BME",
)


def _random_frame(seed: int, tz: str | None, days: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 400
    start = pd.Timestamp("2023-12-20 13:17:00")
    seconds = rng.integers(0, days * 24 * 3600, n)
    stamps = start + pd.to_timedelta(np.sort(seconds), unit="s")
    stamps = stamps.insert(5, pd.Timestamp("2024-03-31 23:59:59"))  # end of a week / month
    stamps = stamps.insert(6, pd.Timestamp("2024-03-31 00:00:00"))
    stamps = stamps.insert(7, pd.Timestamp("2024-03-31 12:00:00"))
    time = pd.Series(stamps)
    if tz is not None:
        time = time.dt.tz_localize(tz, nonexistent="shift_forward", ambiguous="NaT")
    frame = pd.DataFrame({
        "t": time.sample(frac=1, random_state=seed).reset_index(drop=True),
        "g": rng.choice(["a", "b", None], len(time)),
        "x": rng.random(len(time)),
    })
    return frame.convert_dtypes(dtype_backend="pyarrow") if seed % 2 else frame


@pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
@pytest.mark.parametrize("by", [None, ["g"]])
@pytest.mark.parametrize("freq", FREQS)
def test_selected_windows_are_exactly_the_groups(
    freq: str, by: list[str] | None, tz: str | None
) -> None:
    """Rows kept / dropped == the rows of exactly the chosen groups of pandas' groupby."""
    days = 20 if freq.endswith(("min", "h")) else 3 * 365  # not millions of empty windows
    frame = _random_frame(len(freq) + (3 if by else 0) + (5 if tz else 0), tz, days)
    keys = groups.GroupKeys(by=by, time_column="t", freq=freq)
    table = groups.summarize(frame, keys)
    indices = frame.groupby(groups.group_keys(keys)).indices
    rng = np.random.default_rng(len(table.frame))
    listed = [tuple(row) for row in table.frame.iloc[:, : table.n_keys].itertuples(index=False)]
    for size in {1, 2, min(7, len(listed))}:
        chosen = [listed[i] for i in sorted(rng.choice(len(listed), size, replace=False))]
        expected = np.sort(np.concatenate([indices[g if by else g[0]] for g in chosen]))
        record = groupsteps.keep(keys, chosen).record
        kept = groups.GetGroups.apply(record.params, frame)
        assert frame.index.get_indexer(kept.index).tolist() == expected.tolist()
        dropped = groups.GetGroups.apply(record.params.model_copy(update={"invert": True}), frame)
        assert len(kept) + len(dropped) == len(frame)
        code = groups.GetGroups.to_code(record.params, ["df"], "df")
        namespace = {"pd": pd, "df": frame}
        exec(code, namespace)
        pd.testing.assert_frame_equal(namespace["df"], kept)
        assert parser.parse(code, default_ops(), ["df"]).records == [record]


def test_window_steps_in_a_script_and_notebook() -> None:
    """Two window steps: their `groups` names do not clash; script and marimo read back."""
    from datacook.engine import Session, notebooks
    from datacook.engine.ops import dates, sources

    data = {"t": ["2024-01-01 10:00", "2024-01-02 11:00", "2024-01-08 09:00"], "x": [1, 2, 3]}
    with Session() as session:
        root = session.add(sources.InlineData.record(data=data))
        timed = session.add(dates.ToDatetime.record(columns=["t"]), [root.id])
        first = session.add(
            groups.GetGroups.record(
                time_column="t", freq="1W", keys=[["2024-01-07"]], key_types=["timestamp"]
            ),
            [timed.id],
        )
        second = session.add(
            groups.GetGroups.record(
                time_column="t", freq="1D", keys=[["2024-01-01"]], key_types=["timestamp"]
            ),
            [first.id],
            name="first day",
        )
        text = session.code()
        assert "groups = df.groupby" in text
        assert "groups2 = df.groupby" in text
        namespace: dict = {}
        exec(text, namespace)
        expected = session.materialize(second.id)
        pd.testing.assert_frame_equal(namespace["df"], expected)
        assert [s.record for s in parser.parse(text, session.registry).steps] == [
            n.record for n in session.nodes()
        ]
        cells = notebooks.cells({n.id: n for n in session.nodes()}, session.registry)
        notebook = notebooks.to_marimo(cells)
        assert "_groups = df2.groupby" in notebook  # cell-local names in marimo


# --- correlation per group -------------------------------------------------------------------


def _correlated_frame(seed: int, *, arrow: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 600
    frame = pd.DataFrame({
        "g": rng.choice(["a", "b", "c", None], n),
        "h": rng.choice([1.0, 2.0, np.nan], n),
        "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 9 * 86400, n), "s"),
        "x": rng.normal(size=n),
        "y": rng.normal(size=n),
    })
    frame.loc[rng.random(n) < 0.1, "x"] = np.nan
    frame.loc[rng.random(n) < 0.1, "y"] = np.nan
    frame["y"] += frame["x"] * seed / 4
    return frame.convert_dtypes(dtype_backend="pyarrow") if arrow else frame


KEYS = [
    groups.GroupKeys(by=["g"]),
    groups.GroupKeys(by=["g", "h"]),
    groups.GroupKeys(by=["g"], time_column="t", freq="1D"),
    groups.GroupKeys(time_column="t", freq="1W"),
]


@pytest.mark.parametrize("arrow", [True, False])
@pytest.mark.parametrize("keys", KEYS, ids=["key", "two_keys", "window", "window_only"])
def test_correlation_statistic_equals_pandas(keys: groups.GroupKeys, arrow: bool) -> None:
    """The dock's vectorised correlation == `Series.corr` per group (missing keys / values)."""
    frame = _correlated_frame(3, arrow=arrow)
    table = groups.summarize(frame, keys, stats_column="x", corr_column="y")
    assert table.stats[-1] == "corr"
    assert table.corr_column == "y"
    expected = frame.groupby(groups.group_keys(keys)).apply(
        lambda d: d["x"].astype("float64").corr(d["y"].astype("float64")), include_groups=False
    )
    labels = table.frame.iloc[:, : table.n_keys]
    index = pd.MultiIndex.from_frame(labels) if table.n_keys > 1 else pd.Index(labels.iloc[:, 0])
    np.testing.assert_allclose(
        table.frame["corr"].to_numpy(),
        expected.reindex(index).to_numpy(dtype="float64", na_value=np.nan),
        rtol=1e-9,
        equal_nan=True,
    )


def test_correlation_statistic_needs_numbers() -> None:
    frame = _correlated_frame(1, arrow=True)
    table = groups.summarize(frame, groups.GroupKeys(by=["h"]), stats_column="g", corr_column="x")
    assert "corr" not in table.stats
    assert table.corr_column is None
    constant = pd.DataFrame({"g": ["a", "a", "b"], "x": [1.0, 1.0, 2.0], "y": [1.0, 2.0, 3.0]})
    keys = groups.GroupKeys(by=["g"])
    table = groups.summarize(constant, keys, stats_column="x", corr_column="y")
    assert table.frame["corr"].isna().all()  # a constant column / a single pair: no value


@pytest.mark.parametrize("statistic", ["corr", "cov"])
@pytest.mark.parametrize("keys", KEYS[:3], ids=["key", "two_keys", "window"])
def test_correlation_per_group_equals_pandas(keys: groups.GroupKeys, statistic: str) -> None:
    """Each group's block == the matrix of that group's rows (`DataFrame.corr` / `cov`)."""
    frame = _correlated_frame(2, arrow=True)
    params = groups.GroupCorrelation.Params(
        **keys.model_dump(), columns=["x", "y"], statistic=statistic
    )
    out = groups.GroupCorrelation.apply(params, frame)
    names = keys.key_columns()
    assert out.columns.tolist() == [*names, "column", "x", "y"]
    blocks = 0
    for key, rows_of_group in frame.groupby(groups.group_keys(keys)):
        chosen = np.ones(len(out), dtype=bool)
        for name, value in zip(names, key, strict=True):
            chosen &= (out[name] == value).to_numpy(dtype=bool, na_value=False)
        if not chosen.any():
            continue  # an empty time window has no rows to compare
        blocks += 1
        mine = out[chosen].set_index("column")[["x", "y"]].astype("float64")
        theirs = getattr(rows_of_group[["x", "y"]].astype("float64"), statistic)()
        pd.testing.assert_frame_equal(mine, theirs, check_names=False, rtol=1e-9)
    assert blocks >= 3


def test_correlation_per_group_label_clash() -> None:
    frame = pd.DataFrame({"column": ["a", "b"], "x": [1.0, 2.0]})
    with pytest.raises(OpError, match="named 'column'"):
        groups.GroupCorrelation.apply(groups.GroupCorrelation.Params(by=["column"]), frame)
    frame = pd.DataFrame({"k": ["a", "b"], "column": [1.0, 2.0]})
    with pytest.raises(OpError, match="label column"):
        groups.GroupCorrelation.apply(groups.GroupCorrelation.Params(by=["k"]), frame)


def test_correlation_per_group_params_are_canonical() -> None:
    params = groups.GroupCorrelation.Params(by=["k"], statistic="cov", method="kendall")
    assert params.method == "pearson"  # the covariance has no method: not in the code
    params = groups.GroupCorrelation.Params(by=["k"], ddof=0)
    assert params.ddof == 1


# --- filter groups by an expression -------------------------------------------------------------


@pytest.mark.parametrize("arrow", [True, False])
@pytest.mark.parametrize("keys", KEYS, ids=["key", "two_keys", "window", "window_only"])
@pytest.mark.parametrize(
    "expr",
    [
        "size > 20 and x_mean < 0.1",
        "not x_max > 2 or y_range < 4",
        "x_mean != y_median",
        "size >= 5 & (x_std > 0.9 | x_count < 10)",
    ],
)
def test_expression_filter_equals_pandas(expr: str, keys: groups.GroupKeys, arrow: bool) -> None:
    """Kept rows == the groups whose aggregates (pandas, per group) meet the condition.

    Rows with a missing key are never kept.
    """
    frame = _correlated_frame(5, arrow=arrow)
    params = groups.FilterGroupsByExpression.Params(**keys.model_dump(), expr=expr)
    kept = groups.FilterGroupsByExpression.apply(params, frame)
    expected: list[int] = []
    for _key, rows_of_group in frame.groupby(groups.group_keys(keys)):
        x, y = rows_of_group["x"].astype("float64"), rows_of_group["y"].astype("float64")
        names = {
            "size": len(rows_of_group),
            "x_mean": x.mean(),
            "x_max": x.max(),
            "x_std": x.std(),
            "x_count": x.count(),
            "y_range": y.max() - y.min(),
            "y_median": y.median(),
        }
        condition = expr.replace("&", " and ").replace("|", " or ")
        if eval(condition, {}, names):  # the test's own expressions
            expected += frame.index.get_indexer(rows_of_group.index).tolist()
    assert frame.index.get_indexer(kept.index).tolist() == sorted(expected)
    namespace = {"pd": pd, "df": frame}
    exec(groups.FilterGroupsByExpression.to_code(params, ["df"], "df"), namespace)
    pd.testing.assert_frame_equal(namespace["df"], kept)


def test_expression_filter_names() -> None:
    frame = pd.DataFrame({"g": ["a", "a", "b"], "my col": [1.0, 5.0, 2.0], "a_b": [1, 1, 9]})
    params = groups.FilterGroupsByExpression.Params(by=["g"], expr="`my col_max` > 4")
    assert groups.FilterGroupsByExpression.aggregates(params) == {"my col_max": ("my col", "max")}
    assert groups.FilterGroupsByExpression.apply(params, frame)["g"].tolist() == ["a", "a"]
    code = groups.FilterGroupsByExpression.to_code(params, ["df"], "df")
    assert '"my col_max": df.groupby(["g"])["my col"].transform("max")' in code
    record = groups.FilterGroupsByExpression.record(params)
    assert parser.parse(code, default_ops(), ["df"]).records == [record]
    underscore = params.model_copy(update={"expr": "a_b_sum > 5"})
    assert groups.FilterGroupsByExpression.apply(underscore, frame)["g"].tolist() == ["b"]
    gone = groups.FilterGroupsByExpression.Params(by=["g"], expr="z_mean > 1")
    with pytest.raises(OpError, match="unknown columns"):
        groups.FilterGroupsByExpression.apply(gone, frame)


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("foo > 1", "Unknown name 'foo'"),
        ("x_size > 1", "Unknown name 'x_size'"),
        ("x_mean > 1\nsize > 2", "one line"),
        ("y = x_mean * 2", "one line"),
        ("@limit < size", "variables from outside"),
        ("x_mean.to_csv('f')", "to_csv"),
    ],
)
def test_expression_filter_rejects(expr: str, message: str) -> None:
    with pytest.raises(pydantic.ValidationError, match=message):
        groups.FilterGroupsByExpression.Params(by=["g"], expr=expr)


@pytest.mark.parametrize(
    "text",
    [
        'df = df[df.groupby(["g"]).ngroup().notna() & df[[]].assign(size=1).eval("size > 1")]',
        'df = df[df.groupby(["g"]).ngroup().notna() & df.eval("size > 1")]',
        'df = df[df.groupby(["g"]).ngroup().notna() & df[[]].eval("@x > 1")]',
    ],
)
def test_other_expression_code_stays_custom(text: str) -> None:
    assert _parse(text) == "custom_code"


# --- review fixes (#99) -------------------------------------------------------------------------


def test_long_range_code_with_minus_in_names() -> None:
    """A long range wraps between its two halves, never inside a name containing " - "."""
    frame = pd.DataFrame({
        "region - eu": ["a", "a", "b"],
        "price - usd": [1.0, 5.0, 2.0],
    })
    params = groups.FilterGroupsByExpression.Params(
        by=["region - eu"], expr="`price - usd_range` > 1 and size > 1"
    )
    code = groups.FilterGroupsByExpression.to_code(params, ["df"], "df")
    compile(code, "<step>", "exec")  # was a SyntaxError
    namespace = {"pd": pd, "df": frame}
    exec(code, namespace)
    expected = groups.FilterGroupsByExpression.apply(params, frame)
    pd.testing.assert_frame_equal(namespace["df"], expected)
    assert expected["region - eu"].tolist() == ["a", "a"]
    record = groups.FilterGroupsByExpression.record(params)
    assert parser.parse(code, default_ops(), ["df"]).records == [record]


def test_two_statements_are_no_condition() -> None:
    with pytest.raises(pydantic.ValidationError, match="one line"):
        groups.FilterGroupsByExpression.Params(by=["g"], expr="size > 0; x_mean > 0")


def test_correlation_columns_cannot_be_keys() -> None:
    with pytest.raises(pydantic.ValidationError, match="Key columns cannot be matrix columns"):
        groups.GroupCorrelation.Params(by=["k"], columns=["k", "x"])
    with pytest.raises(pydantic.ValidationError, match="Key columns cannot be matrix columns"):
        groups.GroupCorrelation.Params(time_column="t", freq="1D", columns=["t", "x"])


def test_modulo_of_an_aggregate_names_the_way_out() -> None:
    """Aggregates of Arrow columns are Arrow columns, for which pandas has no modulo."""
    frame = pd.DataFrame({"g": ["a", "a", "b"], "x": [1, 2, 4]})
    frame = frame.convert_dtypes(dtype_backend="pyarrow")
    op = groups.FilterGroupsByExpression
    with pytest.raises(OpError, match=r"astype\('Int64'\)"):
        op.apply(op.Params(by=["g"], expr="x_sum % 2 == 0"), frame)
    cast = op.Params(by=["g"], expr="x_sum.astype('Int64') % 2 == 0")
    assert op.apply(cast, frame)["g"].tolist() == ["b"]
