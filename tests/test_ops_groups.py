"""Group ops (O4): results, validation, code recognition, the group table, group steps.

apply == exec(to_code), parse(to_code) == record and golden code of every case are in
`tests/test_ops.py` (key columns) and `tests/test_ops_text_time.py` (time windows).
"""

import datetime as dt

import pandas as pd
import pydantic
import pytest

from datacook.app import groupsteps
from datacook.engine import default_ops, parser
from datacook.engine.ops import OpError, groups, rows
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
    with pytest.raises(pydantic.ValidationError, match="one value per key column"):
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


def test_window_bounds() -> None:
    day = pd.Timestamp("2024-03-31", tz="Europe/Berlin")
    assert groups.window_bounds(day, "1D") == (
        day,
        pd.Timestamp("2024-04-01", tz="Europe/Berlin"),
        "left",
    )
    sunday = pd.Timestamp("2024-03-10")
    assert groups.window_bounds(sunday, "1W") == (pd.Timestamp("2024-03-03"), sunday, "right")


# --- steps from chosen groups (app.groupsteps, Qt-free) ------------------------------------------


def test_keep_and_drop_groups_of_key_columns(df: pd.DataFrame) -> None:
    keys = groups.GroupKeys(by=["g", "h"])
    [step] = groupsteps.keep(keys, [("b", 1), ("a", 2)])
    assert step.name == "2 groups"
    assert step.record == groups.GetGroups.record(by=["g", "h"], keys=[["b", 1], ["a", 2]])
    [drop] = groupsteps.keep(keys, [("a", 1)], invert=True)
    assert drop.name == "Without a, 1"
    assert drop.record.params.invert
    chains = groupsteps.extract(keys, [("b", 1), ("a", 2)])
    assert [[s.name for s in chain] for chain in chains] == [["b, 1"], ["a, 2"]]


def test_time_window_steps() -> None:
    keys = groups.GroupKeys(by=["g"], time_column="t", freq="1D")
    first = pd.Timestamp("2024-01-01")
    third = pd.Timestamp("2024-01-03")
    steps = groupsteps.keep(keys, [("a", first), ("a", third)])
    assert steps[0].record == groups.GetGroups.record(by=["g"], keys=[["a"]])
    assert steps[1].record == rows.FilterBetween.record(
        column="t",
        left="2024-01-01 00:00:00",
        right="2024-01-04 00:00:00",
        inclusive="left",
        value_type="timestamp",
    )
    with pytest.raises(groupsteps.SelectionError, match="cannot be dropped"):
        groupsteps.keep(keys, [("a", first)], invert=True)
    only_time = groups.GroupKeys(time_column="t", freq="1D")
    [step] = groupsteps.keep(only_time, [(first,)])
    assert step.record.op_id == "filter_between"
    assert step.name == "2024-01-01"


def test_unusable_selections() -> None:
    keys = groups.GroupKeys(by=["g"])
    with pytest.raises(groupsteps.SelectionError, match="Select one or more"):
        groupsteps.keep(keys, [])
    with pytest.raises(groupsteps.SelectionError, match="different types"):
        groupsteps.keep(keys, [(1,), (pd.Timestamp("2024-01-01"),)])
    with pytest.raises(groupsteps.SelectionError, match="missing"):
        groupsteps.keep(keys, [(float("nan"),)])
