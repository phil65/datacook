"""Filters with typed values (`ops.scalars`): dates, times of day, durations, categories.

The cases of `op_cases*.py` cover numbers, text and timestamps; here: Arrow date / time /
duration columns, NumPy datetimes, validation, project-file round trips and code written by
hand.
"""

import datetime as dt

import pandas as pd
import pyarrow as pa
import pydantic
import pytest

from datacook.engine import default_ops, parser
from datacook.engine.ops import record_from_json, rows, scalars


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "day": pd.Series(
            [dt.date(2024, 3, 1), dt.date(2024, 3, 2), None, dt.date(2024, 3, 4)],
            dtype=pd.ArrowDtype(pa.date32()),
        ),
        "clock": pd.Series(
            [dt.time(8, 0), dt.time(12, 30), dt.time(18, 15, 5), None],
            dtype=pd.ArrowDtype(pa.time64("us")),
        ),
        "took": pd.Series(
            [pd.Timedelta("1h"), None, pd.Timedelta("90min"), pd.Timedelta("2h")],
            dtype=pd.ArrowDtype(pa.duration("us")),
        ),
        "np_time": pd.to_datetime([
            "2024-03-01 10:00",
            None,
            "2024-03-02 00:00",
            "2024-03-03 00:00",
        ]),
        "region": pd.Series(["East", "West", None, "East"], dtype="category"),
        "q": pd.Series(['say "hi"', "it's", None, "a\\b"], dtype=pd.ArrowDtype(pa.string())),
    })


CASES = {
    "date_ge": (
        rows.FilterCompare,
        {"column": "day", "comparison": ">=", "value": "2024-03-02", "value_type": "date"},
        'df = df[df["day"] >= datetime.date(2024, 3, 2)]',
        [1, 3],
    ),
    "date_isin_invert": (
        rows.FilterIsIn,
        {"column": "day", "values": ["2024-03-01"], "value_type": "date", "invert": True},
        'df = df[~df["day"].isin([datetime.date(2024, 3, 1)])]',
        [1, 2, 3],
    ),
    "time_lt": (
        rows.FilterCompare,
        {"column": "clock", "comparison": "<", "value": "12:30", "value_type": "time"},
        'df = df[df["clock"] < datetime.time(12, 30)]',
        [0],
    ),
    "time_between": (
        rows.FilterBetween,
        {"column": "clock", "left": "12:30", "right": "18:15:05", "value_type": "time"},
        'df = df[df["clock"].between(datetime.time(12, 30), datetime.time(18, 15, 5))]',
        [1, 2],
    ),
    "duration_gt": (
        rows.FilterCompare,
        {"column": "took", "comparison": ">", "value": "1h", "value_type": "timedelta"},
        'df = df[df["took"] > pd.Timedelta("0 days 01:00:00")]',
        [2, 3],
    ),
    "numpy_timestamp_le": (
        rows.FilterCompare,
        {"column": "np_time", "comparison": "<=", "value": "2024-03-02", "value_type": "timestamp"},
        'df = df[df["np_time"] <= pd.Timestamp("2024-03-02 00:00:00")]',
        [0, 2],
    ),
    "category_ne": (
        rows.FilterCompare,
        {"column": "region", "comparison": "!=", "value": "East"},
        'df = df[df["region"] != "East"]',
        [1, 2],  # pandas: a missing category is != "East" (Arrow columns: missing)
    ),
    "quotes": (
        rows.FilterIsIn,
        {"column": "q", "values": ['say "hi"', "it's", "a\\b"]},
        """df = df[df["q"].isin(['say "hi"', "it's", "a\\\\b"])]""",
        [0, 1, 3],
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_apply_code_parse(case: str) -> None:
    op, kwargs, golden, kept = CASES[case]
    params = op.Params(**kwargs)
    data = _frame()
    text = op.to_code(params, ["df"], "df")
    assert text == golden
    namespace: dict = {"df": data}
    exec("\n".join(op.imports_for(params)), namespace)
    exec(text, namespace)
    result = op.apply(params, data)
    pd.testing.assert_frame_equal(namespace["df"], result)
    assert list(result.index) == kept
    assert op.apply_head(params, 1, data).equals(result.head(1))
    record = op.record(params)
    parsed = parser.parse(text, default_ops(), inputs=["df"])
    assert parsed.records == [record]
    assert record_from_json(record.to_json()) == record


@pytest.mark.parametrize("zone", [None, "UTC", "Europe/Berlin"])
@pytest.mark.parametrize("dtype", ["arrow", "numpy", "category"])
def test_isin_with_nanoseconds(dtype: str, zone: str | None) -> None:
    """Nanoseconds count: the clicked cell's row is found, and only that one."""
    times = pd.DatetimeIndex([
        "2024-10-27 00:30:00.000000007",
        "2024-10-27 00:30:00.000000008",
        "2024-07-01 12:00:00",
        None,
    ]).as_unit("ns")
    if zone is not None:
        times = times.tz_localize("UTC").tz_convert(zone)
    column = pd.Series(times)
    if dtype == "arrow":
        column = column.astype(pd.ArrowDtype(pa.timestamp("ns", zone)))
    elif dtype == "category":
        column = column.astype("category")
    data = pd.DataFrame({"t": column})
    texts = [str(t) for t in times[:3]]
    zoned = "" if zone is None else ", utc=True"
    for values, kept in ((texts[:1], [0]), ([texts[2], texts[1]], [1, 2]), (texts[2:], [2])):
        for invert in (False, True):
            params = rows.FilterIsIn.Params(
                column="t", values=values, value_type="timestamp", invert=invert
            )
            expected = [i for i in range(4) if (i in kept) != invert]
            result = rows.FilterIsIn.apply(params, data)
            assert list(result.index) == expected
            text = rows.FilterIsIn.to_code(params, ["df"], "df")
            items = ", ".join(f'pd.Timestamp("{v}")' for v in values)
            code = f"[{items}]" if kept == [2] else f"pd.to_datetime([{items}]{zoned})"
            assert text == f'df = df[{"~" if invert else ""}df["t"].isin({code})]'
            namespace: dict = {"df": data, "pd": pd}
            exec(text, namespace)
            assert list(namespace["df"].index) == expected
            parsed = parser.parse(text, default_ops(), inputs=["df"])
            assert parsed.records == [rows.FilterIsIn.record(params)]


@pytest.mark.parametrize(
    "code",
    [
        'df["t"].isin([pd.Timestamp("2024-03-01 00:00:00.000000007")])',  # up to 2.24: cut
        'df["t"].isin(pd.to_datetime([pd.Timestamp("2024-03-01 00:00:00")]))',
        'df["t"].isin(pd.to_datetime([pd.Timestamp("2024-03-01 00:00:00.000000007")], utc=True))',
        'df["t"].isin(pd.to_datetime(days))',
    ],
)
def test_other_isin_code_with_timestamps_stays_custom_code(code: str) -> None:
    parsed = parser.parse(f"df = df[{code}]", default_ops(), inputs=["df"])
    assert [r.op_id for r in parsed.records] == ["custom_code"]


def test_values_are_normalized() -> None:
    params = rows.FilterCompare.Params(
        column="t", value="2024-03-01T10:00+01:00", value_type="timestamp"
    )
    assert params.value == "2024-03-01 10:00:00+01:00"
    between = rows.FilterBetween.Params(
        column="d", left="2024-03-01", right="2024-03-02", value_type="date"
    )
    assert (between.left, between.right) == ("2024-03-01", "2024-03-02")
    # a date-like text stays text unless the type says otherwise
    assert rows.FilterIsIn.Params(column="s", values=["2024-03-01"]).values == ["2024-03-01"]


@pytest.mark.parametrize(
    ("value_type", "value"),
    [("timestamp", "soon"), ("date", "2024-13-01"), ("time", "25:00"), ("timedelta", 5)],
)
def test_invalid_typed_values(value_type: str, value: object) -> None:
    with pytest.raises(ValueError, match="Enter a"):
        rows.FilterCompare.Params(column="c", value=value, value_type=value_type)


@pytest.mark.parametrize(
    ("code", "params"),
    [
        (
            'out = df[df["t"] >= pd.Timestamp("2024-03-01")]',
            {
                "column": "t",
                "comparison": ">=",
                "value": "2024-03-01 00:00:00",
                "value_type": "timestamp",
            },
        ),
        ('out = df[df["n"] == 1]', {"column": "n", "value": 1}),
        (
            (
                'out = df[df["d"].between(datetime.date(2024, 1, 1), datetime.date(2024, 2, 1), '
                'inclusive="neither")]'
            ),
            {
                "column": "d",
                "left": "2024-01-01",
                "right": "2024-02-01",
                "inclusive": "neither",
                "value_type": "date",
            },
        ),
    ],
)
def test_hand_written_code(code: str, params: dict) -> None:
    parsed = parser.parse(code, default_ops(), inputs=["df"])
    [record] = parsed.records
    assert record.params.model_dump() == {**record.params.model_dump(), **params}


@pytest.mark.parametrize(
    "code",
    [
        'out = df[df["t"] >= pd.Timestamp("2024-03-01", tz="UTC")]',  # keywords: user code
        'out = df[df["n"] == other]',  # a variable
        'out = df[df["n"].isin([1, pd.Timestamp("2024-03-01")])]',  # mixed types
        'out = df[df["n"].between(1, 2, inclusive=mode)]',
        'out = df[1 < df["n"]]',
    ],
)
def test_other_code_stays_custom_code(code: str) -> None:
    parsed = parser.parse(code, default_ops(), inputs=["df"])
    assert [r.op_id for r in parsed.records] == ["custom_code"]


def test_cell_values_as_typed_values() -> None:
    data = _frame()
    assert scalars.from_python(data["day"].iloc[0]) == ("2024-03-01", "date")
    assert scalars.from_python(data["clock"].iloc[2]) == ("18:15:05", "time")
    assert scalars.from_python(data["took"].iloc[0]) == ("0 days 01:00:00", "timedelta")
    assert scalars.from_python(data["np_time"].iloc[0]) == ("2024-03-01 10:00:00", "timestamp")
    assert scalars.from_python(data["region"].iloc[0]) == ("East", "value")
    assert scalars.from_python(data["day"].iloc[2]) is None  # missing
    assert scalars.from_python([1, 2]) is None


def test_day_bounds_follow_the_time_zone() -> None:
    stamp = pd.Timestamp("2024-03-31 10:00", tz="Europe/Berlin")  # 23-hour day (DST)
    assert scalars.day_bounds(stamp) == ("2024-03-31 00:00:00+01:00", "2024-04-01 00:00:00+02:00")
    assert scalars.day_bounds(dt.date(2024, 3, 1)) is None
    assert scalars.day_bounds(pd.NaT) is None


def test_day_bounds_with_dst_at_midnight() -> None:
    """Havana: 2024-03-10 00:00 does not exist, 2024-11-03 00:00 exists twice."""
    spring = pd.Timestamp("2024-03-10 10:00", tz="America/Havana")
    assert scalars.day_bounds(spring) == ("2024-03-10 01:00:00-04:00", "2024-03-11 00:00:00-04:00")
    before = pd.Timestamp("2024-03-09 10:00", tz="America/Havana")
    assert scalars.day_bounds(before)[1] == "2024-03-10 01:00:00-04:00"
    autumn = pd.Timestamp("2024-11-03 10:00", tz="America/Havana")
    assert scalars.day_bounds(autumn)[0] == "2024-11-03 00:00:00-04:00"  # the first midnight


def test_unknown_value_type_and_tuples() -> None:
    with pytest.raises(pydantic.ValidationError):
        rows.FilterCompare.Params(column="t", value="2024-03-01", value_type="datetime")
    params = rows.FilterIsIn.Params(column="d", values=("2024-03-01",), value_type="date")
    assert params.values == ["2024-03-01"]


def test_non_finite_floats_are_no_typed_values() -> None:
    assert scalars.from_python(float("inf")) is None
    assert scalars.from_python(float("nan")) is None
