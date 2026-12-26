"""Text, date / time and time series ops (WP4.3, WP4.4).

apply == exec(to_code), parse(to_code) == record and golden code, on pyarrow dtypes, numpy
dtypes and an empty frame.
"""

import pandas as pd
import pytest

from datacook.engine import Session, default_ops, parser, timecol
from datacook.engine.frames import Column
from datacook.engine.ops import OpError, sources
from datacook.engine.ops.dates import DatetimeParts, RoundTime, ToDatetime, TzLocalize
from datacook.engine.ops.strings import ChangeCase, Extract, FilterText, Test
from datacook.engine.ops.timeseries import (
    DetectGaps,
    Resample,
    Rolling,
    SecondsSinceStart,
    SetTimeColumn,
    ToleranceBands,
    Upsample,
)
from tests.op_cases_text_time import CASES, GOLDEN, frame


VARIANTS = {
    "arrow": lambda: frame(),
    "numpy": lambda: frame(arrow=False),
    "empty": lambda: frame().iloc[:0],
    "duplicate_index": lambda: frame().set_axis([0, 0, 0, 1, 1, 1]),
}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_apply_equals_generated_code(case: str, variant: str) -> None:
    op, kwargs = CASES[case]
    params = op.Params(**kwargs)
    data = VARIANTS[variant]()
    text = op.to_code(params, ["df"], "df")
    namespace = {"pd": pd, "df": data}
    exec("\n".join(op.imports_for(params)), namespace)
    exec(text, namespace)
    expected = op.apply(params, data)
    pd.testing.assert_frame_equal(namespace["df"], expected)
    pd.testing.assert_frame_equal(data, VARIANTS[variant]())  # input untouched
    if variant == "duplicate_index":  # row labels carry no meaning
        unique = op.apply(params, frame())
        pd.testing.assert_frame_equal(
            expected.reset_index(drop=True), unique.reset_index(drop=True), check_index_type=False
        )


@pytest.mark.parametrize("case", sorted(CASES))
def test_golden_code(case: str) -> None:
    op, kwargs = CASES[case]
    assert op.to_code(op.Params(**kwargs), ["df"], "df") == GOLDEN[case]


@pytest.mark.parametrize("case", sorted(CASES))
def test_parse_generated_code(case: str) -> None:
    op, kwargs = CASES[case]
    record = op.record(**kwargs)
    parsed = parser.parse(op.to_code(record.params, ["df_a"], "df_b"), default_ops(), ["df_a"])
    assert parsed.records == [record]
    assert parsed.steps[0].parents == (-1,)


def test_results() -> None:
    data = frame()
    out = ChangeCase.apply(ChangeCase.Params(columns=["s"], case="upper"), data)
    assert out["s"].tolist()[:3] == [" FOO,BAR ", "BAZ", pd.NA]
    assert str(out["s"].dtype) == str(data["s"].dtype)  # stays a pyarrow string
    flags = Test.apply(Test.Params(columns=["s"], pat="b"), data)["s_match"]
    assert flags.tolist() == [True, True, pd.NA, False, True, False]
    kept = FilterText.apply(FilterText.Params(column="s", pat="B", case=False), data)
    assert kept["s"].tolist() == [" Foo,bar ", "baz", "a,b,c"]  # missing text: not kept
    secs = SecondsSinceStart.apply(SecondsSinceStart.Params(time_column="t"), data)["secs"]
    assert secs.tolist() == [0.0, 20.0, 30.0, 100.0, 110.0, 190.0]
    gaps = DetectGaps.apply(DetectGaps.Params(time_column="t", max_gap="30s"), data)
    assert gaps["segment"].tolist() == [1, 1, 1, 2, 2, 3]
    bands = ToleranceBands.apply(ToleranceBands.Params(columns=["x"], window=3, pct=0.1), data)
    assert bands["x_lower"].tolist()[:3] == pytest.approx([1.35, 1.5, 2.7])
    assert bands["x_upper"].tolist()[:3] == pytest.approx([1.65, 3.0, 4.0])
    parts = DatetimeParts.apply(DatetimeParts.Params(column="t", parts=["hour"]), data)
    assert parts["t_hour"].tolist() == [1, 3, 3, 3, 3, 3]  # local time, across the DST change


def test_resample_keeps_time_as_column() -> None:
    params = Resample.Params(
        time_column="t", rule="1min", aggregations=[{"column": "x", "func": "sum"}]
    )
    out = Resample.apply(params, frame())
    assert list(out.columns) == ["t", "x_sum"]
    assert isinstance(out.index, pd.RangeIndex)
    assert str(out["t"].dt.tz) == "Europe/Berlin"


def test_window_params_validation() -> None:
    with pytest.raises(ValueError, match="time column"):
        Rolling.Params(columns=["x"], window="10s")
    with pytest.raises(ValueError, match="case sensitive"):
        Test.Params(columns=["s"], mode="startswith", pat="a", case=False)


def test_extract_without_prefix_needs_named_groups() -> None:
    """New columns are added with `assign`: their names must be text, not group numbers."""
    with pytest.raises(ValueError, match="named groups"):
        Extract.Params(column="s", pat=r"(?P<word>\w+),(\d+)", prefix="")
    Extract.Params(column="s", pat=r"(?P<word>\w+),(?:\d+)", prefix="")
    Extract.Params(column="s", pat=r"(\w+),(\d+)")


def test_set_time_column_rejects_text() -> None:
    with pytest.raises(OpError, match="convert it"):
        SetTimeColumn.apply(SetTimeColumn.Params(time_column="s"), frame())


def test_set_time_column_takes_dates_not_booleans() -> None:
    data = pd.DataFrame({
        "d": pd.Series(["2024-01-02", "2024-01-01"], dtype="date32[pyarrow]"),
        "d64": pd.Series(["2024-01-02", "2024-01-01"], dtype="date64[pyarrow]"),
        "b": [True, False],
        "ab": pd.Series([True, False], dtype="bool[pyarrow]"),
    })
    for column in ("d", "d64"):
        result = SetTimeColumn.apply(SetTimeColumn.Params(time_column=column), data)
        assert result[column].is_monotonic_increasing
    for column in ("b", "ab"):
        with pytest.raises(OpError, match="convert it"):
            SetTimeColumn.apply(SetTimeColumn.Params(time_column=column), data)
    date, stamp = Column("d", "date32[day][pyarrow]"), Column("t", "timestamp[us][pyarrow]")
    assert timecol.infer([date, stamp]) == "t"  # pandas resamples timestamps, not dates
    assert timecol.infer([Column("b", "bool"), date]) == "d"


@pytest.mark.parametrize("variant", ["arrow", "numpy"])
def test_upsample_interpolates_numbers_only(variant: str) -> None:
    params = Upsample.Params(time_column="naive", rule="10s", method="interpolate")
    out = Upsample.apply(params, VARIANTS[variant]())
    assert out["x"].tolist()[:4] == pytest.approx([1.5, 2.0, 2.5, 3.0])
    assert out["epoch"].tolist()[:3] == pytest.approx([0.0, 30.0, 60.0])
    assert out["s"].isna().tolist()[:4] == [False, True, False, True]  # missing in new rows
    assert out["t"].isna().tolist()[:4] == [False, True, False, False]
    assert sorted(out.columns) == sorted(frame().columns)


@pytest.mark.parametrize("arrow", [True, False])
def test_upsample_interpolates_by_elapsed_time(arrow: bool) -> None:
    """The observation at 10.5 s falls between two points on the 5 s grid."""
    times = pd.Timestamp("2024-01-01") + pd.to_timedelta([0, 10.5, 20], unit="s")
    data = pd.DataFrame({"t": times, "x": [0, 21, 40]})
    if arrow:
        data = data.convert_dtypes(dtype_backend="pyarrow")
    params = Upsample.Params(time_column="t", rule="5s", method="interpolate")
    out = Upsample.apply(params, data)
    assert out["x"].tolist() == pytest.approx([0, 10, 20, 30, 40])


@pytest.mark.parametrize("arrow", [True, False])
def test_dst_options(arrow: bool) -> None:
    """`ambiguous` / `nonexistent` on numpy datetimes and arrow timestamps (via numpy)."""
    naive = pd.Series(pd.to_datetime(["2024-10-27 02:30:00", "2024-03-31 02:30:00"]))
    utc = pd.Series(pd.date_range("2024-10-27 00:30", periods=3, freq="30min", tz="UTC"))
    data = pd.DataFrame({"naive": naive.astype("timestamp[us][pyarrow]") if arrow else naive})
    params = TzLocalize.Params(columns=["naive"], tz="Europe/Berlin", ambiguous="NaT")
    with pytest.raises(Exception, match=r"ambiguous|nonexistent|infer dst"):
        TzLocalize.apply(params, data)
    params = TzLocalize.Params(**{**params.model_dump(), "nonexistent": "NaT"})
    assert TzLocalize.apply(params, data)["naive"].isna().all()
    berlin = utc.dt.tz_convert("Europe/Berlin")  # 02:30 CEST, 02:00 CET, 02:30 CET
    data = pd.DataFrame({
        "t": berlin.astype("timestamp[us, Europe/Berlin][pyarrow]") if arrow else berlin
    })
    params = RoundTime.Params(columns=["t"], freq="1h")
    with pytest.raises(Exception, match=r"ambiguous|infer dst"):
        RoundTime.apply(params, data)
    params = RoundTime.Params(columns=["t"], freq="1h", how="ceil", ambiguous="NaT")
    result = RoundTime.apply(params, data)["t"]
    assert result.isna().tolist() == [False, True, False]  # 02:00 is ambiguous
    assert result.dropna().dt.hour.tolist() == [3, 3]


def test_parse_does_not_confuse_ops() -> None:
    """Similar statements of other ops are not taken for these ops (and vice versa)."""
    ops = default_ops()
    text = 'df = df.sort_values(by=["t"])\n\ndf = df.assign(s=df["s"].str.upper().str.strip())'
    parsed = parser.parse(text, ops, ["df"])
    assert [r.op_id for r in parsed.records] == ["sort_rows", "custom_code"]
    text = 'df = df.assign(s=pd.to_datetime(df["s"], errors="ignore"))'
    with pytest.raises(parser.ParseError, match="to_datetime"):  # recognised, invalid value
        parser.parse(text, ops, ["df"])


@pytest.mark.parametrize(
    "text",
    [
        'df = df.assign(s=pd.to_datetime(df["s"], foo=1))',
        'df = df.assign(s=pd.to_datetime(df["s"], exact=False))',
        'df = df.assign(s_match=df["s"].str.contains("x", na=False))',
        'df = df.assign(s=df["s"].str.replace("x", "y", flags=2))',
        'df = df.assign(t=df["t"].dt.round("1h", ambiguous="NaT"))',
        'df = df.assign(x_avg=df["x"].rolling(3, closed="both").mean())',
        'df = df.assign(x=df["x"].expanding(method="table").sum())',
        'df = df[df["s"].str.contains("x", na=False, flags=2)]',
        'df = df.join(df["s"].str.extract("(x)", flags=2).add_prefix("s_"))',
        'df = df.join(df["s"].str.split(",").add_prefix("s_"))',
        (
            'df = df.resample("1min", on="t", origin="start")'
            '.agg(x_mean=("x", "mean")).reset_index()'
        ),
    ],
)
def test_extra_keywords_are_custom_code(text: str) -> None:
    """A valid pandas keyword the op's params lack: not the op, but custom code (#55)."""
    parsed = parser.parse(text, default_ops(), ["df"])
    assert [r.op_id for r in parsed.records] == ["custom_code"]


def test_time_column_from_steps() -> None:
    data = {"a": ["2024-01-01 10:00", "2024-01-01 10:01"], "b": ["10:00", "09:00"], "x": [1, 2]}
    with Session() as session:
        root = session.add(sources.InlineData.record(data=data))
        dates = session.add(ToDatetime.record(columns=["a", "b"]), [root])
        assert timecol.time_column(session, dates.id) is None  # not computed yet
        session.materialize(dates.id)
        assert timecol.time_column(session, dates.id) == "a"  # first date / time column
        step = session.add(SetTimeColumn.record(time_column="b"), [dates])
        child = session.add(ToDatetime.record(columns=["x"], unit="s"), [step])
        assert timecol.time_column(session, child.id) == "b"  # from the steps
        session.materialize(child.id)
        assert timecol.time_column(session, child.id) == "b"
        assert session.materialize(child.id)["b"].is_monotonic_increasing
        renamed = session.add(
            Resample.record(time_column="gone", aggregations=[{"column": "x", "func": "sum"}]),
            [child],
        )
        assert timecol.time_column(session, renamed.id) == "gone"  # not computed: trusted
    assert timecol.time_fields(Rolling.Params) == ["time_column"]
