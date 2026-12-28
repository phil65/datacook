"""Text, date / time and time series ops (WP4.3, WP4.4).

apply == exec(to_code), parse(to_code) == record and golden code, on pyarrow dtypes, numpy
dtypes and an empty frame.
"""

import pandas as pd
import pytest

from datacook.engine import Session, default_ops, parser, timecol
from datacook.engine.frames import Column
from datacook.engine.ops import OpError, columns, sources
from datacook.engine.ops.dates import DatetimeParts, RoundTime, Strftime, ToDatetime, TzLocalize
from datacook.engine.ops.strings import ChangeCase, Extract, FilterText, Replace, Split, Test
from datacook.engine.ops.timeseries import (
    DetectGaps,
    Diff,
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


def test_extract_and_replace_keep_unicode_words() -> None:
    data = pd.DataFrame({"s": ["Müller Hans", "Ärger 3", None]}).convert_dtypes(
        dtype_backend="pyarrow"
    )
    params = Extract.Params(column="s", pat=r"(?P<first>\w+) (?P<last>\w+)")
    first = Extract.apply(params, data)["s_first"]
    assert first.tolist() == ["Müller", "Ärger", pd.NA]
    assert first.dtype == data["s"].dtype
    replace = Replace.Params(columns=["s"], pat=r"\w+", repl="X", regex=True)
    assert Replace.apply(replace, data)["s"].tolist() == ["X X", "X X", pd.NA]


def test_split_literal_separator_with_regex_characters() -> None:
    data = pd.DataFrame({"s": ["1abc2", "3a.c4", None]}).convert_dtypes(dtype_backend="pyarrow")
    literal = Split.apply(Split.Params(column="s", pat="a.c"), data)
    assert literal["s_0"].tolist() == ["1abc2", "3", pd.NA]
    assert literal["s_1"].tolist() == [pd.NA, "4", pd.NA]
    regex = Split.apply(Split.Params(column="s", pat="a.c", regex=True), data)
    assert regex.iloc[0].tolist() == ["1abc2", "1", "2"]


def test_split_with_implicit_regex_stays_custom_code() -> None:
    # pandas reads a multi-character separator as a regex without an explicit flag.
    code = 'df = df.assign(**df["s"].str.split("a.c", expand=True).add_prefix("s_"))'
    assert parser.parse(code, default_ops(), ["df"]).records[0].op_id == "custom_code"


def test_split_regex_keeps_unicode_words() -> None:
    data = pd.DataFrame({"s": ["Müller Hans", "straße", None]}).convert_dtypes(
        dtype_backend="pyarrow"
    )
    params = Split.Params(column="s", pat=r"\W+", regex=True)
    result = Split.apply(params, data)
    assert list(result) == ["s", "s_0", "s_1"]
    assert result["s_0"].tolist() == ["Müller", "straße", pd.NA]
    assert result["s_1"].tolist() == ["Hans", pd.NA, pd.NA]
    assert result["s_0"].dtype == result["s_1"].dtype == data["s"].dtype


def test_split_regex_that_only_arrow_knows() -> None:
    data = pd.DataFrame({"s": ["Müller-Hans 2"]}).convert_dtypes(dtype_backend="pyarrow")
    params = Split.Params(column="s", pat=r"[^\p{L}\d]+", regex=True)  # Python's re has no \p
    result = Split.apply(params, data)
    assert result.iloc[0].tolist() == ["Müller-Hans 2", "Müller", "Hans", "2"]


def test_extract_named_group_with_lookahead() -> None:
    data = pd.DataFrame({"s": ["ABC 3"]}).convert_dtypes(dtype_backend="pyarrow")
    params = Extract.Params(column="s", pat=r"(?P<name>[A-Z]+)(?= )")
    assert Extract.apply(params, data)["s_name"].tolist() == ["ABC"]


@pytest.mark.parametrize("mode", ["contains", "match", "fullmatch"])
def test_unicode_text_tests_and_filters_agree(mode: str) -> None:
    data = pd.DataFrame({"s": ["Müller\u00a0٣", "no", None]}).convert_dtypes(
        dtype_backend="pyarrow"
    )
    pat = r"\b\w+\s\d+\b"
    flags = Test.apply(Test.Params(columns=["s"], mode=mode, pat=pat), data)
    assert flags["s_match"].tolist() == [True, False, pd.NA]
    kept = FilterText.apply(FilterText.Params(column="s", mode=mode, pat=pat), data)
    pd.testing.assert_frame_equal(kept, data.iloc[:1])


def test_text_modes_keep_literal_and_ascii_patterns() -> None:
    data = pd.DataFrame({"s": [r"\w", "Ärger"]}).convert_dtypes(dtype_backend="pyarrow")
    literal = Replace.Params(columns=["s"], pat=r"\w", repl="X")
    assert Replace.apply(literal, data)["s"].tolist() == ["X", "Ärger"]
    starts = FilterText.Params(column="s", mode="startswith", pat=r"\w")
    assert FilterText.apply(starts, data)["s"].tolist() == [r"\w"]
    ascii_only = Extract.Params(column="s", pat=r"(?a)(?P<word>\w+)")
    assert Extract.apply(ascii_only, data)["s_word"].tolist() == ["w", "rger"]


@pytest.mark.parametrize("dtype", ["object", "str"])
def test_prefix_match_preserves_other_backends(dtype: str) -> None:
    data = pd.DataFrame({"s": pd.Series(["a", 42, None], dtype=dtype)})
    params = Test.Params(columns=["s"], mode="match", pat=r"\w")
    result = Test.apply(params, data)
    pd.testing.assert_series_equal(result["s_match"], data["s"].str.match(r"\w"), check_names=False)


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
        'df = df.assign(s=df["s"].str.replace("x", "y", flags=32))',
        'df = df.assign(s_match=df["s"].astype("str").str.match("\\\\w+"))',
        'df = df.assign(**df["s"].str.extract("(\\\\w+)", flags=2).add_prefix("s_"))',
        'df = df.assign(t=df["t"].dt.round("1h", ambiguous="NaT"))',
        'df = df.assign(x_avg=df["x"].rolling(3, closed="both").mean())',
        'df = df.assign(x=df["x"].expanding(method="table").sum())',
        'df = df[df["s"].str.contains("x", na=False, flags=2)]',
        'df = df.join(df["s"].str.extract("(x)", flags=2).add_prefix("s_"))',
        'df = df.join(df["s"].str.split(",").add_prefix("s_"))',
        'df = df.assign(**df["s"].str.split("\\\\W+", regex=True, expand=True).add_prefix("s_"))',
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


@pytest.mark.parametrize("fmt", ["%H:%M:%S", "%Y%m%d_%H%M%S", "%H:%M:%S.%f"])
def test_strftime_matches_numpy_on_arrow_timestamps(fmt: str) -> None:
    """#107: `%S` does not print fractions and `%f` is formatted on Arrow timestamp columns."""
    numpy_df = pd.DataFrame({
        "t": pd.to_datetime(["2024-01-02 10:00:10", None]),
        "tz": pd.to_datetime(["2024-01-02 10:00:10", None]).tz_localize("Europe/Berlin"),
    })
    arrow_df = numpy_df.convert_dtypes(dtype_backend="pyarrow")
    params = Strftime.Params(columns=["t", "tz"], date_format=fmt)
    expected = Strftime.apply(params, numpy_df)
    actual = Strftime.apply(params, arrow_df)
    assert actual["t"].iloc[0] == expected["t"].iloc[0]
    assert actual["tz"].iloc[0] == expected["tz"].iloc[0]
    assert pd.isna(actual["t"].iloc[1])
    code = Strftime.to_code(params, ["df"], "df")
    assert "pd.DatetimeIndex(" in code
    ns: dict = {"pd": pd, "df": arrow_df}
    exec(code, ns)
    pd.testing.assert_frame_equal(ns["df"], actual)
    parsed = parser.parse(code, default_ops(), ["df"])
    assert parsed.records == [Strftime.record(params)]


def test_strftime_keeps_arrow_path_for_plain_and_escaped_formats() -> None:
    """Formats without Arrow-incompatible directives stay on `.dt.strftime`."""
    for fmt in ("%Y-%m-%d", "%d.%m.%Y %H:%M", "%%S"):
        code = Strftime.to_code(Strftime.Params(columns=["t"], date_format=fmt), ["df"], "df")
        assert ".dt.strftime(" in code


def test_detect_gaps_across_missing_times() -> None:
    """#109: A gap next to one or more missing timestamps starts a new segment."""
    times = [
        "2024-01-01 00:00",
        "2024-01-01 00:01",
        None,
        "2024-01-01 05:00",
        "2024-01-01 05:01",
    ]
    df = pd.DataFrame({"t": pd.to_datetime(times)}).convert_dtypes(dtype_backend="pyarrow")
    params = DetectGaps.Params(time_column="t", max_gap="2min")
    out = DetectGaps.apply(params, df)
    assert out["segment"].tolist() == [1, 1, 1, 2, 2]
    code = DetectGaps.to_code(params, ["df"], "df")
    ns: dict = {"pd": pd, "df": df}
    exec(code, ns)
    pd.testing.assert_frame_equal(ns["df"], out)
    assert parser.parse(code, default_ops(), ["df"]).records == [DetectGaps.record(params)]
    # Leading missing values do not create a spurious gap before the first valid row
    leading = pd.DataFrame({"t": pd.to_datetime([None, "2024-01-01 00:00", "2024-01-01 00:01"])})
    assert DetectGaps.apply(params, leading)["segment"].tolist() == [1, 1, 1]


@pytest.mark.parametrize(
    ("dtype", "expected", "expected_dtype"),
    [
        ("int64[pyarrow]", [pd.NA, -2, 4], "int64[pyarrow]"),
        ("uint8[pyarrow]", [pd.NA, -2, 4], "int64[pyarrow]"),
        ("uint64[pyarrow]", [pd.NA, -2, 4], "int64[pyarrow]"),
        ("UInt8", [pd.NA, -2, 4], "Int64"),
        ("uint8", [float("nan"), -2.0, 4.0], "float64"),
    ],
)
def test_diff_widens_unsigned_and_small_integers(
    dtype: str, expected: list, expected_dtype: str
) -> None:
    """#121: Diff on unsigned and small integer columns neither overflows nor wraps."""
    df = pd.DataFrame({"x": pd.Series([3, 1, 5], dtype=dtype)})
    params = Diff.Params(columns=["x"], suffix="_diff")
    out = Diff.apply(params, df)
    assert str(out["x"].dtype) == dtype  # source column untouched
    assert str(out["x_diff"].dtype) == expected_dtype
    assert pd.isna(out["x_diff"].iloc[0])
    assert out["x_diff"].iloc[1:].tolist() == expected[1:]
    code = Diff.to_code(params, ["df"], "df")
    ns: dict = {"pd": pd, "df": df}
    exec(code, ns)
    pd.testing.assert_frame_equal(ns["df"], out)
    assert parser.parse(code, default_ops(), ["df"]).records == [Diff.record(params)]


@pytest.mark.parametrize(
    ("code", "params"),
    [
        ('df = df.assign(x_diff=df["x"].diff())', {"columns": ["x"], "suffix": "_diff"}),
        ('df = df.assign(x=df["x"].diff(), y=df["y"].diff())', {"columns": ["x", "y"]}),
        (
            'df = df.assign(**{"a b": df["a b"].diff(periods=2)})',
            {"columns": ["a b"], "periods": 2},
        ),
        (
            'df = df.copy(deep=False)\ndf["self"] = df["self"].diff()',
            {"columns": ["self"]},
        ),
    ],
)
def test_plain_diff_is_recognised(code: str, params: dict) -> None:
    """Scripts have the plain call, also those exported before `Diff` widened integers."""
    assert parser.parse(code, default_ops(), ["df"]).records == [Diff.record(**params)]
    script = f'df = pd.read_csv("a.csv")\n\n{code}'
    assert [r.op_id for r in parser.parse(script, default_ops()).records] == ["read_csv", "diff"]


@pytest.mark.parametrize("code", ["df = df.diff()", 'df = df.assign(x=df["x"].diff().abs())'])
def test_other_diff_calls_stay_custom_code(code: str) -> None:
    assert [r.op_id for r in parser.parse(code, default_ops(), ["df"]).records] == ["custom_code"]


@pytest.mark.parametrize(
    "dtype", ["int64[pyarrow]", "double[pyarrow]", "int64", "float64", "Int64", "datetime64[us]"]
)
def test_diff_is_the_plain_call_for_usual_types(dtype: str) -> None:
    df = pd.DataFrame({"x": pd.Series([3, 1, 5]).astype(dtype)})
    out = Diff.apply(Diff.Params(columns=["x"]), df)
    pd.testing.assert_series_equal(out["x"], df["x"].diff())


def test_diff_after_downcast_small_signed_int() -> None:
    """#121: Diff after Downcast (int8[pyarrow]) handles jumps larger than 127."""
    small = pd.DataFrame({"x": [100, -100]}).astype("int64[pyarrow]")
    downcast = columns.Downcast.apply(columns.Downcast.Params(columns=["x"]), small)
    assert str(downcast["x"].dtype) == "int8[pyarrow]"
    out = Diff.apply(Diff.Params(columns=["x"]), downcast)
    assert pd.isna(out["x"].iloc[0])
    assert out["x"].iloc[1] == -200
