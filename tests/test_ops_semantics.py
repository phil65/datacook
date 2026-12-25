"""What the phase 4 ops do (results, missing-value policy, parser edge cases).

`test_ops.py` checks apply == generated code == parsed code for every op; this file checks
the results themselves.
"""

import warnings

import pandas as pd
import pyarrow as pa
import pydantic
import pytest

from datacook.engine import default_ops, parser
from datacook.engine.ops import (
    OpError,
    base,
    categorical,
    columns,
    dates,
    missing,
    reshape,
    rows,
    stats,
    strings,
    timeseries,
    values,
)


@pytest.fixture
def nan_frame() -> pd.DataFrame:
    """An arrow float column holding NaN (a value) and nulls (missing)."""
    floats = pa.array([1.0, float("nan"), None, 4.0])
    return pd.DataFrame({
        "f": pd.array(floats, dtype="float64[pyarrow]"),
        "s": pd.array(["a", None, "c", "a"], dtype="string[pyarrow]"),
        "i": pd.array([1, None, 3, -999], dtype="int64[pyarrow]"),
    })


def _parse_one(code: str):
    parsed = parser.parse(code, default_ops(), inputs=["df"])
    assert len(parsed.records) == 1
    return parsed.records[0]


# --- missing values -----------------------------------------------------------------------


def test_nan_is_a_value_until_converted(nan_frame) -> None:
    assert nan_frame["f"].isna().tolist() == [False, False, True, False]
    result = missing.NanToMissing.apply(missing.NanToMissing.Params(), nan_frame)
    assert result["f"].isna().tolist() == [False, True, True, False]
    assert result.dtypes.tolist() == nan_frame.dtypes.tolist()
    pd.testing.assert_frame_equal(result[["s", "i"]], nan_frame[["s", "i"]])


def test_replace_with_missing_keeps_arrow_dtypes(nan_frame) -> None:
    params = values.ReplaceValues.Params(to_replace=[-999], columns=["i"])
    result = values.ReplaceValues.apply(params, nan_frame)
    assert result["i"].isna().tolist() == [False, True, False, True]
    assert result.dtypes.tolist() == nan_frame.dtypes.tolist()


def test_replace_rejects_nan() -> None:
    with pytest.raises(pydantic.ValidationError, match="NaN to missing"):
        values.ReplaceValues.Params(to_replace=[float("nan")])


def test_replace_with_different_values_per_column_stays_code() -> None:
    record = _parse_one('df = df.replace({"a": 1, "b": 2}, 0)')
    assert record.op_id == "custom_code"


def test_fill_statistic(nan_frame) -> None:
    params = missing.FillWithStatistic.Params(columns=["i"], statistic="max")
    assert missing.FillWithStatistic.apply(params, nan_frame)["i"].tolist() == [1, 3, 3, -999]
    params = missing.FillWithStatistic.Params(columns=["s"], statistic="mode")
    assert missing.FillWithStatistic.apply(params, nan_frame)["s"].tolist() == [
        "a",
        "a",
        "c",
        "a",
    ]


def _apply_code_parse(op, params, frame: pd.DataFrame) -> pd.DataFrame:
    """`op.apply`, checked against exec(to_code) and parse(to_code)."""
    result = op.apply(params, frame)
    code = op.to_code(params, ["df"], "out")
    namespace = {"pd": pd, "df": frame}
    exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["out"], result)
    assert parser.parse(code, default_ops(), inputs=["df"]).records == [op.record(params)]
    return result


INT_TO_FLOAT = {"int64[pyarrow]": "double[pyarrow]", "Int64": "Float64"}


@pytest.mark.parametrize("dtype", sorted(INT_TO_FLOAT))
@pytest.mark.parametrize(
    ("op", "kwargs", "expected"),
    [
        (missing.FillWithStatistic, {"columns": ["i", "f"]}, [1.0, 2.0, 1.5]),
        (missing.FillWithStatistic, {"columns": ["i"], "statistic": "median"}, [1.0, 2.0, 1.5]),
        (missing.FillMissing, {"value": 1.5}, [1.0, 2.0, 1.5]),
        (missing.FillMissing, {"value": {"i": 1.5, "s": "?"}}, [1.0, 2.0, 1.5]),
        (values.Clip, {"columns": ["i", "f"], "lower": -1.5, "upper": 1.5}, [1.0, 1.5, None]),
        (values.ReplaceValues, {"to_replace": [1], "value": 1.5}, [1.5, 2.0, None]),
        (values.ReplaceValues, {"to_replace": [2], "value": 0.5, "columns": ["i"]}, [1, 0.5, None]),
    ],
)
def test_fractions_turn_integer_columns_into_floats(op, kwargs, expected, dtype: str) -> None:
    """Not truncated (`int64[pyarrow]`) or refused (`Int64`): floats of the same backend."""
    frame = pd.DataFrame({
        "i": pd.array([1, 2, None], dtype=dtype),
        "f": pd.array([0.5, None, 2.0], dtype="float64[pyarrow]"),
        "s": pd.array(["a", None, "c"], dtype="string[pyarrow]"),
    })
    result = _apply_code_parse(op, op.Params(**kwargs), frame)
    assert str(result["i"].dtype) == INT_TO_FLOAT[dtype]
    assert result["i"].tolist() == pd.array(expected, dtype=INT_TO_FLOAT[dtype]).tolist()
    assert result["f"].dtype == frame["f"].dtype


@pytest.mark.parametrize(
    ("op", "kwargs"),
    [
        (missing.FillMissing, {"value": 2.0}),
        (missing.FillWithStatistic, {"columns": ["i"], "statistic": "max"}),
        (values.Clip, {"columns": ["i"], "lower": 0.0, "upper": 1.0}),
        (values.ReplaceValues, {"to_replace": [1], "value": 2.0}),
        (values.ReplaceValues, {"to_replace": ["a"], "value": 0.5}),  # no number to replace
    ],
)
def test_whole_numbers_keep_integer_columns(op, kwargs) -> None:
    frame = pd.DataFrame({"i": pd.array([1, 2, None], dtype="int64[pyarrow]")})
    params = op.Params(**kwargs)
    assert "select_dtypes" not in op.to_code(params, ["df"], "out")
    assert str(_apply_code_parse(op, params, frame)["i"].dtype) == "int64[pyarrow]"


def test_plain_fillna_with_a_fraction_stays_code() -> None:
    """`df.fillna(1.5)` truncates on arrow integers: not the op (which converts first)."""
    assert _parse_one("df = df.fillna(1.5)").op_id == "custom_code"
    assert _parse_one('df = df.assign(**df[["a"]].clip(lower=0.5))').op_id == "custom_code"
    assert _parse_one("df = df.fillna(2.0)").op_id == "fill_missing"


def test_pivot_fill_value_fraction() -> None:
    frame = pd.DataFrame({
        "k": ["a", "a", "b"],
        "c": ["x", "y", "x"],
        "v": pd.array([1, 2, 3], dtype="int64[pyarrow]"),
    })
    kwargs = {"index": ["k"], "columns": "c", "values": "v", "aggfunc": "sum"}
    result = _apply_code_parse(reshape.Pivot, reshape.Pivot.Params(**kwargs, fill_value=1.5), frame)
    assert result["y"].tolist() == [2.0, 1.5]
    assert str(result["y"].dtype) == "double[pyarrow]"
    with pytest.raises(pydantic.ValidationError, match="whole numbers"):
        reshape.Pivot.Params(**{**kwargs, "aggfunc": "count"}, fill_value=1.5)


def test_fill_statistic_mode_per_column(monkeypatch) -> None:
    """The first (smallest) mode per column, without `DataFrame.mode` (rows x columns)."""
    frame = pd.DataFrame({
        "id": pd.array([4, 3, 2, 1, None], dtype="int64[pyarrow]"),  # all tied
        "s": pd.array(["b", "a", "b", "a", None], dtype="string[pyarrow]"),  # tie: "a"
        "none": pd.array([None] * 5, dtype="float64[pyarrow]"),  # no mode: stays missing
        "f": [None, 2.0, 2.0, 1.0, 1.0],  # numpy: NaN is missing
    })
    params = missing.FillWithStatistic.Params(columns=list(frame.columns), statistic="mode")
    expected = frame.fillna(frame.mode().head(1).squeeze(axis=0))  # the former code
    pd.testing.assert_frame_equal(
        _apply_code_parse(missing.FillWithStatistic, params, frame), expected
    )
    monkeypatch.setattr(pd.DataFrame, "mode", None)
    result = _apply_code_parse(missing.FillWithStatistic, params, frame)
    assert result.iloc[4, [0, 1, 3]].tolist() == [1, "a", 1.0]
    assert result["none"].isna().all()
    pd.testing.assert_frame_equal(result, expected)
    empty = _apply_code_parse(missing.FillWithStatistic, params, frame.iloc[:0])
    pd.testing.assert_frame_equal(empty, frame.iloc[:0])


@pytest.mark.parametrize("statistic", ["mean", "mode"])
def test_fill_statistic_parses_any_column_name(statistic: str) -> None:
    frame = pd.DataFrame({'a"].x': pd.array([1.0, None], dtype="float64[pyarrow]")})
    params = missing.FillWithStatistic.Params(columns=['a"].x'], statistic=statistic)
    assert _apply_code_parse(missing.FillWithStatistic, params, frame).iloc[1, 0] == 1.0
    params = missing.FillWithStatistic.Params(columns=["c", "x"], statistic=statistic)
    code = missing.FillWithStatistic.to_code(params, ["c"], "out")  # frame named like a column
    assert parser.parse(code, default_ops(), inputs=["c"]).records[0].params == params


def test_interpolate_linear() -> None:
    frame = pd.DataFrame({"v": pd.array([0, None, None, 3, None], dtype="int64[pyarrow]")})
    params = missing.Interpolate.Params(columns=["v"], limit_area="inside")
    result = missing.Interpolate.apply(params, frame)["v"]
    assert result.iloc[:4].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert result.isna().iloc[4]


def test_filter_missing_and_drop_missing_columns(nan_frame) -> None:
    result = missing.FilterMissing.apply(missing.FilterMissing.Params(), nan_frame)
    assert result.index.tolist() == [1, 2]
    params = missing.DropMissingColumns.Params(how="any")
    assert missing.DropMissingColumns.apply(params, nan_frame).columns.tolist() == []


def test_dropna_on_columns_is_not_drop_rows() -> None:
    record = _parse_one('df = df.dropna(axis="columns")')
    assert record.op_id == "drop_missing_columns"
    assert _parse_one("df = df.dropna(thresh=2)").op_id == "custom_code"


# --- general / columns ----------------------------------------------------------------------


def test_move_columns(frame) -> None:
    params = columns.MoveColumns.Params(columns=["i", "x"], position="first")
    assert columns.MoveColumns.apply(params, frame).columns.tolist() == ["i", "x", "k", "s"]
    params = columns.MoveColumns.Params(columns=["k"], position="last")
    assert columns.MoveColumns.apply(params, frame).columns.tolist() == ["x", "s", "i", "k"]


def test_combine_columns_missing_values(frame) -> None:
    params = columns.CombineColumns.Params(columns=["s", "k"], name="sk", sep="/")
    assert columns.CombineColumns.apply(params, frame)["sk"].tolist() == [
        "a/1",
        "b/2",
        "/3",
        "d/1",
        "b/2",
    ]
    params = columns.CombineColumns.Params(columns=["s", "k"], name="sk", na_rep=None)
    assert columns.CombineColumns.apply(params, frame)["sk"].isna().tolist() == [
        False,
        False,
        True,
        False,
        False,
    ]


def test_calculate_columns(frame) -> None:
    params = columns.CalculateColumns.Params(expr="y = i / 10\nz = y + k")
    result = columns.CalculateColumns.apply(params, frame)
    assert result["z"].tolist() == [2.0, 4.0, 6.0, 5.0, 7.0]
    with pytest.raises(pydantic.ValidationError):
        columns.CalculateColumns.Params(expr="i * 2")
    with pytest.raises(OpError, match="not a frame"):
        columns.CalculateColumns.apply(columns.CalculateColumns.Params(expr="i == 2"), frame)


def test_select_dtypes_needs_a_type() -> None:
    with pytest.raises(pydantic.ValidationError, match="include or exclude"):
        columns.SelectDtypes.Params()


def test_downcast_keeps_arrow(frame) -> None:
    result = columns.Downcast.apply(columns.Downcast.Params(columns=["k"]), frame)
    assert str(result["k"].dtype) == "int8[pyarrow]"


def test_duplicate_columns(frame) -> None:
    params = columns.DuplicateColumns.Params(columns=["k"], suffix=" (2)")
    result = columns.DuplicateColumns.apply(params, frame)
    assert result.columns.tolist() == ["k", "x", "s", "i", "k (2)"]
    assert _parse_one(columns.DuplicateColumns.to_code(params, ["df"], "df")).params == params


def test_slice_and_top_k(frame) -> None:
    params = rows.SliceRows.Params(start=1, step=2)
    assert rows.SliceRows.apply(params, frame)["i"].tolist() == [20, 40]
    params = rows.NLargest.Params(n=2, columns=["i"])
    assert rows.NLargest.apply(params, frame)["i"].tolist() == [50, 40]


def test_filter_isin_invert_keeps_missing(frame) -> None:
    params = rows.FilterIsIn.Params(column="s", values=["a", "b"], invert=True)
    result = rows.FilterIsIn.apply(params, frame)
    assert result["i"].tolist() == [30, 40]


def test_clip_and_abs(frame) -> None:
    neg = frame.assign(x=-frame["x"])
    result = values.Abs.apply(values.Abs.Params(columns=["x"]), neg)
    pd.testing.assert_series_equal(result["x"], frame["x"])
    params = values.Clip.Params(columns=["i"], upper=25)
    assert values.Clip.apply(params, frame)["i"].tolist() == [10, 20, 25, 25, 25]


def test_whole_frame_form_needs_optional_columns() -> None:
    """`df.abs()` is not "Absolute values" (that op names its columns): custom code."""
    assert _parse_one("df = df.abs()").op_id == "custom_code"
    assert _parse_one("df = df.ffill()").op_id == "ffill"


def test_frame_call_forms_with_other_arguments_are_custom_code() -> None:
    """Keywords the params lack: not the op (like `CallOp`), parsed as custom code."""
    assert _parse_one("df = df.ffill(axis=1)").op_id == "custom_code"
    assert _parse_one('df = df.assign(**df[["x"]].ffill(axis=1))').op_id == "custom_code"
    assert _parse_one('df = df.assign(**df["x"].ffill())').op_id == "custom_code"
    record = _parse_one('df = df.assign(**df[["x"]].clip(upper=2))')
    assert record == values.Clip.record(columns=["x"], upper=2.0)


# --- categorical ----------------------------------------------------------------------------


@pytest.fixture
def cat_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "my col": pd.Series(["lo", "hi", None, "lo"], dtype="category"),
        "n": [1, 2, 3, 4],
    })


def test_category_ops(cat_frame) -> None:
    col = "my col"
    frame = categorical.AddCategories.apply(
        categorical.AddCategories.Params(column=col, new_categories=["mid"]), cat_frame
    )
    assert frame[col].cat.categories.tolist() == ["hi", "lo", "mid"]
    frame = categorical.ReorderCategories.apply(
        categorical.ReorderCategories.Params(
            column=col, new_categories=["lo", "mid", "hi"], ordered=True
        ),
        frame,
    )
    assert frame[col].cat.ordered
    assert frame[col].max() == "hi"
    frame = categorical.RemoveUnusedCategories.apply(
        categorical.RemoveUnusedCategories.Params(column=col), frame
    )
    assert frame[col].cat.categories.tolist() == ["lo", "hi"]
    frame = categorical.RemoveCategories.apply(
        categorical.RemoveCategories.Params(column=col, removals=["hi"]), frame
    )
    assert frame[col].isna().tolist() == [False, True, True, False]
    frame = categorical.RenameCategories.apply(
        categorical.RenameCategories.Params(column=col, new_categories={"lo": "low"}), frame
    )
    assert frame[col].tolist()[0] == "low"
    assert cat_frame[col].cat.categories.tolist() == ["hi", "lo"]  # input untouched


def test_category_code_with_any_column_name(cat_frame) -> None:
    params = categorical.AsOrdered.Params(column="my col")
    code = categorical.AsOrdered.to_code(params, ["df"], "df")
    assert code == 'df = df.assign(**{"my col": df["my col"].cat.as_ordered()})'
    assert _parse_one(code) == categorical.AsOrdered.record(params)
    params = categorical.AsOrdered.Params(column="class")  # a keyword: no `class=...`
    assert "**{" in categorical.AsOrdered.to_code(params, ["df"], "df")


def test_category_op_has_no_suffix() -> None:
    """One `column`, no suffix: a result under another name is not the op."""
    assert _parse_one('df = df.assign(c2=df["c"].cat.as_ordered())').op_id == "custom_code"
    code = 'df = df.assign(c=df["c"].cat.as_ordered(), d=df["d"].cat.as_ordered())'
    assert _parse_one(code).op_id == "custom_code"


def test_category_op_on_other_column(cat_frame) -> None:
    with pytest.raises(OpError, match=r"n: Can only use \.cat accessor"):
        categorical.AsOrdered.apply(categorical.AsOrdered.Params(column="n"), cat_frame)


# --- a column named "self" (DataFrame.assign's own first parameter) ---------------------


def _self_frame() -> pd.DataFrame:
    """Numeric / date columns, `self` a float column holding NaN (a value) and a null."""
    return pd.DataFrame({
        "self": pd.array(pa.array([2020.5, None, 1999.25, float("nan"), 2024.0])),
        "self_x": pd.array([1.0, -2.0, 3.0, None, 5.0], dtype="float64[pyarrow]"),
        "sel": pd.array([5.0, 3.0, 4.0, 1.0, 2.0], dtype="float64[pyarrow]"),
        "n": pd.array([1, 2, 3, 4, 5], dtype="int64[pyarrow]"),
        "t": pd.to_datetime([
            "2024-01-01 00:00:00",
            "2024-01-01 00:00:01",
            "2024-01-01 00:00:05",
            "2024-01-01 00:00:06",
            "2024-01-01 00:00:20",
        ]),
    })


def _self_text_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "self": pd.array(["a", "b", None, "d", "e"], dtype="string"),
        "s": pd.array(["v", None, "x", "y", "z"], dtype="string"),
    })


def _self_int_frame() -> pd.DataFrame:
    """An integer column `self` (the float conversion of fractional fills), text to extract."""
    return pd.DataFrame({
        "self": pd.array([1, None, 3, 4], dtype="int64[pyarrow]"),
        "sel": pd.array([1, 2, None, 4], dtype="Int64"),
        "g": pd.array(["a", "a", "b", "b"], dtype="string"),
        "k": pd.array(["x", "y", "x", "y"], dtype="string"),
        "s": pd.array(["a-1", "b-2", None, "d-4"], dtype="string"),
    })


SELF_CASES = {
    "clip": (values.Clip, {"columns": ["self", "self_x"], "lower": 2000.0}, _self_frame),
    "abs": (values.Abs, {"columns": ["self"]}, _self_frame),
    # all results computed before any is set: "sel" -> "self" replaces the input "self"
    "rank_suffix": (stats.Rank, {"columns": ["sel", "self"], "suffix": "f"}, _self_frame),
    "case_text": (strings.ChangeCase, {"columns": ["self", "s"]}, _self_text_frame),
    "downcast": (columns.Downcast, {"columns": ["self_x", "self"]}, _self_frame),
    "combine": (
        columns.CombineColumns,
        {"columns": ["s", "self"], "name": "self", "sep": "-"},
        _self_text_frame,
    ),
    "nan_to_missing": (missing.NanToMissing, {}, _self_frame),
    "nan_to_missing_columns": (missing.NanToMissing, {"columns": ["self"]}, _self_frame),
    "seconds_since_start": (
        timeseries.SecondsSinceStart,
        {"time_column": "t", "name": "self"},
        _self_frame,
    ),
    "detect_gaps": (
        timeseries.DetectGaps,
        {"time_column": "t", "max_gap": "2s", "name": "self"},
        _self_frame,
    ),
    "float_year": (dates.FloatYearToDatetime, {"columns": ["self"]}, _self_frame),
    # new columns named "self"
    "duplicate": (columns.DuplicateColumns, {"columns": ["sel"], "suffix": "f"}, _self_int_frame),
    "extract": (
        strings.Extract,
        {"column": "s", "pat": r"(?P<self>\w)-(?P<n>\d)", "prefix": ""},
        _self_int_frame,
    ),
    "extract_prefix": (
        strings.Extract,
        {"column": "s", "pat": r"(?P<lf>\w)-", "prefix": "se"},
        _self_int_frame,
    ),
    # fractions turn the integer column "self" into floats first
    "fill_fraction": (missing.FillMissing, {"value": 1.5}, _self_int_frame),
    "fill_fraction_dict": (missing.FillMissing, {"value": {"self": 1.5}}, _self_int_frame),
    "fill_mean": (missing.FillWithStatistic, {"columns": ["self", "sel"]}, _self_int_frame),
    "clip_fraction": (values.Clip, {"columns": ["self"], "lower": 1.5}, _self_int_frame),
    "replace_fraction": (
        values.ReplaceValues,
        {"to_replace": [3], "value": 2.5},
        _self_int_frame,
    ),
    "pivot_fraction": (
        reshape.Pivot,
        {"index": ["g"], "columns": "k", "values": "self", "fill_value": 0.5},
        _self_int_frame,
    ),
}


@pytest.mark.parametrize("case", sorted(SELF_CASES))
def test_column_named_self(case: str) -> None:
    """`df.assign(**{"self": ...})` is a TypeError: apply, generated code and parser agree."""
    op, kwargs, make = SELF_CASES[case]
    params = op.Params(**kwargs)
    frame = make()
    applied = op.apply(params, frame)
    assert "self" in applied.columns or op is reshape.Pivot
    code = op.to_code(params, ["df"], "df")
    namespace: dict = {"df": frame}
    exec("\n".join([*op.imports_for(params), code]), namespace)
    pd.testing.assert_frame_equal(namespace["df"], applied)
    pd.testing.assert_frame_equal(frame, make())  # the input is untouched
    assert _parse_one(code) == op.record(params)


def test_column_named_self_results() -> None:
    frame = _self_frame()
    params = stats.Rank.Params(columns=["sel", "self"], suffix="f")
    result = stats.Rank.apply(params, frame)
    assert result["self"].tolist() == [5.0, 3.0, 4.0, 1.0, 2.0]
    assert result["selff"].tolist() == frame["self"].rank().tolist()
    params = columns.CombineColumns.Params(columns=["s", "self"], name="self", sep="-")
    combined = columns.CombineColumns.apply(params, _self_text_frame())
    assert combined["self"].tolist() == ["v-a", "-b", "x-", "y-d", "z-e"]


# --- many new columns, assign semantics -----------------------------------------------------


def _assign_frames() -> dict[str, pd.DataFrame]:
    base = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).convert_dtypes(
        dtype_backend="pyarrow"
    )
    attrs = base.copy(deep=False)
    attrs.attrs["source"] = "file.csv"
    return {
        "arrow": base,
        "numpy": pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}),
        "named_columns": base.rename_axis(columns="variable"),
        "attrs": attrs,
        "int_columns": pd.DataFrame([[1, 2], [3, 4], [5, 6]]),
        "duplicate_index": base.set_axis([7, 7, 3]),
        "index_name": base.rename_axis("row"),
        "no_columns": pd.DataFrame(index=[1, 2, 3]),
    }


@pytest.mark.parametrize("kind", ["new", "replace", "mixed", "frame", "array", "self"])
@pytest.mark.parametrize("name", sorted(_assign_frames()))
def test_assign_columns_is_assign(name: str, kind: str) -> None:
    """`base.assign_columns` = `frame.assign(**values)` (index, column index, attrs, dtypes)."""
    frame = _assign_frames()[name]
    n = pd.Series([1.5, 2.5, 3.5], index=frame.index)
    match kind:
        case "new":
            values = {"n1": n, "n2": n.astype("string"), "n3": n * 2}
        case "replace":
            values = dict.fromkeys(frame.columns[:1], n) or {"n1": n}
        case "mixed":
            values = {"n1": n, **dict.fromkeys(frame.columns[:1], n)}
        case "frame":
            values = pd.DataFrame({"n1": n, "n2": n * 2}, index=frame.index)
        case "array":
            values = {"n1": n.to_numpy(), "n2": n.array}
        case _:
            values = {"self": n, "n1": n}
    result = base.assign_columns(frame, values)
    expected = frame.copy(deep=False)
    for column, value in values.items():
        expected[column] = value
    if kind != "self" and all(isinstance(c, str) for c in values):
        pd.testing.assert_frame_equal(frame.assign(**values), expected)
    pd.testing.assert_frame_equal(result, expected, check_index_type=True, check_column_type=True)
    assert result.attrs == expected.attrs
    assert type(result.index) is type(expected.index)


def test_many_new_columns_do_not_fragment() -> None:
    """New columns go in with one `concat`, not one `insert` each (#54)."""
    frame = pd.DataFrame({f"c{i}": [1.0, 2.0, 3.0] for i in range(60)}).convert_dtypes(
        dtype_backend="pyarrow"
    )
    params = timeseries.ToleranceBands.Params(columns=list(frame.columns))
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        result = timeseries.ToleranceBands.apply(params, frame)
    assert result.shape == (3, 180)


# --- CombineColumns (Arrow join), NanToMissing (columns that can hold NaN), years ------------


def _text_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "s": pd.array(["a", None, "c", "d"], dtype="string"),
        "str": pd.Series(["p", None, "r", "s"], dtype="str"),
        "o": pd.Series(["u", None, 3, float("nan")], dtype=object),
        "i": pd.array([1, 2, None, 4], dtype="int64[pyarrow]"),
        "f": [1.5, float("nan"), 3.0, None],
        "t": pd.to_datetime(["2024-01-01", None, "2024-01-03", "2024-01-04"]),
    })


@pytest.mark.parametrize("na_rep", ["", "?", None])
@pytest.mark.parametrize("sep", [" ", "", " | "])
def test_combine_columns_is_str_cat(sep: str, na_rep: str | None) -> None:
    """The Arrow join gives what `Series.str.cat` gave (values, missing values, dtype)."""
    frame = _text_frame()
    cols = list(frame.columns)
    params = columns.CombineColumns.Params(columns=cols, name="all", sep=sep, na_rep=na_rep)
    result = columns.CombineColumns.apply(params, frame)
    first, *rest = cols
    expected = (
        frame[first].astype("string").str.cat(frame[rest].astype("string"), sep=sep, na_rep=na_rep)
    )
    pd.testing.assert_series_equal(result["all"], expected, check_names=False)


def test_combine_columns_code_with_more_arguments_is_custom_code() -> None:
    """`**kwargs` (or other options) in the join: not this op (#55: they were dropped)."""
    join = (
        "df = df.assign(c=pd.array(pc.binary_join_element_wise(\n"
        '    pa.array(df["s"].astype("string")), pa.array(df["k"].astype("string")),\n'
        '    pa.scalar(" ", pa.large_string()), {}\n'
        '), dtype="string"))'
    )
    old = (
        'df = df.assign(c=df["s"].astype("string").str.cat(\n'
        '    df[["k"]].astype("string"), sep=" ", na_rep="", **opts\n'
        "))"
    )
    for code in (old, join.format("**opts"), join.format('null_handling="skip"')):
        assert _parse_one(code).op_id == "custom_code"


def test_nan_to_missing_all_columns_is_mask_of_all() -> None:
    """Only the columns that can hold NaN are masked: the same result as masking all (#54)."""
    frame = _text_frame()
    frame["c"] = [1 + 1j, complex("nan"), 3j, 4.0]
    frame["arrow"] = pd.array(pa.array([1.0, float("nan"), None, 4.0]))
    result = missing.NanToMissing.apply(missing.NanToMissing.Params(), frame)
    pd.testing.assert_frame_equal(result, frame.mask(lambda d: d != d))  # noqa: PLR0124


def test_float_year_before_1000() -> None:
    """The year's start is arithmetic: no 4-digit text year needed (#54)."""
    frame = pd.DataFrame({"y": pd.array([500.0, 1999.0, None, 12.0], dtype="float64[pyarrow]")})
    result = dates.FloatYearToDatetime.apply(dates.FloatYearToDatetime.Params(columns=["y"]), frame)
    assert result["y"].tolist()[:2] == [pd.Timestamp("0500-01-01"), pd.Timestamp("1999-01-01")]
    assert result["y"].isna().tolist() == [False, False, True, False]


def test_arrow_modulo_raises_helpful_op_error() -> None:
    """#117: % / .mod on Arrow columns raises OpError naming the cast/floor-div workaround."""
    from datacook.engine.ops.base import OpError

    df = pd.DataFrame({"x": [1, 2, 3, 4]}).convert_dtypes(dtype_backend="pyarrow")
    for expr in ("x % 2 == 0", "x.mod(2) == 0"):
        with pytest.raises(OpError, match=r"astype\('Int64'\)"):
            rows.FilterRows.apply(rows.FilterRows.Params(expr=expr), df)
    with pytest.raises(OpError, match=r"astype\('Int64'\)"):
        columns.CalculateColumns.apply(columns.CalculateColumns.Params(expr="y = x % 2"), df)
    # Workarounds keep working cleanly
    filtered = rows.FilterRows.apply(rows.FilterRows.Params(expr="x.astype('Int64') % 2 == 0"), df)
    assert filtered["x"].tolist() == [2, 4]


@pytest.mark.parametrize("op", [rows.NLargest, rows.NSmallest])
@pytest.mark.parametrize("keep", ["first", "last", "all"])
def test_nlargest_nsmallest_work_on_arrow_temporal_columns(op, keep: str) -> None:
    """#119: NLargest / NSmallest work on Arrow timestamps, tz timestamps, dates, and durations."""
    ts = pd.date_range("2024-01-01", periods=5, freq="D")
    df = pd.DataFrame(
        {
            "ts_np": pd.to_datetime([ts[0], pd.NaT, ts[2], ts[2], ts[1]]),
            "ts_a": pd.array([ts[0], None, ts[2], ts[2], ts[1]], dtype="timestamp[us][pyarrow]"),
            "ts_tz": pd.array(
                [
                    ts[0].tz_localize("UTC"),
                    None,
                    ts[2].tz_localize("UTC"),
                    ts[2].tz_localize("UTC"),
                    ts[1].tz_localize("UTC"),
                ],
                dtype="timestamp[us, tz=UTC][pyarrow]",
            ),
            "date_a": pd.array(
                [ts[0].date(), None, ts[2].date(), ts[2].date(), ts[1].date()],
                dtype=pd.ArrowDtype(pa.date32()),
            ),
            "dur_a": pd.array(
                [
                    pd.Timedelta(1, "D"),
                    None,
                    pd.Timedelta(3, "D"),
                    pd.Timedelta(3, "D"),
                    pd.Timedelta(2, "D"),
                ],
                dtype="duration[us][pyarrow]",
            ),
            "v": [10, 20, 30, 40, 50],
        },
        index=[100, 100, 200, 200, 300],
    )
    expected = getattr(df, op.method)(2, columns=["ts_np"], keep=keep)
    for col in ("ts_a", "ts_tz", "date_a", "dur_a"):
        params = op.Params(n=2, columns=[col], keep=keep)
        actual = op.apply(params, df)
        assert actual["v"].tolist() == expected["v"].tolist()
        assert actual.index.tolist() == expected.index.tolist()
        # Generated code produces identical DataFrame and parses back cleanly
        code_text = op.to_code(params, ["df"], "df")
        ns: dict = {"df": df}
        exec(code_text, ns)
        pd.testing.assert_frame_equal(ns["df"], actual)
        assert _parse_one(code_text) == op.record(params)
    # Plain df.nlargest / df.nsmallest in imported scripts still parses cleanly
    plain = f'df = df.{op.method}(2, columns=["v"], keep={keep!r})'
    assert _parse_one(plain) == op.record(n=2, columns=["v"], keep=keep)
