"""Steps on tables as other steps and files make them.

Two columns of the same name (joined tables), decimals, dates next to numbers, categories.
"""

import datetime as dt
import decimal
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pytest

from datacook.engine import Session, default_ops, formats, parser
from datacook.engine.ops import (
    OpError,
    categorical,
    columns,
    groups,
    missing,
    reshape,
    sources,
    stats,
    values,
)


if TYPE_CHECKING:
    import pathlib

    from datacook.engine.ops import OpRecord


def _run(record: OpRecord, *frames: pd.DataFrame) -> pd.DataFrame:
    """The step's result, after checking that its code gives the same and is read back."""
    op = default_ops()[record.op_id]
    names = ["df", "other"][: len(frames)]
    code = op.to_code(record.params, names, "df")
    result = op.apply(record.params, *frames)
    namespace = dict(zip(names, frames))
    exec("\n".join([*op.imports_for(record.params), code]), namespace)
    pd.testing.assert_frame_equal(namespace["df"], result)
    assert parser.parse(code, default_ops(), inputs=names).records == [record]
    return result


# --- two columns of the same name ---------------------------------------------------------


@pytest.fixture(params=["pyarrow", "numpy_nullable", "numpy"])
def joined(request: pytest.FixtureRequest) -> pd.DataFrame:
    """Two tables side by side, both with the columns `n` and `v`."""
    left = pd.DataFrame({"k": [1, 2], "n": [10, 20], "v": [1.0, None]})
    right = pd.DataFrame({"n": [-7, -8], "v": [None, 6.0]})
    if request.param != "numpy":
        left, right = (f.convert_dtypes(dtype_backend=request.param) for f in (left, right))
    return pd.concat([left, right], axis=1)


def _columns(frame: pd.DataFrame) -> list[list[object]]:
    return [
        [None if pd.isna(v) else v for v in frame.iloc[:, i].tolist()]
        for i in range(frame.shape[1])
    ]


def test_steps_on_every_column_keep_repeated_names_apart(joined) -> None:
    filled = _run(missing.FillMissing.record(value=0.5), joined)
    assert _columns(filled) == [[1, 2], [10, 20], [1, 0.5], [-7, -8], [0.5, 6]]
    replaced = _run(values.ReplaceValues.record(to_replace=[2], value=2.5), joined)
    assert _columns(replaced) == [[1, 2.5], [10, 20], [1, None], [-7, -8], [None, 6]]
    unchanged = _run(missing.NanToMissing.record(), joined)
    assert _columns(unchanged) == _columns(joined)


@pytest.mark.parametrize(
    "record",
    [
        missing.FillMissing.record(value={"n": 0.5}),
        values.ReplaceValues.record(to_replace=[10], value=2.5, columns=["n"]),
        values.Clip.record(columns=["n"], lower=0),
        values.Clip.record(columns=["n"], lower=0.5),
        values.Abs.record(columns=["n"]),
        missing.FillForward.record(columns=["k", "n"]),
        missing.Interpolate.record(columns=["n"]),
        missing.NanToMissing.record(columns=["n"]),
        missing.FillWithStatistic.record(columns=["n"]),
        missing.FillWithStatistic.record(columns=["n"], statistic="max"),
        columns.Downcast.record(columns=["n"]),
        columns.DuplicateColumns.record(columns=["n"]),
    ],
    ids=lambda record: record.op_id,
)
def test_steps_that_write_back_by_name_refuse_repeated_names(joined, record) -> None:
    op = default_ops()[record.op_id]
    with pytest.raises(OpError, match="several columns named 'n'"):
        op.apply(record.params, joined)
    op.apply(record.params, joined.iloc[:, :3])


def test_other_columns_of_a_table_with_repeated_names(joined) -> None:
    result = _run(values.Clip.record(columns=["k"], lower=1.5), joined)
    assert _columns(result) == [[1.5, 2], *_columns(joined)[1:]]


OLD_FLOATS = """out = df.copy(deep=False)
for name, column in out.select_dtypes("integer").items():
    out[name] = column.mul(1.0)
out = out.fillna(0.5)"""
OLD_NAN = """out = df.copy(deep=False)
for name, column in out.select_dtypes(["inexact", "object"], exclude="str").items():
    out[name] = column.mask(column != column)"""


@pytest.mark.parametrize(
    ("code", "record"),
    [(OLD_FLOATS, missing.FillMissing.record(value=0.5)), (OLD_NAN, missing.NanToMissing.record())],
    ids=["fill_missing", "nan_to_missing"],
)
def test_code_of_older_versions_is_still_read(code: str, record: OpRecord) -> None:
    assert parser.parse(code, default_ops(), inputs=["df"]).records == [record]


# --- bins in Arrow files ------------------------------------------------------------------


@pytest.mark.parametrize("extension", ["parquet", "feather"])
def test_bins_are_exported_as_text_categories(tmp_path: pathlib.Path, extension: str) -> None:
    session, registry = Session(), formats.FormatRegistry()
    data = {"id": [1, 2, 3, 4], "v": [5.0, 1.0, None, 9.0]}
    root = session.add(sources.InlineData.record(data=data))
    bins = session.add(stats.Bin.record(columns=["v"], bins=[0, 2, 6, 9]), [root.id])
    path = tmp_path / f"bins.{extension}"
    registry.write(session, bins.id, path)
    result = session.materialize(registry.read(session, path).id)
    assert result["id"].tolist() == [1, 2, 3, 4]
    labels = result["v_bin"].astype("string")
    assert labels[[0, 1, 3]].tolist() == ["(2.0, 6.0]", "(0.0, 2.0]", "(6.0, 9.0]"]
    assert labels.isna().tolist() == [False, False, True, False]
    column = (pd.read_feather if extension == "feather" else pd.read_parquet)(path)["v_bin"]
    assert column.cat.categories.tolist() == ["(0.0, 2.0]", "(2.0, 6.0]", "(6.0, 9.0]"]
    assert column.cat.ordered
    # the table itself keeps the intervals
    assert session.materialize(bins.id)["v_bin"].iloc[0] == pd.Interval(2, 6)


# --- covariances next to dates ------------------------------------------------------------

DAYS = [dt.datetime(2024, 1, day) for day in (1, 1, 2, 2)]
TIMES = {
    "timestamp": pd.array(DAYS, dtype=pd.ArrowDtype(pa.timestamp("us"))),
    "date": pd.array([d.date() for d in DAYS], dtype=pd.ArrowDtype(pa.date32())),
    "duration": pd.array([d - DAYS[0] for d in DAYS], dtype=pd.ArrowDtype(pa.duration("us"))),
    "datetime64": pd.to_datetime(DAYS),
    "time zone": pd.to_datetime(DAYS).tz_localize("Europe/Berlin"),
    "timedelta64": pd.to_timedelta([0, 0, 1, 1], unit="D"),
}


@pytest.mark.parametrize("times", list(TIMES))
def test_covariances_leave_out_dates_and_durations(times: str) -> None:
    numbers = pd.DataFrame({
        "a": [1, 2, 3, 5],
        "b": [2.0, 5.0, 3.0, 1.0],
        "ok": [True] * 3 + [False],
    })
    table = numbers.assign(t=TIMES[times], g=["x", "x", "y", "y"])
    expected = numbers.cov().reset_index(names="column")
    pd.testing.assert_frame_equal(_run(stats.Covariance.record(), table), expected)
    chosen = _run(stats.Covariance.record(columns=["b", "t", "a"], ddof=0), table)
    assert chosen["column"].tolist() == ["b", "a"]
    per_group = _run(groups.GroupCorrelation.record(by=["g"], statistic="cov"), table)
    assert per_group["column"].tolist() == ["a", "b", "ok"] * 2
    assert per_group["b"].tolist()[:2] == [1.5, 4.5]
    with pytest.raises(TypeError, match="datetime64 or timedelta64"):
        stats.Covariance.apply(stats.Covariance.Params(columns=["t"], numeric_only=False), table)


def test_covariances_per_day() -> None:
    table = pd.DataFrame({
        "t": pd.to_datetime(DAYS),
        "a": [1, 2, 3, 5],
        "end": pd.to_datetime(DAYS),
    })
    for keys in ({"by": ["t"]}, {"time_column": "t", "freq": "1D"}):
        result = _run(groups.GroupCorrelation.record(**keys, statistic="cov"), table)
        assert result["a"].tolist() == [0.5, 2.0]


def test_covariance_code_of_older_versions_is_still_read() -> None:
    code = """df = df.cov(numeric_only=True).reset_index(names="column")

df = df.groupby(["g"]).cov(numeric_only=True).reset_index(names=["g", "column"])"""
    expected = [
        stats.Covariance.record(),
        groups.GroupCorrelation.record(by=["g"], statistic="cov"),
    ]
    assert parser.parse(code, default_ops(), inputs=["df"]).records == expected
    other = 'df = df.loc[:, lambda d: d.dtypes == "int64"].cov(numeric_only=True)'
    [record] = parser.parse(
        f'{other}.reset_index(names="column")', default_ops(), inputs=["df"]
    ).records
    assert record.op_id == "custom_code"


# --- decimals -----------------------------------------------------------------------------


def _prices(places: int) -> pd.DataFrame:
    prices = [decimal.Decimal(n) for n in (1, 2, 2)]
    dtype = pd.ArrowDtype(pa.decimal128(10 + places, places))
    return pd.DataFrame({
        "price": pd.array([*prices, None], dtype=dtype),
        "n": pd.array([4, 3, 2, 1], dtype="int64[pyarrow]"),
    })


@pytest.mark.parametrize(
    "record",
    [
        missing.FillWithStatistic.record(columns=["n", "price"]),
        missing.FillWithStatistic.record(columns=["price"], statistic="median"),
        stats.Describe.record(columns=["price"]),
        stats.Describe.record(include="all"),
        stats.CorrelationWith.record(),
    ],
    ids=["fill_mean", "fill_median", "describe", "describe_all", "corrwith"],
)
@pytest.mark.parametrize("places", [0, 2])
def test_decimals_are_refused_with_the_way_out(record: OpRecord, places: int) -> None:
    op = default_ops()[record.op_id]
    table = _prices(places)
    with pytest.raises(OpError, match=r"'price'.*double\[pyarrow\] first \(Change data type\)"):
        op.apply(record.params, *[table] * op.n_inputs)
    converted = columns.ChangeDtypes.record(dtype={"price": "double[pyarrow]"})
    _run(record, *[_run(converted, table)] * op.n_inputs)


def test_decimals_are_filled_with_values_they_can_hold() -> None:
    for statistic, expected in (("min", 1), ("max", 2), ("mode", 2)):
        record = missing.FillWithStatistic.record(columns=["price"], statistic=statistic)
        assert _run(record, _prices(2))["price"].tolist() == [1, 2, 2, expected]
    mean = _run(missing.FillWithStatistic.record(columns=["price"]), _prices(18))["price"].iloc[3]
    assert float(mean) == pytest.approx(5 / 3)


def test_other_columns_next_to_decimals_can_be_described() -> None:
    described = _run(stats.Describe.record(columns=["n"]), _prices(2))
    assert described["n"].tolist()[:2] == [4, 2.5]


# --- categories that are no text ----------------------------------------------------------


@pytest.mark.parametrize(
    ("column", "old"),
    [
        (pd.array([1, 2, 1, None], dtype="int64[pyarrow]"), "1"),
        ([True, False, True, True], "True"),
        ([1.5, 2.5, 1.5, None], "1.5"),
        (pd.cut([1, 2, 1, 1], [0, 1.5, 2]), "(0.0, 1.5]"),
    ],
    ids=["int", "bool", "float", "bins"],
)
def test_rename_categories_that_are_no_text(column: object, old: str) -> None:
    table = pd.DataFrame({"c": column})
    table["c"] = table["c"].astype("category")
    rename = categorical.RenameCategories.record(column="c", new_categories={old: "new"})
    with pytest.raises(OpError, match=r"'c' are no text .*text and then to category"):
        categorical.RenameCategories.apply(rename.params, table)
    for dtype in ("string[pyarrow]", "category"):
        table = _run(columns.ChangeDtypes.record(dtype={"c": dtype}), table)
    assert _run(rename, table)["c"].iloc[0] == "new"


def test_rename_some_text_categories() -> None:
    """A name that this table does not have is no error: a recipe runs on many files."""
    table = pd.DataFrame({"c": ["a", "b"], "empty": [None, None]}, dtype="category")
    rename = categorical.RenameCategories.record(column="c", new_categories={"a": "A", "z": "Z"})
    assert _run(rename, table)["c"].tolist() == ["A", "b"]
    empty = categorical.RenameCategories.record(column="empty", new_categories={"a": "A"})
    assert _run(empty, table)["empty"].isna().all()


# --- value counts of categories -----------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [{}, {"dropna": False}, {"normalize": True}, {"subset": ["size"], "ascending": True}],
    ids=["all", "missing", "shares", "one"],
)
def test_value_counts_of_categories_are_those_of_text(options: dict[str, object]) -> None:
    text = pd.DataFrame({"size": ["S", "M", "S", "S"], "shop": ["a", "b", "a", None]})
    table = pd.DataFrame({
        "size": pd.Categorical(text["size"], categories=["S", "M", "L"]),  # no L in the table
        "shop": pd.Categorical(text["shop"]),
    })
    record = stats.ValueCounts.record(**options)
    result, expected = _run(record, table), _run(record, text)
    assert result["size"].dtype == table["size"].dtype
    # (rows with the same count come in another order if values are missing)
    names = expected.columns.tolist()
    pd.testing.assert_frame_equal(
        result.astype(expected.dtypes).sort_values(names, ignore_index=True),
        expected.sort_values(names, ignore_index=True),
    )


def test_value_counts_with_the_empty_combinations_stay_code() -> None:
    """The code of older versions (and pandas' own) gives rows with the count 0."""
    [record] = parser.parse(
        "df = df.value_counts().reset_index()", default_ops(), inputs=["df"]
    ).records
    assert record.op_id == "custom_code"


# --- pivot tables with totals -------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["int64[pyarrow]", "Float64", "float64", "string[pyarrow]"])
@pytest.mark.parametrize(
    ("func", "expected"),
    [
        ("first", {"x": [None, 3, 3], "y": [2, None, 2], "All": [2, 3, 2]}),
        ("last", {"x": [None, 4, 4], "y": [2, None, 2], "All": [2, 4, 4]}),
    ],
)
def test_pivot_first_and_last_with_totals(
    dtype: str, func: str, expected: dict[str, list[object]]
) -> None:
    table = pd.DataFrame({
        "k": ["a", "a", "b", "b"],
        "c": ["x", "y", "x", "x"],
        "v": pd.Series([None, 2, 3, 4], dtype="Int64").astype(dtype),  # the first is missing
    })
    options = {"index": ["k"], "columns": "c", "values": "v", "aggfunc": func}
    result = _run(reshape.Pivot.record(**options, margins=True), table)
    assert result["k"].tolist() == ["a", "b", "All"]
    shown = {c: [None if pd.isna(v) else int(v) for v in result[c]] for c in ("x", "y", "All")}
    assert shown == expected
    plain = _run(reshape.Pivot.record(**options), table)  # the same without the totals
    pd.testing.assert_frame_equal(result.iloc[:2, :3], plain, check_dtype=False)
    if dtype != "string[pyarrow]":
        _run(reshape.Pivot.record(**options, margins=True, fill_value=0.5), table)


def test_pivot_with_the_users_function_stays_code() -> None:
    call = 'df.pivot_table(index=["k"], columns="c", values="v", aggfunc={}, margins={})'
    tail = ".reset_index().rename(columns=str).rename_axis(columns=None)"
    first = reshape.FIRST_LAST["first"].code
    for function, margins in ((first, False), ("lambda s: s.iloc[0]", True)):
        text = f"df = {call.format(function, margins)}{tail}"
        [record] = parser.parse(text, default_ops(), inputs=["df"]).records
        assert record.op_id == "custom_code"


# --- valid calls that the ops cannot express ----------------------------------------------

LABELS = ".reset_index().rename(columns=str).rename_axis(columns=None)"


@pytest.mark.parametrize(
    "call",
    [
        "df.replace([1, 2], [2, 1])",
        "df.replace({1: 5, 2: 6}, 0)",
        'df.describe(include=["number"]).reset_index(names="statistic")',
        'df.describe(include="number").reset_index(names="statistic")',
        f'df.pivot_table(index=["k"], columns=["c"], values="v"){LABELS}',
        f'df.pivot_table(index=["k"], columns="c", values="v", aggfunc="nunique"){LABELS}',
        'df.assign(v_bin=pd.cut(df["v"], 3, labels=False))',
        'df.assign(v_bin=pd.cut(df["v"], 3, labels=[1, 2, 3]))',
        'df.assign(r=df["r"].cat.rename_categories({1: "low", 2: "high"}))',
        'df.assign(r=df["r"].cat.rename_categories(["low", "high"]))',
    ],
)
def test_valid_calls_that_an_op_cannot_express_are_custom_code(call: str) -> None:
    """They made the import of the whole script fail."""
    text = f"df = {call}"
    table = pd.DataFrame({"k": [1, 1, 2, 2], "c": list("xyxy"), "v": [1.0, 2.0, 3.0, 4.0]})
    table["r"] = pd.Categorical([1, 2, 1, 2])
    exec(text, {"df": table, "pd": pd})  # valid pandas
    [record] = parser.parse(text, default_ops(), inputs=["df"]).records
    assert record.op_id == "custom_code"
