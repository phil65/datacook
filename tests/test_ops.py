"""Every starter op: apply == exec(to_code), parse(to_code) == record, golden code."""

import io
import sys
import typing
from typing import TYPE_CHECKING

import pandas as pd
import pydantic
import pytest

from datacook.engine import default_ops, parser
from datacook.engine.ops import OpError, OpRecord, base, code, combine, missing, rows, timeseries
from tests import op_cases_text_time
from tests.op_cases import CASES


if TYPE_CHECKING:
    from datacook.engine.ops import Op


GOLDEN = {
    "select_columns": 'df = df[["s", "k"]]',
    "drop_columns": 'df = df.drop(columns=["i"])',
    "rename_columns": 'df = df.rename(columns={"x": "value", "s": "name"})',
    "astype": 'df = df.astype({"i": "float32", "k": "string[pyarrow]"})',
    "filter_rows": 'df = df.query("x > 1.5 and k != 2")',
    "sort_rows": 'df = df.sort_values(by=["k", "x"], ascending=[True, False])',
    "sort_rows_defaults": 'df = df.sort_values(by=["x"])',
    "head": "df = df.head(3)",
    "sample": "df = df.sample(n=2, random_state=7)",
    "drop_duplicates": 'df = df.drop_duplicates(subset=["s"], keep="last")',
    "fill_missing": 'df = df.fillna({"x": 0.0, "s": "?"})',
    "fill_missing_fraction": (
        "df = df.copy(deep=False)\n"
        'for name, column in df[["x", "i"]].select_dtypes("integer").items():\n'
        "    df[name] = column.mul(1.0)\n"
        'df = df.fillna({"x": 0.5, "i": 1.5})'
    ),
    "ffill": "df = df.ffill()",
    "bfill": "df = df.bfill(limit=1)",
    "drop_missing": 'df = df.dropna(subset=["x"])',
    "move_columns": 'df = df[["s", "i", *df.columns.drop(["s", "i"])]]',
    "move_columns_last": 'df = df[[*df.columns.drop(["k"]), "k"]]',
    "sort_columns": 'df = df.sort_index(axis="columns", ascending=False)',
    "add_prefix": 'df = df.add_prefix("col_")',
    "add_suffix": 'df = df.add_suffix("_1")',
    "select_dtypes": 'df = df.select_dtypes(include=["number"])',
    "select_dtypes_exclude": 'df = df.select_dtypes(exclude=["number", "category"])',
    "convert_dtypes": 'df = df.convert_dtypes(dtype_backend="pyarrow")',
    "convert_dtypes_numpy": 'df = df.convert_dtypes(dtype_backend="numpy_nullable")',
    "downcast": 'df = df.assign(**df[["k", "i"]].apply(pd.to_numeric, downcast="integer"))',
    "duplicate_columns": 'df = df.assign(**df[["x", "s"]].add_suffix("_copy"))',
    "combine_columns": (
        "df = df.assign(\n"
        "    label=pd.array(\n"
        "        pc.binary_join_element_wise(\n"
        '            pa.array(df["s"].astype("string")),\n'
        '            pa.array(df["k"].astype("string")),\n'
        '            pa.array(df["x"].astype("string")),\n'
        '            pa.scalar(" ", pa.large_string()),\n'
        '            null_handling="replace",\n'
        '            null_replacement="",\n'
        "        ),\n"
        '        dtype="string",\n'
        "    ),\n"
        ")"
    ),
    "combine_columns_missing": (
        "df = df.assign(\n"
        "    **{\n"
        '        "s k": pd.array(\n'
        "            pc.binary_join_element_wise(\n"
        '                pa.array(df["s"].astype("string")),\n'
        '                pa.array(df["k"].astype("string")),\n'
        '                pa.scalar("-", pa.large_string()),\n'
        "            ),\n"
        '            dtype="string",\n'
        "        ),\n"
        "    }\n"
        ")"
    ),
    "calculate_columns": 'df = df.eval("y = x * 2 + i\\nbig = y > 40")',
    "tail": "df = df.tail(2)",
    "nlargest": (
        'df = df.iloc[df[["x"]].reset_index(drop=True).rank(method="min")'
        '.nlargest(2, columns=["x"]).index]'
    ),
    "nsmallest": (
        'df = df.iloc[df[["k", "i"]].reset_index(drop=True).rank(method="min").nsmallest(\n'
        "    2,\n"
        '    columns=["k", "i"],\n'
        '    keep="all",\n'
        ").index]"
    ),
    "slice_rows": "df = df.iloc[1:-1]",
    "slice_rows_step": "df = df.iloc[::2]",
    "filter_isin": 'df = df[df["s"].isin(["a", "b"])]',
    "filter_isin_invert": 'df = df[~df["k"].isin([1])]',
    "filter_isin_category": 'df = df[df["c"].isin(["b", "d"])]',
    "filter_compare": 'df = df[df["x"] >= 3.0]',
    "filter_compare_text": 'df = df[df["s"] != "b"]',
    "filter_between": 'df = df[df["k"].between(1, 2)]',
    "filter_between_left": 'df = df[df["x"].between(1.5, 4.0, inclusive="left")]',
    "reset_index": "df = df.reset_index(drop=True)",
    "abs": 'df = df.assign(**df[["x"]].abs())',
    "clip": 'df = df.assign(**df[["x", "i"]].clip(lower=2.0, upper=35.0))',
    "clip_fraction": (
        "df = df.copy(deep=False)\n"
        'for name, column in df[["x", "i"]].select_dtypes("integer").items():\n'
        "    df[name] = column.mul(1.0)\n"
        'df[["x", "i"]] = df[["x", "i"]].clip(lower=2.5, upper=35.5)'
    ),
    "replace_values": "df = df.replace(3.0, 0.0)",
    "replace_values_fraction": (
        "df = df.copy(deep=False)\n"
        'for name, column in df[["i"]].select_dtypes("integer").items():\n'
        "    df[name] = column.mul(1.0)\n"
        'df = df.replace({"i": [10, 20]}, 15.5)'
    ),
    "replace_values_missing": 'df = df.replace({"s": ["a", "d"]}, pd.NA)',
    "ffill_columns": 'df = df.assign(**df[["x"]].ffill())',
    "fill_statistic": (
        "df = df.copy(deep=False)\n"
        'for name, column in df[["x"]].select_dtypes("integer").items():\n'
        "    df[name] = column.mul(1.0)\n"
        'df = df.fillna(df[["x"]].median())'
    ),
    "fill_statistic_mode": 'df = df.fillna({c: df[c].mode().get(0) for c in ["s"]})',
    "fill_statistic_mean": (
        "df = df.copy(deep=False)\n"
        'for name, column in df[["x", "i"]].select_dtypes("integer").items():\n'
        "    df[name] = column.mul(1.0)\n"
        'df = df.fillna(df[["x", "i"]].mean())'
    ),
    "fill_statistic_max": 'df = df.fillna(df[["i"]].max())',
    "interpolate": 'df = df.assign(**df[["x"]].interpolate(limit_direction="both"))',
    "drop_missing_columns": 'df = df.dropna(axis="columns", how="any")',
    "drop_missing_columns_defaults": 'df = df.dropna(axis="columns", how="all")',
    "isna": "df = df.isna()",
    "filter_missing": "df = df[df.isna().any(axis=1)]",
    "filter_missing_columns": 'df = df[df[["x", "s"]].isna().all(axis=1)]',
    "nan_to_missing": (
        "df = df.copy(deep=False)\n"
        "for i, column in df.set_axis(range(df.shape[1]), axis=1).select_dtypes(\n"
        '    ["inexact", "object"], exclude="str"\n'
        ").items():\n"
        "    df.isetitem(i, column.mask(column != column))"
    ),
    "nan_to_missing_columns": 'df = df.assign(**df[["x"]].mask(lambda d: d != d))',
    "cat_add_categories": 'df = df.assign(c=df["c"].cat.add_categories(["z"]))',
    "cat_remove_categories": 'df = df.assign(c=df["c"].cat.remove_categories(["a"]))',
    "cat_rename_categories": (
        'df = df.assign(c=df["c"].cat.rename_categories({"a": "A", "b": "B"}))'
    ),
    "cat_reorder_categories": (
        'df = df.assign(c=df["c"].cat.reorder_categories(["d", "b", "a"], ordered=True))'
    ),
    "cat_set_categories": 'df = df.assign(c=df["c"].cat.set_categories(["b", "d", "e"]))',
    "cat_as_ordered": 'df = df.assign(c=df["c"].cat.as_ordered())',
    "cat_as_unordered": 'df = df.assign(c=df["c"].cat.as_unordered())',
    "cat_remove_unused": 'df = df.assign(c=df["c"].cat.remove_unused_categories())',
    "merge": 'df = df.merge(df_right, how="left", on=["k"])',
    "groupby_aggregate": (
        'df = df.groupby(["k"], as_index=False).agg(x_sum=("x", "sum"), largest=("i", "max"))'
    ),
    "groupby_aggregate_names": (
        'df = df.groupby(["s"], as_index=False, dropna=False).agg(**{"mean x": ("x", "mean")})'
    ),
    "concat": "df = pd.concat([df, df_right], ignore_index=True)",
    "concat_columns": 'df = pd.concat([df, df_right], axis="columns", join="inner")',
    "unpivot": 'df = df.melt(id_vars=["k"], value_vars=["x", "i"], var_name="variable")',
    "unpivot_all": 'df = df.melt(var_name="column")',
    "pivot": (
        "df = df.pivot_table(\n"
        '    index=["s"],\n'
        '    columns="k",\n'
        '    values="x",\n'
        ").reset_index().rename(columns=str).rename_axis(columns=None)"
    ),
    "pivot_totals": (
        "df = df.pivot_table(\n"
        '    index=["s"],\n'
        '    columns="k",\n'
        '    values="i",\n'
        '    aggfunc="sum",\n'
        "    fill_value=0.0,\n"
        "    margins=True,\n"
        '    margins_name="Total",\n'
        ").reset_index().rename(columns=str).rename_axis(columns=None)"
    ),
    "crosstab": (
        "df = pd.crosstab(\n"
        '    [df["s"]],\n'
        '    df["k"],\n'
        ").reset_index().rename(columns=str).rename_axis(columns=None)"
    ),
    "pivot_fill_fraction": (
        "df = df.copy(deep=False)\n"
        'for name, column in df[["i"]].select_dtypes("integer").items():\n'
        "    df[name] = column.mul(1.0)\n"
        "df = df.pivot_table(\n"
        '    index=["s"],\n'
        '    columns="k",\n'
        '    values="i",\n'
        '    aggfunc="sum",\n'
        "    fill_value=0.5,\n"
        ").reset_index().rename(columns=str).rename_axis(columns=None)"
    ),
    "crosstab_shares": (
        "df = pd.crosstab(\n"
        '    [df["s"], df["c"]],\n'
        '    df["k"],\n'
        '    normalize="index",\n'
        "    margins=True,\n"
        ").reset_index().rename(columns=str).rename_axis(columns=None)"
    ),
    "transpose": (
        'df = df.transpose().reset_index(names="column")'
        ".rename(columns=str).rename_axis(columns=None)"
    ),
    "transpose_header": (
        'df = df.set_index("s").transpose().reset_index(names="field")'
        ".rename(columns=str).rename_axis(columns=None)"
    ),
    "describe": 'df = df.describe().reset_index(names="statistic")',
    "describe_all": 'df = df[["x", "s"]].describe(include="all").reset_index(names="statistic")',
    "describe_percentiles": (
        'df = df.describe(percentiles=[0.1, 0.9]).reset_index(names="statistic")'
    ),
    "var": (
        "df = df.var(\n"
        "    ddof=0,\n"
        "    numeric_only=True,\n"
        ').rename_axis("column").reset_index(name="variance")'
    ),
    "cov": (
        'df = df[["x", "i"]].loc[:, lambda d: [t.kind not in "mM" for t in d.dtypes]].cov(\n'
        "    numeric_only=True,\n"
        ').reset_index(names="column")'
    ),
    "corr": 'df = df.corr(numeric_only=True).reset_index(names="column")',
    "corr_spearman": (
        'df = df[["k", "x"]].corr(\n'
        '    method="spearman",\n'
        "    numeric_only=True,\n"
        ').reset_index(names="column")'
    ),
    "corrwith": (
        "df = df.reset_index(drop=True).corrwith(\n"
        "    df_right.reset_index(drop=True),\n"
        "    drop=True,\n"
        "    numeric_only=True,\n"
        ').rename_axis("column").reset_index(name="correlation")'
    ),
    "mode": "df = df.mode()",
    "mode_columns": 'df = df[["k", "s"]].mode(dropna=False)',
    "value_counts": 'df = df.value_counts(subset=["s"]).loc[lambda n: n > 0].reset_index()',
    "value_counts_shares": (
        "df = df.value_counts(\n"
        '    subset=["k", "s"],\n'
        "    normalize=True,\n"
        "    dropna=False,\n"
        ").loc[lambda n: n > 0].reset_index()"
    ),
    "rank": 'df = df.assign(x_rank=df["x"].rank(), i_rank=df["i"].rank())',
    "rank_replace": 'df = df.assign(k=df["k"].rank(method="dense", ascending=False, pct=True))',
    "cut": 'df = df.assign(x_bin=pd.cut(df["x"], 3))',
    "cut_open_ended": ('df = df.assign(x_bin=pd.cut(df["x"], [float("-inf"), 3.0, float("inf")]))'),
    "cut_edges": (
        "df = df.assign(\n"
        '    i_bin=pd.cut(df["i"], [0.0, 25.0, 60.0], right=False, labels=["low", "high"]),\n'
        ")"
    ),
    "get_groups": 'df = df[pd.MultiIndex.from_frame(df[["k"]]).isin([(1,), (3,)])]',
    "get_groups_drop": (
        'df = df[~pd.MultiIndex.from_frame(df[["k", "s"]]).isin([(2, "b"), (1, "d")])]'
    ),
    "get_groups_without_keys": (
        "df = df[\n"
        '    pd.MultiIndex.from_frame(df[["k", "s"]]).isin([\n'
        '        (2, "b"),\n'
        '        (1, "d"),\n'
        "    ])\n"
        '].drop(columns=["k", "s"])'
    ),
    "filter_groups": 'df = df[df.groupby(["k"])["k"].transform("size") > 1]',
    "filter_groups_mean": 'df = df[df.groupby(["s"])["x"].transform("mean") >= 3.0]',
    "filter_groups_range": (
        "df = df[\n"
        '    df.groupby(["k"])["i"].transform("max")\n'
        '    - df.groupby(["k"])["i"].transform("min")\n'
        "    < 25\n"
        "]"
    ),
    "filter_groups_expr": (
        "df = df[\n"
        '    df.groupby(["k"]).ngroup().notna()\n'
        "    & df[[]]\n"
        "    .assign(\n"
        '        size=df.groupby(["k"])["k"].transform("size"),\n'
        '        x_mean=df.groupby(["k"])["x"].transform("mean"),\n'
        "    )\n"
        '    .eval("size > 1 and x_mean < 3")\n'
        "]"
    ),
    "filter_groups_expr_not": (
        "df = df[\n"
        '    df.groupby(["s"]).ngroup().notna()\n'
        "    & df[[]]\n"
        "    .assign(\n"
        '        i_max=df.groupby(["s"])["i"].transform("max"),\n'
        '        x_count=df.groupby(["s"])["x"].transform("count"),\n'
        "    )\n"
        '    .eval("not i_max >= 30 or x_count == 0")\n'
        "]"
    ),
    "group_transform": (
        "df = df.assign(\n"
        '    x_mean=df.groupby(["k"])["x"].transform("mean"),\n'
        '    i_mean=df.groupby(["k"])["i"].transform("mean"),\n'
        ")"
    ),
    "group_transform_zscore": (
        "df = df.assign(\n"
        '    i_z=(df["i"] - df.groupby(["k", "s"])["i"].transform("mean"))'
        ' / df.groupby(["k", "s"])["i"].transform("std"),\n'
        ")"
    ),
    "group_transform_diff": 'df = df.assign(i_diff=df.groupby(["k"])["i"].diff(2))',
    "group_transform_share": (
        'df = df.assign(i_share=df["i"] / df.groupby(["c"])["i"].transform("sum"))'
    ),
    "group_transform_cumsum": ('df = df.assign(**{"x running": df.groupby(["s"])["x"].cumsum()})'),
    "group_corr": (
        'df = df.groupby(["k"])[["x", "i"]].corr(numeric_only=True).reset_index(\n'
        '    names=["k", "column"]\n'
        ")"
    ),
    "group_corr_cov": (
        "df = df.loc[\n"
        '    :, lambda d: [t.kind not in "mM" or c in ["s"] for c, t in d.dtypes.items()]\n'
        '].groupby(["s"]).cov(min_periods=2, ddof=0, numeric_only=True)'
        '.reset_index(names=["s", "column"])'
    ),
    "group_corr_spearman": (
        'df = df.groupby(["k", "s"])[["x", "i"]].corr(\n'
        '    method="spearman",\n'
        "    numeric_only=True,\n"
        ').reset_index(names=["k", "s", "column"])'
    ),
    "custom_code": 'df["twice"] = df["i"] * 2\ndf = df[df["twice"] > 20]',
}
EMPTY_FAILS = {
    "custom_code": "the code indexes rows",
    "sample": "n > rows",
    "cut": "equal-width bins need a value range",
    "crosstab_shares": "pandas: shares with totals of an empty table (IndexError)",
}
"""Cases that fail on an empty frame (apply and the code alike)."""
INDEX_NAMES_COLUMNS = {"transpose"}
"""Cases whose result shows the row labels (transpose without a header column)."""
TRANSFORM_OPS = {op.id for op in default_ops() if op.n_inputs > 0 and not op.requires}


def _inputs(op: type[Op], frame: pd.DataFrame, other: pd.DataFrame) -> list[pd.DataFrame]:
    return [frame, other][: op.n_inputs]


@pytest.fixture
def op_frame(frame) -> pd.DataFrame:
    """The engine test frame plus a categorical column `c` (categories a, b, d)."""
    return frame.assign(c=frame["s"].astype("category"))


def _namespace(op: type[Op], params, names: list[str], inputs: list[pd.DataFrame]) -> dict:
    """The inputs under their names, after the op's import lines."""
    namespace = dict(zip(names, inputs))
    exec("\n".join(op.imports_for(params)), namespace)
    return namespace


def _run_both(op: type[Op], params, inputs: list[pd.DataFrame]) -> tuple[object, object]:
    """`(op.apply result, exec(to_code) result)`; an exception is returned as its type."""
    names = ["df", "df_right"][: op.n_inputs]
    try:
        applied: object = op.apply(params, *inputs)
    except Exception as e:  # noqa: BLE001
        applied = type(e)
    namespace = _namespace(op, params, names, inputs)
    try:
        exec(op.to_code(params, names, "df"), namespace)
        executed: object = namespace["df"]
    except Exception as e:  # noqa: BLE001
        executed = type(e)
    return applied, executed


@pytest.mark.parametrize("case", sorted(CASES))
def test_apply_equals_generated_code(case: str, op_frame, other) -> None:
    op, kwargs = CASES[case]
    params = op.Params(**kwargs)
    inputs = _inputs(op, op_frame, other)
    names = ["df", "df_right"][: op.n_inputs]
    text = op.to_code(params, names, "df")
    assert text == GOLDEN[case]
    namespace = _namespace(op, params, names, inputs)
    exec(text, namespace)
    expected = op.apply(params, *inputs)
    pd.testing.assert_frame_equal(namespace["df"], expected)
    # copy-on-write: the inputs are untouched
    pd.testing.assert_frame_equal(inputs[0], op_frame)


@pytest.mark.parametrize("variant", ["empty", "numpy", "all_missing", "duplicate_index"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_edge_cases(case: str, variant: str, op_frame, other) -> None:
    """Empty frames, numpy dtypes, all-missing columns, a non-unique index: apply == code."""
    op, kwargs = CASES[case]
    match variant:
        case "empty":
            data = op_frame.iloc[:0]
        case "numpy":
            data = op_frame.astype({"k": "int64", "x": "float64", "i": "int64", "s": object})
        case "duplicate_index":  # e.g. after Sample(replace=True) or custom code
            data = op_frame.set_axis([0, 0, 1, 1, 1])
        case _:
            data = op_frame.assign(x=pd.Series([None] * 5, dtype="float64[pyarrow]"))
    applied, executed = _run_both(op, op.Params(**kwargs), _inputs(op, data, other))
    if isinstance(applied, pd.DataFrame) and isinstance(executed, pd.DataFrame):
        pd.testing.assert_frame_equal(applied, executed)
    else:
        assert applied == executed
    if variant == "empty" and case not in EMPTY_FAILS:
        assert isinstance(applied, pd.DataFrame), f"{case} fails on an empty frame"
    if (
        variant == "duplicate_index"
        and case not in INDEX_NAMES_COLUMNS
        and isinstance(applied, pd.DataFrame)
    ):
        # index labels carry no meaning: the same rows as with a unique index
        unique = op.apply(op.Params(**kwargs), *_inputs(op, op_frame, other))
        pd.testing.assert_frame_equal(
            applied.reset_index(drop=True), unique.reset_index(drop=True), check_index_type=False
        )


@pytest.mark.parametrize("case", sorted(CASES))
def test_parse_generated_code(case: str) -> None:
    op, kwargs = CASES[case]
    record = op.record(**kwargs)
    names = ["df", "df_right"][: op.n_inputs]
    parsed = parser.parse(op.to_code(record.params, names, "df"), default_ops(), inputs=names)
    assert parsed.records == [record]
    assert parsed.steps[0].parents == tuple(-1 - i for i in range(op.n_inputs))


def test_every_transform_op_has_a_case() -> None:
    cases = [*CASES.values(), *op_cases_text_time.CASES.values()]
    assert {op.id for op, _ in cases} == TRANSFORM_OPS


def test_ops_metadata() -> None:
    for op in default_ops():
        assert op.id
        assert str(op.title)
        assert op.icon.split(".", 1)[0] in {"mdi", "mdi6"}  # table-pivot is only in mdi6
        assert issubclass(op.Params, base.Params)
        op.Params.model_json_schema()  # usable as a form / tool schema


def test_record_json_roundtrip() -> None:
    from datacook.engine.ops import record_from_json

    for op, kwargs in CASES.values():
        record = op.record(**kwargs)
        assert record_from_json(record.to_json()) == record


def test_params_are_immutable() -> None:
    params = rows.Head.Params(n=2)
    with pytest.raises(ValueError, match="frozen"):
        params.n = 3  # ty: ignore[invalid-assignment]


def test_custom_code_does_not_modify_input(frame) -> None:
    params = code.CustomCode.Params(code='df["k"] = 0')
    result = code.CustomCode.apply(params, frame)
    assert (result["k"] == 0).all()
    assert frame["k"].tolist() == [1, 2, 3, 1, 2]


def test_custom_code_errors(frame) -> None:
    with pytest.raises(OpError, match="line 1"):
        code.CustomCode.apply(code.CustomCode.Params(code="df = ("), frame)
    with pytest.raises(OpError, match="DataFrame"):
        code.CustomCode.apply(code.CustomCode.Params(code="df = 1"), frame)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('import sys\nsys.exit("too few rows")', r"called exit\(\): too few rows"),
        ("exit()", r"called exit\(\)$"),
        ("df.apply(lambda _: quit(3))", r"called exit\(\): 3"),
    ],
)
def test_custom_code_that_exits_is_an_error_of_the_step(
    frame, monkeypatch: pytest.MonkeyPatch, text: str, message: str
) -> None:
    stdin = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    with pytest.raises(OpError, match=message):
        code.CustomCode.apply(code.CustomCode.Params(code=text), frame)
    assert not stdin.closed  # the built-in `exit` closes it


def test_custom_code_with_other_variables(frame) -> None:
    params = code.CustomCode.Params(code='df["z"] = 1\nif True:\n    df = df.head(2)')
    text = code.CustomCode.to_code(params, ["df_a"], "df_b")
    assert text == (
        "def custom_step(df):\n"
        '    df["z"] = 1\n'
        "    if True:\n"
        "        df = df.head(2)\n"
        "    return df\n"
        "df_b = custom_step(df_a.copy(deep=False))"
    )
    namespace = {"df_a": frame}
    exec(text, namespace)
    pd.testing.assert_frame_equal(namespace["df_b"], code.CustomCode.apply(params, frame))
    assert "df" not in namespace
    parsed = parser.parse(text, default_ops(), inputs=["df_a"])
    assert parsed.records == [OpRecord("custom_code", params)]
    assert parsed.steps[0].parents == (-1,)
    assert parsed.variables == {"df_b": 0}


def test_custom_code_function_form_parsing() -> None:
    # hand-written: other indentation, a comment indented less than the code
    text = (
        "def custom_step(df):\n"
        "  # note\n"
        "  if True:\n"
        '    df["z"] = """a\n'
        'b"""\n'
        "# outdented comment\n"
        "  return df\n"
        "df_b = custom_step(df_a)"
    )
    parsed = parser.parse(text, default_ops(), inputs=["df_a"])
    assert parsed.records == [
        code.CustomCode.record(code='# note\nif True:\n  df["z"] = """a\nb"""\n# outdented comment')
    ]


def test_literals_roundtrip() -> None:
    import ast
    import math

    for value in ["it's", 'say "x"', "a\\b\n", [1, (2,), {"k": None}], 1.5, True]:
        assert base.literal_value(ast.parse(base.literal(value), mode="eval").body) == value
    nan = base.literal_value(ast.parse(base.literal(float("nan")), mode="eval").body)
    assert math.isnan(nan)
    assert base.literal(float("-inf")) == 'float("-inf")'


COLUMN_FIELDS = {"by", "subset", "columns", "on", "left_on", "right_on", "column", "dtype"}


def _models(model: type[pydantic.BaseModel]):
    yield model
    for field in model.model_fields.values():
        for arg in (field.annotation, *typing.get_args(field.annotation)):
            for inner in (arg, *typing.get_args(arg)):
                if isinstance(inner, type) and issubclass(inner, pydantic.BaseModel):
                    yield from _models(inner)


def test_column_fields_have_widget_hints() -> None:
    """Fields holding column names tell the app to offer a column chooser."""
    seen = 0
    for op in default_ops():
        if op.n_inputs == 0:
            continue  # readers: column names of the file, there is no input frame
        for model in _models(op.Params):
            for name, field in model.model_fields.items():
                if name not in COLUMN_FIELDS:
                    continue
                extra = field.json_schema_extra
                assert isinstance(extra, dict), f"{op.id}.{name}"
                assert extra.get("widget") in {"column", "columns", "column_map"}, f"{op.id}.{name}"
                seen += 1
    assert seen >= 12
    schema = combine.Merge.Params.model_json_schema()["properties"]
    assert schema["right_on"]["widget"] == "columns"
    assert schema["right_on"]["input"] == 1


def test_sample_default_seed_is_stable() -> None:
    """The default seed (0) is passed to pandas, whose own default draws anew every time."""
    df = pd.DataFrame({"a": range(1000)})
    params = rows.Sample.Params(n=10)
    first = rows.Sample.apply(params, df)
    assert all(rows.Sample.apply(params, df).equals(first) for _ in range(5))
    assert rows.Sample.to_code(params, ["df"], "out") == "out = df.sample(n=10, random_state=0)"


def _agg_frame(kind: str) -> pd.DataFrame:
    if kind == "groupby":
        return pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 2, 3]}).convert_dtypes(
            dtype_backend="pyarrow"
        )
    return pd.DataFrame({
        "t": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:00", "2020-01-01 00:02"]),
        "v": [1, 2, 3],
    }).convert_dtypes(dtype_backend="pyarrow")


def _agg_op(kind: str, name: str):
    aggregations = [{"column": "v", "func": "sum", "name": name}]
    if kind == "groupby":
        return combine.GroupByAggregate, {"by": ["g"], "aggregations": aggregations}
    return timeseries.Resample, {
        "time_column": "t",
        "rule": "1min",
        "aggregations": aggregations,
    }


@pytest.mark.parametrize("kind", ["groupby", "resample"])
@pytest.mark.parametrize("name", ["class", "from", "func", "self", "engine", "engine_kwargs"])
def test_aggregation_result_name_survives_agg(kind: str, name: str) -> None:
    """A result name that is a keyword or an `.agg()` parameter stays a column.

    `class` used to be written as a bare keyword, so the script did not compile.
    `func`, `engine`, `engine_kwargs` and `self` were passed into `.agg()` and pandas
    read them as its own arguments.
    """
    data = _agg_frame(kind)
    op, kwargs = _agg_op(kind, name)
    params = op.Params(**kwargs)
    text = op.to_code(params, ["df"], "df")
    compile(text, "<script>", "exec")
    namespace = {"pd": pd, "df": data.copy()}
    exec(text, namespace)
    expected = op.apply(params, data)
    pd.testing.assert_frame_equal(namespace["df"], expected)
    assert name in expected.columns
    assert data.equals(_agg_frame(kind))
    parsed = parser.parse(text, default_ops(), inputs=["df"])
    assert parsed.records == [op.record(**kwargs)]


def test_groupby_shorthand_rename_stays_custom_code() -> None:
    """`.agg(a="sum").rename(...)` is not a named pair, so it stays custom code."""
    text = 'df = df.groupby(["g"], as_index=False).agg(a="sum").rename(columns={"a": "b"})'
    parsed = parser.parse(text, default_ops(), inputs=["df"])
    assert parsed.records[0].op_id != "groupby_aggregate"


def test_groupby_rename_onto_group_key_stays_custom_code() -> None:
    """Renaming an aggregation onto a group key is not the same frame as naming it that."""
    text = 'df = df.groupby(["g"], as_index=False).agg(a=("v", "sum")).rename(columns={"a": "g"})'
    parsed = parser.parse(text, default_ops(), inputs=["df"])
    assert parsed.records[0].op_id != "groupby_aggregate"


def test_groupby_collapsed_rename_stays_custom_code() -> None:
    """Two aggregation outputs renamed onto one column are not one group-by op."""
    text = (
        'df = df.groupby(["g"], as_index=False)'
        '.agg(a=("v", "sum"), b=("v", "mean"))'
        '.rename(columns={"a": "b"})'
    )
    parsed = parser.parse(text, default_ops(), inputs=["df"])
    assert parsed.records[0].op_id != "groupby_aggregate"


def test_groupby_code_compiles_when_result_name_contains_rename() -> None:
    """A long result name that contains `.rename(` must not be split mid-string."""
    name = "x.rename(y" + "z" * 40
    params = combine.GroupByAggregate.Params(
        by=["g"],
        aggregations=[combine.Aggregation(column="v", func="sum", name=name)],
    )
    text = combine.GroupByAggregate.to_code(params, ["df"], "df")
    compile(text, "<script>", "exec")
    data = pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 2, 3]}).convert_dtypes(
        dtype_backend="pyarrow"
    )
    namespace = {"pd": pd, "df": data.copy()}
    exec(text, namespace)
    expected = combine.GroupByAggregate.apply(params, data)
    pd.testing.assert_frame_equal(namespace["df"], expected)
    assert name in expected.columns


def test_drop_missing_columns_default_drops_only_empty_columns() -> None:
    """The default `how="all"` is passed: pandas' own default is "any" (#3)."""
    df = pd.DataFrame({"a": [1, None, 3], "b": [None, None, None], "c": [1, 2, 3]})
    params = missing.DropMissingColumns.Params()
    assert list(missing.DropMissingColumns.apply(params, df).columns) == ["a", "c"]
    text = missing.DropMissingColumns.to_code(params, ["df"], "df")
    namespace = {"df": df}
    exec(text, namespace)
    assert list(namespace["df"].columns) == ["a", "c"]


def test_drop_missing_columns_without_how_parses_as_pandas_default() -> None:
    """`dropna(axis="columns")` drops columns with any missing value, as pandas does (#3)."""
    parsed = parser.parse('df = df.dropna(axis="columns")', default_ops(), inputs=["df"])
    assert parsed.records == [missing.DropMissingColumns.record(how="any")]


def test_literal_value_leaves_the_syntax_tree_alone() -> None:
    """`float("inf")` is evaluated without replacing the call in the parsed statement (#9)."""
    import ast

    node = ast.parse('[float("-inf"), 0.0, float("inf")]', mode="eval").body
    before = ast.dump(node)
    assert base.literal_value(node) == [float("-inf"), 0.0, float("inf")]
    assert ast.dump(node) == before


# --- starting an op from one column (the app's "Transform '<column>'" menu) --------------


@pytest.mark.parametrize(
    ("dtype", "kind"),
    [
        ("int64", "number"),
        ("double[pyarrow]", "number"),
        ("Int64", "number"),
        ("bool[pyarrow]", "bool"),
        ("str", "text"),
        ("string[pyarrow]", "text"),
        ("large_string[pyarrow]", "text"),
        ("timestamp[us, tz=UTC][pyarrow]", "datetime"),
        ("datetime64[us]", "datetime"),
        ("timedelta64[us]", "timedelta"),
        ("category", "category"),
        ("dictionary<values=string, indices=int32, ordered=0>[pyarrow]", "category"),
        ("object", "other"),
    ],
)
def test_kind_of_dtype(dtype: str, kind: str) -> None:
    from datacook.engine import frames

    assert frames.kind_of_dtype(dtype) == kind


def test_column_target() -> None:
    ops = default_ops()
    sort = base.column_target(ops.get("sort_rows"))
    assert sort == base.ColumnTarget("by", many=True, kinds=None)
    assert sort.value("a") == ["a"]
    case = base.column_target(ops.get("str_case"))  # from the `str` accessor
    assert case is not None
    assert case.kinds == {"text"}
    assert case.accepts("text")
    assert not case.accepts("number")
    assert case.accepts("other")  # unknown dtypes are not filtered out
    gaps = base.column_target(ops.get("detect_gaps"))  # a time column
    assert gaps == base.ColumnTarget("time_column", many=False, kinds=frozenset({"datetime"}))
    assert gaps.value("t") == "t"
    rolling = base.column_target(ops.get("rolling"))  # the required one of two
    assert rolling is not None
    assert (rolling.field, rolling.kinds) == ("columns", {"number"})
    assert base.column_target(ops.get("pivot")) is None  # several required columns
    assert base.column_target(ops.get("unpivot")) is None  # two optional ones
    assert base.column_target(ops.get("merge")) is None  # two inputs
    assert base.column_target(ops.get("rename_columns")) is None  # a value per column
    assert base.column_target(ops.get("corr")) is None  # `column_menu = False`
    assert base.column_target(ops.get("read_csv")) is None
