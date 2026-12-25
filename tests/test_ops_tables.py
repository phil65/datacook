"""Steps on tables as other steps and files make them.

Two columns of the same name (joined tables), decimals, dates next to numbers, categories.
"""

from typing import TYPE_CHECKING

import pandas as pd
import pytest

from datacook.engine import Session, default_ops, formats, parser
from datacook.engine.ops import OpError, columns, missing, sources, stats, values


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
