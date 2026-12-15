"""#1: filter / formula expressions cannot run code (`engine.ops.expressions`)."""

from typing import TYPE_CHECKING

import pandas as pd
import pydantic
import pytest

from datacook.engine import Session, parser, project, recipes
from datacook.engine.ops import code, columns, default_ops, rows
from datacook.engine.ops.expressions import ALLOWED_ATTRIBUTES, UnsafeExpression, check


if TYPE_CHECKING:
    import pathlib


def _exploits(marker: pathlib.Path) -> list[str]:
    """The expressions of issue #1, each creating `marker` when pandas evaluates it.

    `os.mkdir` instead of the issue's `os.system("touch ...")`: the same reach, on every OS.
    """
    path = marker.as_posix()  # no backslashes (Windows) in the string literals
    run = f'mkdir("{path}")'
    return [
        f"b = @frames.pd.io.common.os.{run}",  # `@` reaches the caller's globals
        f"@frames.pd.io.common.os.{run} == 0",
        # no `@` needed: attributes of a column reach any module
        f"b = a.to_csv.__globals__['sys'].modules['os'].{run}",
        f"a.to_csv.__globals__['sys'].modules['os'].{run} == 0",
        f"b = `__pd_eval_local_frames`.pd.io.common.os.{run}",  # `@` spelled out
        f'b = a.to_csv("{path}")',  # a column method writing a file
        f'b = a.to_numpy().tofile("{path}")',
    ]


def test_pandas_runs_the_exploits(tmp_path: pathlib.Path) -> None:
    """The reason for the check: pandas itself evaluates them (no sandbox)."""
    marker = tmp_path / "m"
    pd.DataFrame({"a": [1]}).eval(_exploits(marker)[2], local_dict={}, global_dict={})
    assert marker.exists()


@pytest.mark.parametrize("op", [rows.FilterRows, columns.CalculateColumns])
def test_exploits_are_rejected(op, tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "m"
    for expr in _exploits(marker):
        with pytest.raises(pydantic.ValidationError, match="not allowed"):
            op.Params(expr=expr)
    assert not marker.exists()


def _file_project(expr: str, **params: object) -> dict:
    return {
        "format": "datacook-project",
        "version": 1,
        "nodes": [
            {"id": "n1", "op": "inline_data", "params": {"data": {"a": [1]}}, "parents": []},
            {
                "id": "n2",
                "op": "calculate_columns",
                "params": {"expr": expr, **params},
                "parents": ["n1"],
                "name": "Totals",
                "comment": "from a colleague",
            },
            {"id": "n3", "op": "filter_rows", "params": {"expr": "a > 0"}, "parents": ["n2"]},
        ],
    }


def test_exploit_in_a_project_file_loads_as_custom_code(tmp_path: pathlib.Path) -> None:
    """The file opens; the step is code (shown and approved like any code), nothing ran."""
    marker = tmp_path / "m"
    expr = _exploits(marker)[2]
    with Session() as session:
        assert project.from_dict(session, _file_project(expr)) == ["n2"]
        node = session["n2"]
        assert node.record.op_id == code.CustomCode.id
        expected = columns.CalculateColumns.to_code(
            columns.CalculateColumns.Params.model_construct(expr=expr), ["df"], "df"
        )
        assert node.record.params.code == expected
        assert expected.startswith("df = df.eval(")
        assert (node.name, node.comment, node.parents) == ("Totals", "from a colleague", ("n1",))
        assert session["n3"].parents == ("n2",)
        assert session["n3"].record.op_id == rows.FilterRows.id  # safe ones stay
    assert not marker.exists()


def test_other_invalid_params_still_fail_to_load() -> None:
    with Session() as session, pytest.raises(project.ProjectError, match="extra"):
        project.from_dict(session, _file_project("b = a.to_csv('x')", engine="python"))


def test_exploit_in_a_recipe_loads_as_custom_code(tmp_path: pathlib.Path) -> None:
    data = {
        "format": "datacook-recipe",
        "version": 1,
        "name": "Clean",
        "steps": [
            {"op": "filter_rows", "params": {"expr": "a > 0"}, "inputs": ["input"]},
            {"op": "filter_rows", "params": {"expr": _exploits(tmp_path / "m")[1]}, "inputs": [0]},
        ],
    }
    recipe = recipes.from_dict(data, default_ops())
    assert recipe.converted == (1,)
    assert [s.record.op_id for s in recipe.steps] == [rows.FilterRows.id, code.CustomCode.id]
    assert recipe.steps[1].record.params.code.startswith("df = df.query(")


def test_apply_uses_no_variables_of_the_caller(tmp_path: pathlib.Path) -> None:
    """Even params that skipped validation cannot reach `@` variables in `apply`."""
    marker = tmp_path / "m"
    df = pd.DataFrame({"a": [1, 2, 3]})
    params = columns.CalculateColumns.Params.model_construct(expr=_exploits(marker)[0])
    with pytest.raises(Exception, match="frames"):
        columns.CalculateColumns.apply(params, df)
    params = rows.FilterRows.Params.model_construct(expr=_exploits(marker)[1])
    with pytest.raises(Exception, match="frames"):
        rows.FilterRows.apply(params, df)
    assert not marker.exists()


@pytest.mark.parametrize(
    "expr",
    [
        "a > 1 and b == 'x'",
        "a > 1 & (b != 'y') | ~(a == 2)",
        "a in [1, 2] and b not in ('z',)",
        "`my col` > 0",
        "b.str.contains('x') and b.str.len() == 1",
        "b.str.upper().str.startswith('X')",
        "b.str[0] == 'x'",
        "d.dt.year == 2020 and d.dt.month > 1",
        "d > '2020-01-15'",
        "a.isin([1, 3]) and a.between(1, 3)",
        "a.rolling(2).mean() > 1 or a.isna()",
        "sin(a) > 0 and abs(a) < 10",
        "a.astype('float64') / 2 > 0.5",
        "email.str.contains('@')",  # `@` inside a string
    ],
)
def test_ordinary_filters_are_allowed(expr: str) -> None:
    df = pd.DataFrame({
        "a": [1, 2, 3],
        "b": ["x", "y", "z"],
        "my col": [1, -1, 2],
        "d": pd.to_datetime(["2020-01-01", "2020-02-01", "2021-03-01"]),
        "email": ["a@b", "c", "d@e"],
    })
    params = rows.FilterRows.Params(expr=expr)
    pd.testing.assert_frame_equal(rows.FilterRows.apply(params, df), df.query(expr))


def test_formulas_are_allowed() -> None:
    df = pd.DataFrame({"price": [1.0, 2.0], "name": ["ab", "c"]})
    expr = "total = price * 2\nn = name.str.len()\nr = price.round(0)"
    result = columns.CalculateColumns.apply(columns.CalculateColumns.Params(expr=expr), df)
    pd.testing.assert_frame_equal(result, df.eval(expr))


@pytest.mark.parametrize(
    ("expr", "match"),
    [
        ("@x > 1", r"@x"),
        ("a.apply(print) > 0", r"\.apply"),
        ("a.map(len) > 0", r"\.map"),
        ("a.pipe(len) > 0", r"\.pipe"),
        ("a.__class__ > 0", r"\.__class__"),
        ("__builtins__ > 0", "__builtins__"),
        ("(x := a) > 0", "NamedExpr"),
        ("[x for x in a]", "ListComp"),
        ("lambda: 1", "Lambda"),
        ("f'{a}'", "JoinedStr"),
        ("a.str.format('{0.__class__}')", r"\.format"),
    ],
)
def test_check_names_the_problem(expr: str, match: str) -> None:
    with pytest.raises(UnsafeExpression, match=match):
        check(expr)


def test_unreadable_expressions_are_rejected() -> None:
    with pytest.raises(UnsafeExpression, match="not a valid expression"):
        check("a >")
    with pytest.raises(UnsafeExpression, match="not a valid expression"):
        check("`a` + 'b")


def test_allowed_attributes_have_no_io_or_callables() -> None:
    bad = {a for a in ALLOWED_ATTRIBUTES if a.startswith(("_", "to_", "read"))}
    bad |= ALLOWED_ATTRIBUTES & {"apply", "map", "pipe", "agg", "aggregate", "transform", "eval"}
    bad |= ALLOWED_ATTRIBUTES & {"query", "plot", "values", "array", "tofile", "dump", "format"}
    assert not bad


def test_unsafe_query_in_a_script_becomes_custom_code() -> None:
    registry = default_ops()
    script = (
        'import pandas as pd\n\ndf = pd.read_csv("data.csv")\n\n'
        'df = df.query("a > 0")\n\n'
        "df = df.query(\"a.to_csv('x') == 0\")\n\n"
        "df = df.eval(\"b = a.to_csv('x')\")\n"
    )
    steps = parser.parse(script, registry).steps
    ops = [s.record.op_id for s in steps]
    assert ops[-3:] == [rows.FilterRows.id, code.CustomCode.id, code.CustomCode.id]


def test_unsafe_group_condition_in_a_project_file_loads_as_custom_code() -> None:
    """A step with more params than the expression (group keys) loads as blocked code too."""
    from datacook.engine.ops import groups

    data = {
        "format": "datacook-project",
        "version": 1,
        "nodes": [
            {"id": "n1", "op": "inline_data", "params": {"data": {"k": [1]}}, "parents": []},
            {
                "id": "n2",
                "op": "filter_groups_expr",
                "params": {"by": ["k"], "expr": "@limit < size"},
                "parents": ["n1"],
            },
        ],
    }
    with Session() as session:
        assert project.from_dict(session, data) == ["n2"]
        node = session["n2"]
        assert node.record.op_id == code.CustomCode.id
        text = node.record.params.code
        assert '.eval("@limit < size")' in text
        assert 'size=df.groupby(["k"])["k"].transform("size")' in text
    bad_keys = {**data["nodes"][1], "params": {"by": [], "expr": "@limit < size"}}
    with Session() as session, pytest.raises(project.ProjectError):
        project.from_dict(session, {**data, "nodes": [data["nodes"][0], bad_keys]})
    assert groups.FilterGroupsByExpression.id == "filter_groups_expr"
