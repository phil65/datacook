"""Notebooks: the tree as marimo / Jupyter cells, and notebooks back to steps."""

import ast
import functools
import json
import pathlib
import shutil
import subprocess
import sys
import types
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from datacook.engine import Session, edits, notebooks, trust
from datacook.engine.formats import FormatRegistry
from datacook.engine.ops import code, combine, missing, rows, sources
from tests.test_codegen import CUSTOM_CASES


if TYPE_CHECKING:
    from collections.abc import Iterator

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tools"))
import demo_data


@pytest.fixture
def tree(session: Session) -> dict[str, Any]:
    """The codegen test tree (a branch, a named step, a merge, custom code) + loop blocks."""
    src = session.add(
        sources.InlineData.record(data={"k": [1, 2, 3, 1], "x": [1.5, None, 3.0, 4.0]}),
        name="raw",
    )
    sort = session.add(rows.SortRows.record(by=["x"], ascending=False), [src])
    fill = session.add(missing.FillForward.record(), [sort], comment="carry values forward")
    ren = session.add(columns_rename(), [src], name="Renamed")
    merged = session.add(combine.Merge.record(how="left", on=["k"]), [fill, ren])
    custom = session.add(code.CustomCode.record(code='df["z"] = df["k"] * 2'), [merged])
    custom2 = session.add(
        code.CustomCode.record(code='k = 10\n\ndf["w"] = """a\nb"""'),
        [merged],
        comment="two kinds of quotes: \"\"\" and '''",
    )
    # integer column filled with a fraction: a copy + `for name, column in ...` loop block,
    # twice, so marimo would see `name` / `column` defined by two cells
    ints = session.add(sources.InlineData.record(data={"i": [1, None, 3]}), name="ints")
    loop1 = session.add(missing.FillMissing.record(value={"i": 0.5}), [ints])
    loop2 = session.add(missing.FillMissing.record(value={"i": 1.5}), [ints], name="other")
    agg = session.add(
        combine.GroupByAggregate.record(by=["k"], aggregations=[{"column": "z", "func": "sum"}]),
        [custom],
    )
    return {n: session[node.id] for n, node in locals().items() if hasattr(node, "record")}


def columns_rename():
    from datacook.engine.ops import columns

    return columns.RenameColumns.record(columns={"x": "y"})


@pytest.fixture
def demo(tmp_path: pathlib.Path) -> Iterator[Session]:
    demo_data.stores().to_csv(tmp_path / "stores.csv", index=False)
    demo_data.sales(500).to_parquet(tmp_path / "sales.parquet", index=False)
    with demo_data.demo_project(tmp_path) as session:
        first = session.nodes()[2]
        session.update(first.id, comment="Orders without a discount\nget 0.")
        yield session


def chosen(request: pytest.FixtureRequest, fixture: str) -> Session:
    """The session of the `tree` (the `session` fixture filled) or the `demo` fixture."""
    if fixture == "tree":
        request.getfixturevalue("tree")
        return request.getfixturevalue("session")
    return request.getfixturevalue("demo")


def node_map(session: Session) -> dict[str, Any]:
    return {node.id: node for node in session.nodes()}


def cells_of(session: Session) -> list[notebooks.Cell]:
    return notebooks.cells(node_map(session), session.registry)


def expected(session: Session) -> list[tuple]:
    index = {n.id: i for i, n in enumerate(session.nodes())}
    return [
        (n.record, n.name, n.comment, tuple(index[p] for p in n.parents)) for n in session.nodes()
    ]


def imported(steps: list[notebooks.ImportedStep]) -> list[tuple]:
    return [(s.record, s.name, s.comment, s.parents) for s in steps]


def code_cells(text: str) -> list[str]:
    """The code cells of an exported `.ipynb`."""
    data = json.loads(text)
    return ["".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code"]


def assert_frames(namespace: dict[str, Any], session: Session) -> None:
    variables = {c.node_id: c.defines[0] for c in cells_of(session) if c.kind == "step"}
    assert len(variables) == len(session)
    for node_id, var in variables.items():
        pd.testing.assert_frame_equal(namespace[var], session.materialize(node_id))


# --- cells --------------------------------------------------------------------------------


def test_cells_one_variable_per_step(session: Session, tree) -> None:
    cells = cells_of(session)
    assert cells[0].kind == "imports"
    assert cells[0].defines == ("np", "pd")
    steps = cells[1:]
    assert [c.node_id for c in steps] == [n.id for n in session.nodes()]
    variables = [c.defines[0] for c in steps]
    assert len(set(variables)) == len(variables)  # each defined once
    var = {c.node_id: c.defines[0] for c in steps}
    for cell in steps:
        node = session[cell.node_id]
        assert cell.uses[: len(node.parents)] == tuple(var[p] for p in node.parents)
        assert set(cell.uses) <= {*var.values(), "pd", "np"}
    by_id = {c.node_id: c for c in steps}
    assert by_id[tree["src"].id].defines == ("df_raw",)
    assert by_id[tree["src"].id].uses == ("pd",)
    assert by_id[tree["merged"].id].uses == (var[tree["fill"].id], "df_renamed")
    assert by_id[tree["fill"].id].comment == "carry values forward"
    assert by_id[tree["custom"].id].locals == ("custom_step",)
    assert by_id[tree["loop1"].id].locals == ("column", "name")


def test_cells_of_a_path(session: Session, tree) -> None:
    cells = notebooks.cells(node_map(session), session.registry, [tree["ren"].id])
    assert [c.node_id for c in cells[1:]] == [tree["src"].id, tree["ren"].id]


# --- marimo -------------------------------------------------------------------------------

MARIMO_HEAD = '''\
import marimo

__generated_with = "{version}"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    return mo, np, pd


@app.cell
def _(pd):
    # raw
    df_raw = pd.DataFrame({{"k": [1, 2, 3, 1], "x": [1.5, None, 3.0, 4.0]}}).convert_dtypes(dtype_backend="pyarrow")
    df_raw
    return (df_raw,)


@app.cell
def _(df_raw):
    # Sort rows
    df = df_raw.sort_values(by=["x"], ascending=False)
    df
    return (df,)


@app.cell
def _(mo):
    mo.md(r"""
    carry values forward
    """)
    return


@app.cell
def _(df):
    # Fill forward
    df2 = df.ffill()
    df2
    return (df2,)
'''  # noqa: E501


def test_marimo_golden(session: Session, tree) -> None:
    text = notebooks.to_marimo(cells_of(session))
    assert text.startswith(MARIMO_HEAD.format(version=notebooks.MARIMO_VERSION))
    assert text.endswith('\n\n\nif __name__ == "__main__":\n    app.run()\n')
    # cell-local names (marimo's `_` prefix) for what several cells bind
    assert "    def _custom_step(df):\n" in text
    assert "    for _name, _column in df6[[" in text
    assert "    for _name, _column in df_other[[" in text
    # a comment with both kinds of triple quotes: an escaped literal
    assert '    mo.md("""\n    two kinds of quotes: \\"\\"\\" and \'\'\'\n    """)\n' in text
    ast.parse(text)


@pytest.mark.parametrize("fixture", ["tree", "demo"])
def test_marimo_roundtrip(request: pytest.FixtureRequest, fixture: str) -> None:
    session = chosen(request, fixture)
    text = notebooks.to_marimo(cells_of(session))
    assert notebooks.detect(text) == "marimo"
    assert imported(notebooks.parse(text, session.registry)) == expected(session)


@pytest.fixture
def fake_marimo(monkeypatch: pytest.MonkeyPatch) -> None:
    """`import marimo as mo` + `mo.md(...)` without marimo (not a dependency)."""
    monkeypatch.setitem(sys.modules, "marimo", types.SimpleNamespace(md=str))


@pytest.mark.usefixtures("fake_marimo")
def test_marimo_cells_run_in_order(session: Session, tree) -> None:
    """The cell functions called in file order compute every step's frame.

    Arguments: the names a cell uses; what it returns: what it defines.
    """
    namespace: dict[str, Any] = {}
    module = ast.parse(notebooks.to_marimo(cells_of(session)))
    for stmt in module.body:
        if not isinstance(stmt, ast.FunctionDef):
            continue
        stmt.decorator_list = []
        exec(compile(ast.Module([stmt], []), "<cell>", "exec"), namespace)
        returned = namespace[stmt.name](*(namespace[a.arg] for a in stmt.args.args))
        ret = stmt.body[-1]
        assert isinstance(ret, ast.Return)
        if ret.value is not None:
            assert isinstance(ret.value, ast.Tuple)
            names = [e.id for e in ret.value.elts if isinstance(e, ast.Name)]
            namespace.update(zip(names, returned, strict=True))
    assert_frames(namespace, session)


@functools.cache
def _marimo_command() -> list[str] | None:
    """`uvx marimo@<version>` if it runs here (not a dependency: uvx fetches it), else None."""
    uvx = shutil.which("uvx")
    if uvx is None:
        return None
    command = [uvx, f"marimo@{notebooks.MARIMO_VERSION}"]
    try:
        result = subprocess.run([*command, "--version"], capture_output=True, timeout=300)
    except subprocess.TimeoutExpired:
        return None
    return command if result.returncode == 0 else None


def _marimo(*args: str, cwd: pathlib.Path) -> subprocess.CompletedProcess[str]:
    command = _marimo_command()
    if command is None:
        pytest.skip("marimo not available (uvx missing or offline)")
    return subprocess.run(
        [*command, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        check=False,
    )


@pytest.mark.parametrize("fixture", ["tree", "demo"])
def test_marimo_checks_and_runs(
    request: pytest.FixtureRequest,
    fixture: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Marimo itself: `marimo check --strict` passes, its flat script computes the frames."""
    session = chosen(request, fixture)
    notebook = tmp_path / "notebook.py"
    notebook.write_text(notebooks.to_marimo(cells_of(session)), encoding="utf-8")
    checked = _marimo("check", "--strict", str(notebook), cwd=tmp_path)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    flat = tmp_path / "flat.py"
    exported = _marimo("export", "script", str(notebook), "-o", str(flat), cwd=tmp_path)
    assert exported.returncode == 0, exported.stdout + exported.stderr
    monkeypatch.setitem(sys.modules, "marimo", types.SimpleNamespace(md=str))  # not installed
    namespace: dict[str, Any] = {}
    exec(flat.read_text(encoding="utf-8"), namespace)
    assert_frames(namespace, session)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("marimo") is None, reason="marimo not installed"
)
def test_marimo_app_run(demo: Session, tmp_path: pathlib.Path) -> None:
    """`app.run()` (marimo's runtime, as `python notebook.py` runs it) defines every frame."""
    notebook = tmp_path / "dc_notebook.py"
    notebook.write_text(notebooks.to_marimo(cells_of(demo)), encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    try:
        module = __import__("dc_notebook")
        _outputs, defs = module.app.run()
    finally:
        sys.path.remove(str(tmp_path))
    assert_frames(dict(defs), demo)


@pytest.mark.parametrize("custom", list(CUSTOM_CASES.values()), ids=list(CUSTOM_CASES))
def test_marimo_custom_code_roundtrip(session: Session, custom: str) -> None:
    src = session.add(sources.InlineData.record(data={"a": [1, 2, 3]}))
    session.add(code.CustomCode.record(code=custom), [src], name="mine")
    session.add(code.CustomCode.record(code=custom), [src])
    for render, suffix in ((notebooks.to_marimo, ".py"), (notebooks.to_ipynb, ".ipynb")):
        text = render(cells_of(session))
        assert imported(notebooks.parse(text, session.registry, suffix)) == expected(session)


# --- Jupyter ------------------------------------------------------------------------------


def test_ipynb_layout(session: Session, tree) -> None:
    text = notebooks.to_ipynb(cells_of(session))
    assert text.startswith('{\n "cells": [\n  {\n   "cell_type": "code",')  # indent=1
    data = json.loads(text)
    assert data["nbformat"] == 4
    assert data["nbformat_minor"] == 5
    assert data["metadata"]["kernelspec"]["name"] == "python3"
    cells = data["cells"]
    assert len(cells) == 1 + 2 * len(session)
    assert "".join(cells[0]["source"]) == "import numpy as np\nimport pandas as pd"
    assert [c["cell_type"] for c in cells[1:3]] == ["markdown", "code"]
    assert "".join(cells[1]["source"]) == "## raw"
    assert cells[2]["source"][-1] == "df_raw"
    assert all(c["outputs"] == [] for c in cells if c["cell_type"] == "code")
    assert len({c["id"] for c in cells}) == len(cells)
    fill = next(c for c in cells if c["id"] == f"{tree['fill'].id}-md")
    assert "".join(fill["source"]) == "## Fill forward\n\ncarry values forward"


@pytest.mark.parametrize("fixture", ["tree", "demo"])
def test_ipynb_roundtrip_and_run(request: pytest.FixtureRequest, fixture: str) -> None:
    session = chosen(request, fixture)
    text = notebooks.to_ipynb(cells_of(session))
    assert imported(notebooks.parse(text, session.registry, ".ipynb")) == expected(session)
    namespace: dict[str, Any] = {}
    for cell in code_cells(text):
        exec(cell, namespace)
    assert_frames(namespace, session)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("ipykernel") is None, reason="needs the console extra"
)
def test_ipynb_runs_in_a_kernel(demo: Session, tmp_path: pathlib.Path) -> None:
    """Every code cell runs in a real IPython kernel; the frames match the session's."""
    from jupyter_client.manager import start_new_kernel

    text = notebooks.to_ipynb(cells_of(demo))
    variables = {c.node_id: c.defines[0] for c in cells_of(demo) if c.kind == "step"}
    out = tmp_path / "frames.pkl"
    manager, client = start_new_kernel(kernel_name="python3", cwd=str(tmp_path))
    try:
        frames = ", ".join(f"{v!r}: {v}" for v in variables.values())
        for cell in [*code_cells(text), f"pd.to_pickle({{{frames}}}, {str(out)!r})"]:
            reply = client.execute_interactive(cell, timeout=120, output_hook=lambda _msg: None)
            assert reply["content"]["status"] == "ok", reply["content"]
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
    frames = pd.read_pickle(out)
    for node_id, var in variables.items():
        pd.testing.assert_frame_equal(frames[var], demo.materialize(node_id))


# --- import -------------------------------------------------------------------------------


def test_detect() -> None:
    assert notebooks.detect("{}", ".ipynb") == "ipynb"
    assert notebooks.detect("import marimo\napp = marimo.App(width='full')\n") == "marimo"
    assert notebooks.detect("# %%\nx = 1\n") == "percent"
    assert notebooks.detect("df = df.head(2)\n") == "script"


PERCENT = """\
import pandas as pd

# %% [markdown]
# # Sales
#
# The raw data.

# %%
df = pd.DataFrame({"a": [3, 1, 2]}).convert_dtypes(dtype_backend="pyarrow")
df

# %% Sorted
df = df.sort_values(by=["a"])

# %%
df.describe()
df.head()

# %%
df.sort_values("a", inplace=True)

# %%
df["b"] = df["a"] * 2
"""


def test_import_percent(session: Session) -> None:
    steps = notebooks.parse(PERCENT, session.registry)
    assert [s.record.op_id for s in steps] == [
        "inline_data",
        "sort_rows",
        "custom_code",  # a cell that only displays: no effect on the table, but code
        "custom_code",
    ]
    assert [(s.name, s.comment) for s in steps[:2]] == [
        ("Sales", "The raw data."),
        ("Sorted", None),
    ]
    assert [s.parents for s in steps] == [(), (0,), (1,), (2,)]
    assert steps[3].record.params.code == 'df["b"] = df["a"] * 2'  # ty: ignore[unresolved-attribute]


def test_import_foreign_ipynb(session: Session) -> None:
    def cell(kind: str, source: str) -> dict[str, Any]:
        return {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}

    data = {
        "cells": [
            cell("code", "%matplotlib inline\nimport pandas as pd"),
            cell("markdown", "Load the table"),
            cell("code", 'df = pd.read_csv("data.csv", sep=";")\ndf.head()'),
            cell("markdown", "### First row\nonly one"),
            cell("code", "df = df.head(1)\ndf"),
            cell("raw", "ignored"),
            cell("code", "!pip list\ndf = df.query('@x > 0')"),
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    steps = notebooks.parse(json.dumps(data), session.registry, ".ipynb")
    assert [(s.record.op_id, s.name, s.comment) for s in steps] == [
        ("read_csv", None, "Load the table"),
        ("head", "First row", "only one"),
        ("custom_code", None, None),  # `@x`: not a safe filter expression
    ]
    assert steps[2].record.params.code == "df = df.query('@x > 0')"  # ty: ignore[unresolved-attribute]


def test_import_foreign_marimo(session: Session) -> None:
    text = '''\
import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    return mo, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Title

    Some text.
    """)
    return


@app.cell
def _(pd):
    df = pd.DataFrame({"a": [3, 1]}).convert_dtypes(dtype_backend="pyarrow")
    return (df,)


@app.cell
def _(df):
    for _i in range(2):
        _tmp = _i
    sorted_ = df.sort_values(by=["a"])
    return (sorted_,)


@app.cell
def _(sorted_):
    sorted_
    return


if __name__ == "__main__":
    app.run()
'''
    steps = notebooks.parse(text, session.registry)
    assert [(s.record.op_id, s.comment) for s in steps] == [
        ("inline_data", "# Title\n\nSome text."),
        ("custom_code", None),
    ]
    # cell-local names that nothing else uses lose marimo's `_` prefix
    assert steps[1].record.params.code.startswith("for i in range(2):\n    tmp = i\n")  # ty: ignore[unresolved-attribute]


def test_import_errors_name_the_cell(session: Session) -> None:
    data = {"cells": [{"cell_type": "code", "source": "df = (\n"}], "nbformat": 4}
    with pytest.raises(notebooks.NotebookError, match=r"cell 1, line \d"):
        notebooks.parse(json.dumps(data), session.registry, ".ipynb")
    with pytest.raises(notebooks.NotebookError, match="not a Jupyter notebook"):
        notebooks.parse("[]", session.registry, ".ipynb")


def test_imported_code_is_listed_for_trust(session: Session) -> None:
    """Imported custom code is not approved: callers list it like a project's code."""
    text = notebooks.to_ipynb(cells_of_custom(session))
    adds = notebooks.add_steps(notebooks.parse(text, session.registry, ".ipynb"))
    code_steps = trust.code_steps(((a.node_id, a.name, a.record) for a in adds), session.registry)
    assert [s.code for s in code_steps] == ['df["b"] = 1']
    with Session() as other:
        edits.apply_all(other, adds)
        other.block_code(s.key for s in code_steps)
        assert other.blocked_ids() == (adds[1].node_id,)
        with pytest.raises(trust.CodeBlocked):
            other.materialize(adds[1].node_id)


def cells_of_custom(session: Session) -> list[notebooks.Cell]:
    src = session.add(sources.InlineData.record(data={"a": [1]}))
    session.add(code.CustomCode.record(code='df["b"] = 1'), [src])
    return cells_of(session)


def test_rename_keeps_shadowed_names() -> None:
    source = (
        "for name in x:\n"
        "    y = [name for name in z]\n"
        "    f = lambda name: name\n"
        "    def g(a, name=name):\n"
        "        return name\n"
        "w = obj.name + name"
    )
    assert notebooks._rename(source, {"name": "_name"}) == (
        "for _name in x:\n"
        "    y = [name for name in z]\n"
        "    f = lambda name: name\n"
        "    def g(a, name=_name):\n"
        "        return name\n"
        "w = obj.name + _name"
    )


# --- writers ------------------------------------------------------------------------------


def test_writers(session: Session, tree, tmp_path: pathlib.Path) -> None:
    formats = FormatRegistry(session.registry)
    assert formats.writer_for("x.py").id == "script"  # `.py` alone: still the script
    assert formats.writer_for("x.ipynb").id == "ipynb"
    marimo = formats.writers["marimo"]
    path = tmp_path / "nb.py"
    marimo.write(session, tree["ren"].id, path, marimo.Params(whole_tree=False))
    steps = notebooks.parse(path.read_text(encoding="utf-8"), session.registry)
    assert [s.name for s in steps] == ["raw", "Renamed"]
    formats.write(session, tree["agg"].id, tmp_path / "nb.ipynb")
    whole = notebooks.parse((tmp_path / "nb.ipynb").read_text("utf-8"), session.registry, ".ipynb")
    assert len(whole) == len(session)


# --- review findings ------------------------------------------------------------------------


def test_marimo_cells_that_are_no_module_are_reported(session: Session) -> None:
    """An early `return` / `await` in a cell: a NotebookError naming the cell, no crash."""
    text = (
        "import marimo\n\napp = marimo.App()\n\n\n"
        "@app.cell\ndef _(df):\n    if df.empty:\n        return\n    df2 = df.head(5)\n"
        "    return (df2,)\n"
    )
    with pytest.raises(notebooks.NotebookError, match="cell 1"):
        notebooks.parse(text, session.registry)


@pytest.mark.parametrize(
    ("cell", "kept"),
    [
        ('df.insert(0, "id", 1)\ndf', 'df.insert(0, "id", 1)'),  # changes df: code
        ("print(df)", "print(df)"),
        ("df = df.head(5); df", "df = df.head(5)"),  # only the statement is cut
        ("import pandas as pd; df = df.head(2)", "df = df.head(2)"),
        ("# preview\ndf.describe()\ndisplay(df)", ""),  # comments only: no cell
    ],
)
def test_clean_code(cell: str, kept: str) -> None:
    assert notebooks._clean_code(cell) == kept


def test_magics_inside_strings_stay() -> None:
    code = '!pip list\ndf["note"] = """Status:\n!urgent\n%done"""\n%time x'
    assert notebooks._drop_magics(code) == 'df["note"] = """Status:\n!urgent\n%done"""'


def test_rename_leaves_other_bindings_and_comprehension_iterables() -> None:
    renames = {"_e": "e", "_x": "x", "_re": "re"}
    code = "try:\n    pass\nexcept ValueError as _e:\n    print(_e)\nimport re as _re\n_re.sub"
    assert notebooks._rename(code, renames) == code
    assert notebooks._rename("_x = [1]\ny = [_x for _x in _x]", renames) == (
        "x = [1]\ny = [_x for _x in x]"
    )


def test_marimo_body_keeps_decorators_and_one_line_cells(session: Session) -> None:
    text = (
        "import marimo\n\napp = marimo.App()\n\n\n"
        "@app.cell\ndef _():\n    @staticmethod\n    def _f(x):\n        return x\n    return\n\n\n"
        "@app.cell\ndef _(df): df2 = df.head(1); return (df2,)\n"
    )
    cells = notebooks.read_marimo(text)
    assert cells[0].text.startswith("@staticmethod\ndef f(x):")
    assert cells[1].text == "df2 = df.head(1)"


def test_uses_ignore_shadowed_imports(session: Session) -> None:
    src = session.add(sources.InlineData.record(data={"a": [1]}))
    session.add(code.CustomCode.record(code='df["b"] = df["a"].apply(lambda np: np * 2)'), [src])
    cell = cells_of(session)[-1]
    assert "np" not in cell.uses


def test_op_locals_come_back_next_to_custom_code_using_the_same_names(session: Session) -> None:
    ints = session.add(sources.InlineData.record(data={"i": [1, None]}))
    session.add(missing.FillMissing.record(value={"i": 0.5}), [ints])
    session.add(code.CustomCode.record(code='name = "x"\ndf[name] = 1'), [ints])
    text = notebooks.to_marimo(cells_of(session))
    assert imported(notebooks.parse(text, session.registry)) == expected(session)


def test_percent_marker_inside_multiline_string_is_ignored(session: Session) -> None:
    """#133: `# %%` inside a triple-quoted string is not treated as a percent cell marker."""
    a = session.add(sources.InlineData.record(data={"a": [1]}))
    c = session.add(code.CustomCode.record(code='df["t"] = """\n# %% not a cell\n"""'), [a.id])
    script = session.code()
    assert notebooks.detect(script) == "script"
    assert len(notebooks.read_percent(script)) == 1
    with Session() as other:
        steps = notebooks.add_steps(notebooks.parse(script, other.registry))
        edits.apply_all(other, steps)
        assert other.materialize(steps[-1].node_id)["t"][0] == session.materialize(c.id)["t"][0]
