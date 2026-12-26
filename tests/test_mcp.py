"""WP6.2: the MCP server (headless) through fastmcp's in-memory client."""

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest


pytest.importorskip("fastmcp")

from fastmcp import Client
from fastmcp.exceptions import ToolError

from datacook.engine import Session, frames, notebooks, project
from datacook.engine.ops import default_ops
from datacook.mcp import tools as tools_mod
from datacook.mcp.backend import HeadlessBackend
from datacook.mcp.server import INSTRUCTIONS, create_server


if TYPE_CHECKING:
    import pathlib


TOOLS = {
    *("find_ops", "describe_op", "open", "batch", "preview", "inspect", "tree", "code", "save"),
    *("console_run", "console_send", "console_vars", "console_interrupt", "console_restart"),
    "console_step_code",
    *("recipes", "save_recipe", "apply_recipe"),
    *("plot_kinds", "save_plot", "remove_plot", "render_plot"),
}


def sales(rows: int = 200) -> pd.DataFrame:
    return pd.DataFrame({
        "order": range(rows),
        "region": [["North", "South", "East", "West"][i % 4] for i in range(rows)],
        "product": [f"p{i % 7}" for i in range(rows)],
        "quantity": [(i % 5) - 1 for i in range(rows)],
        "price": [round(1.5 + (i % 11) * 0.25, 2) for i in range(rows)],
    })


@pytest.fixture
def csv(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "sales.csv"
    sales().to_csv(path, index=False)
    return path


class Agent:
    """Calls tools like an MCP client; `call` returns the structured result."""

    def __init__(self, client: Client) -> None:
        self.client = client

    async def call(self, tool: str, /, **args: Any) -> dict[str, Any]:
        result = await self.client.call_tool(tool, args)
        assert result.structured_content is not None
        return result.structured_content

    async def fail(self, tool: str, /, **args: Any) -> str:
        with pytest.raises(ToolError) as info:
            await self.client.call_tool(tool, args)
        return str(info.value)


@pytest.fixture
async def backend():
    backend = HeadlessBackend()
    yield backend
    backend.session.close()


@pytest.fixture
async def agent(backend: HeadlessBackend):
    async with Client(create_server(backend)) as client:
        yield Agent(client)


async def test_tools_and_instructions(backend: HeadlessBackend) -> None:
    async with Client(create_server(backend)) as client:
        names = {tool.name for tool in await client.list_tools()}
        assert names == TOOLS
        assert client.instructions == INSTRUCTIONS
    assert "batch" in INSTRUCTIONS
    assert "all or nothing" in INSTRUCTIONS


async def test_find_and_describe_ops(agent: Agent) -> None:
    categories = await agent.call("find_ops")
    assert "reshape" in categories["categories"]
    found = await agent.call("find_ops", query="group aggregate")
    assert found["ops"][0].startswith("groupby_aggregate: Group and aggregate")
    some = await agent.call("find_ops", query="", category="text", limit=3)
    assert len(some["ops"]) == 3
    assert some["more"] > 0
    described = await agent.call("describe_op", op="groupby_aggregate")
    params = described["params"]
    assert params["properties"]["by"]["x-columns"] == "a list of column names of the input"
    assert params["$defs"]["Aggregation"]["properties"]["column"]["x-columns"]
    text = json.dumps(params)
    assert '"title"' not in text
    assert '"widget"' not in text
    merge = await agent.call("describe_op", op="merge")
    assert merge["inputs"] == "2"
    assert "every input" in merge["params"]["properties"]["on"]["x-columns"]
    assert "expression" in await agent.call("describe_op", op="filter_rows")
    assert (await agent.call("describe_op", op="custom_code"))["runs_code"] == "allowed"
    assert "Did you mean: filter_rows" in await agent.fail("describe_op", op="filter_row")


async def test_open_detects_reader_params(agent: Agent, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "euro.csv"
    path.write_text("a;b\n1,5;x\n2,25;y\n", encoding="utf-8")
    opened = await agent.call("open", path=str(path), name="Euro")
    assert opened["rows"] == 2
    assert opened["name"] == "Euro"
    assert opened["columns"]["a"].startswith("double")
    assert opened["params"]["sep"] == ";"
    assert opened["params"]["decimal"] == ","
    assert opened["params"]["path"] == str(path)
    assert "No such file" in await agent.fail("open", path=str(tmp_path / "missing.csv"))
    (tmp_path / "x.unknown").write_text("x")
    assert "No reader" in await agent.fail("open", path=str(tmp_path / "x.unknown"))


async def test_batch_builds_steps_and_code(
    agent: Agent, backend: HeadlessBackend, csv: pathlib.Path
) -> None:
    await agent.call("open", path=str(csv))
    result = await agent.call(
        "batch",
        steps=[
            {"op": "filter_rows", "params": {"expr": "quantity > 0"}, "ref": "valid"},
            {
                "op": "groupby_aggregate",
                "params": {
                    "by": ["region"],
                    "aggregations": [{"column": "quantity", "func": "sum", "name": "units"}],
                },
                "name": "Units per region",
            },
            {"op": "sort_rows", "params": {"by": ["price"]}, "inputs": "$valid"},
        ],
    )
    filtered, grouped, branch = result["steps"]
    assert filtered["columns"] == "same as input"
    assert filtered["rows"] == len(sales().query("quantity > 0"))
    assert grouped["columns"] == {"region": "string", "units": "int64"}
    assert grouped["rows"] == 4
    session = backend.session
    assert session[branch["id"]].parents == (filtered["id"],)
    assert result["current"] == branch["id"]
    whole = await agent.call("code")
    assert whole["code"] == session.code()
    path = await agent.call("code", step="Units per region")
    assert path["code"] == session.code([grouped["id"]])
    assert "sort_values" not in path["code"]


async def test_batch_is_all_or_nothing(
    agent: Agent, backend: HeadlessBackend, csv: pathlib.Path
) -> None:
    opened = await agent.call("open", path=str(csv))
    before = backend.session.nodes()
    message = await agent.fail(
        "batch",
        steps=[
            {"op": "filter_rows", "params": {"expr": "quantity > 0"}},
            {"op": "rename_columns", "params": {"columns": {"price": "unit_price"}}},
            {"op": "filter_rows", "params": {"expr": "price > 2"}},  # renamed away
        ],
    )
    assert message.startswith("Step 2 (filter_rows) failed:")
    assert "Nothing was changed" in message
    assert backend.session.nodes() == before
    # invalid params, unknown ops and unknown inputs fail before anything runs
    message = await agent.fail("batch", steps=[{"op": "head", "params": {"n": "many"}}])
    assert message.startswith("Step 0 (head) failed: head params: n:")
    assert "Unknown op" in await agent.fail("batch", steps=[{"op": "nope"}])
    message = await agent.fail("batch", steps=[{"op": "sort_rows", "params": {"by": ["regio"]}}])
    assert f"input {opened['id']} has no column ['regio']; it has: order, region," in message
    message = await agent.fail("batch", steps=[{"op": "head", "inputs": "ghost"}])
    assert "Unknown step 'ghost'" in message
    assert backend.session.nodes() == before
    assert backend.current() == opened["id"]


async def test_batch_edit_and_remove(
    agent: Agent, backend: HeadlessBackend, csv: pathlib.Path
) -> None:
    await agent.call("open", path=str(csv), name="Sales")
    added = await agent.call(
        "batch",
        steps=[
            {"op": "filter_rows", "params": {"expr": "quantity > 0"}, "name": "Valid"},
            {"op": "head", "params": {"n": 5}},
            {"op": "tail", "params": {"n": 2}},
        ],
    )
    valid, head, tail = (s["id"] for s in added["steps"])
    edited = await agent.call(
        "batch", steps=[{"edit": "Valid", "params": {"expr": "quantity > 2"}, "comment": "c"}]
    )
    assert edited["steps"][0]["edited"] is True
    assert edited["steps"][0]["rows"] == len(sales().query("quantity > 2"))
    node = backend.session[valid]
    assert node.record.params.expr == "quantity > 2"
    assert node.comment == "c"
    removed = await agent.call("batch", steps=[{"remove": head, "keep_following": True}])
    assert removed["steps"][0] == {"step": 0, "removed": [head], "moved_to_its_input": [tail]}
    assert backend.session[tail].parents == (valid,)
    removed = await agent.call("batch", steps=[{"remove": valid}])
    assert removed["steps"][0]["removed"] == [valid, tail]
    assert [n.name for n in backend.session.nodes()] == ["Sales"]
    message = await agent.fail("batch", steps=[{"remove": "Sales"}, {"edit": "Sales"}])
    assert "Step 1 (edit Sales) failed: Unknown step" in message
    assert len(backend.session) == 1
    message = await agent.fail("batch", steps=[{"bogus": 1}])
    assert "'op', 'edit' or 'remove'" in message


async def test_columns_say_what_changed(agent: Agent, csv: pathlib.Path) -> None:
    await agent.call("open", path=str(csv))
    added = await agent.call(
        "batch",
        steps=[
            {"op": "calculate_columns", "params": {"expr": "total = quantity * price"}},
            {"op": "drop_columns", "params": {"columns": ["order"]}},
            {"op": "astype", "params": {"dtype": {"quantity": "float64[pyarrow]"}}},
        ],
    )
    total, dropped, cast = (s["columns"] for s in added["steps"])
    assert total == {"added": {"total": "double"}}
    assert dropped == {"removed": ["order"]}
    assert cast == {"changed": {"quantity": "double"}}


async def test_batch_step_removed_later_in_the_batch(
    agent: Agent, backend: HeadlessBackend, csv: pathlib.Path
) -> None:
    opened = await agent.call("open", path=str(csv))
    result = await agent.call(
        "batch",
        steps=[
            {"op": "head", "params": {"n": 3}, "ref": "tmp"},
            {"remove": "$tmp"},
            {"op": "tail", "params": {"n": 2}, "inputs": opened["id"]},
        ],
    )
    first, removed, tail = result["steps"]
    assert first == {"step": 0, "id": first["id"], "removed_later": True}
    assert removed["removed"] == [first["id"]]
    assert tail["rows"] == 2
    assert result["current"] == tail["id"]
    assert [n.op_id for n in backend.session.nodes()] == ["read_csv", "tail"]


async def test_inspect_odd_columns_and_values(agent: Agent, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "odd.csv"
    path.write_text("a,b\n1,0\n2,1\n", encoding="utf-8")
    await agent.call("open", path=str(path))
    await agent.call(
        "batch",
        steps=[{"op": "calculate_columns", "params": {"expr": "ratio = a / b"}}],
    )
    seen = await agent.call("inspect", profile=["ratio"])
    assert seen["profile"]["ratio"]["max"] == "inf"
    transposed = await agent.call("batch", steps=[{"op": "transpose"}])
    assert list(transposed["steps"][0]["columns"]) == ["column", "0", "1"]  # 0, 1: ints
    seen = await agent.call("inspect", columns=["1"], rows=3, profile=True)
    assert seen["data"].splitlines() == ["1", "2", "1", "2.0"]  # object column: as is
    assert seen["profile"]["1"]["missing"] == 0


async def test_params_read_back_as_an_object(agent: Agent, csv: pathlib.Path) -> None:
    await agent.call("open", path=str(csv))
    aggregations = [{"column": "quantity", "name": "units"}]  # func: the default "sum"
    added = await agent.call(
        "batch",
        steps=[
            {"op": "groupby_aggregate", "params": {"by": ["region"], "aggregations": aggregations}}
        ],
    )
    seen = await agent.call("inspect", step=added["steps"][0]["id"], rows=0)
    assert seen["params"] == {  # top-level defaults (dropna, sort) left out, nested kept
        "by": ["region"],
        "aggregations": [{"column": "quantity", "func": "sum", "name": "units"}],
    }
    big = {"op": "inline_data", "params": {"data": {"a": list(range(1000))}}, "inputs": []}
    added = await agent.call("batch", steps=[big])
    seen = await agent.call("inspect", step=added["steps"][0]["id"], rows=0)
    assert isinstance(seen["params"], str)
    assert len(seen["params"]) == tools_mod.MAX_PARAMS
    assert seen["params"].endswith("…")
    assert "cut at" in seen["params_note"]


async def test_edit_warns_about_following_steps(agent: Agent, csv: pathlib.Path) -> None:
    await agent.call("open", path=str(csv))
    added = await agent.call(
        "batch",
        steps=[
            {"op": "select_columns", "params": {"columns": ["region", "price"]}},
            {"op": "filter_rows", "params": {"expr": "price > 2"}},
        ],
    )
    select = added["steps"][0]["id"]
    edited = await agent.call("batch", steps=[{"edit": select, "params": {"columns": ["region"]}}])
    assert len(edited["warnings"]) == 1
    assert "after the change fails" in edited["warnings"][0]


async def test_preview_adds_nothing(
    agent: Agent, backend: HeadlessBackend, csv: pathlib.Path
) -> None:
    await agent.call("open", path=str(csv))
    count = len(backend.session)
    preview = await agent.call(
        "preview", op="filter_rows", params={"expr": "region == 'North'"}, rows=3
    )
    assert preview["rows"] == 50
    assert preview["columns"] == "same as input"
    assert len(preview["data"].splitlines()) == 4  # header + 3 rows
    assert len(backend.session) == count
    assert "failed" in await agent.fail("preview", op="filter_rows", params={"expr": "zz > 1"})


async def test_inspect_is_bounded(
    agent: Agent, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wide = pd.DataFrame({f"c{i}": range(300) for i in range(45)})
    wide["text"] = ["x" * 200] * 300
    path = tmp_path / "wide.parquet"
    wide.to_parquet(path)
    await agent.call("open", path=str(path))
    assert "less than or equal to 50" in await agent.fail("inspect", rows=500)
    seen = await agent.call("inspect", rows=50)
    assert len(seen["data"].splitlines()) == 51
    assert seen["data"].splitlines()[0].count("|") == tools_mod.MAX_DATA_COLUMNS - 1
    assert "first 30 of 46 columns" in seen["data_note"]
    assert seen["data_rows"] == "0-49 of 300"
    narrow = await agent.call("inspect", columns=["text"], rows=2, offset=10, profile=True)
    lines = narrow["data"].splitlines()
    assert lines[0] == "text"
    assert len(lines[1]) == tools_mod.CELL_WIDTH
    assert narrow["data_rows"] == "10-11 of 300"
    assert narrow["profile"]["text"] == {"missing": 0, "distinct": 1, "top": {"x" * 39 + "…": 300}}
    numbers = await agent.call("inspect", rows=0, profile=["c1"])
    assert "data" not in numbers
    assert numbers["profile"]["c1"]["min"] == 0
    assert numbers["profile"]["c1"]["max"] == 299
    assert "Unknown columns" in await agent.fail("inspect", columns=["nope"])
    assert "No steps yet" not in json.dumps(numbers)
    monkeypatch.setattr(frames, "PROFILE_ROWS", 100)  # long frames: a sample, said so
    sampled = await agent.call("inspect", rows=0, profile=["c1"])
    assert "random sample of 100 of 300 rows" in sampled["profile_note"]
    assert sampled["profile"]["c1"]["distinct_in_sample"] == 100
    assert (sampled["profile"]["c1"]["min"], sampled["profile"]["c1"]["max"]) == (0, 299)


async def test_inspect_without_steps(agent: Agent) -> None:
    assert "No steps yet" in await agent.fail("inspect")
    assert (await agent.call("tree"))["tree"] == "(empty: open a data file)"


async def test_tree(agent: Agent, csv: pathlib.Path) -> None:
    opened = await agent.call("open", path=str(csv))
    first = await agent.call("batch", steps=[{"op": "head", "params": {"n": 3}}])
    branch = await agent.call(
        "batch", steps=[{"op": "tail", "params": {"n": 2}, "inputs": opened["id"]}]
    )
    tree = await agent.call("tree")
    lines = tree["tree"].splitlines()
    assert lines[0] == f"{opened['id']} CSV file 'sales.csv' [200 x 5]"
    assert lines[1] == f'{first["steps"][0]["id"]} First rows {{"n": 3}} [3 x 5]'
    tail_id = branch["steps"][0]["id"]
    assert lines[2] == (f'  {tail_id} after {opened["id"]}: Last rows {{"n": 2}} [2 x 5] ← current')
    assert tree["current"] == tail_id


async def test_save(agent: Agent, csv: pathlib.Path, tmp_path: pathlib.Path) -> None:
    await agent.call("open", path=str(csv))
    added = await agent.call(
        "batch",
        steps=[
            {
                "op": "groupby_aggregate",
                "params": {"by": ["region"], "aggregations": [{"column": "price"}]},
            }
        ],
    )
    grouped = added["steps"][0]["id"]
    saved = await agent.call("save", path=str(tmp_path / "out.csv"), options={"sep": ";"})
    assert saved["step"] == grouped
    assert (tmp_path / "out.csv").read_text().splitlines()[0] == "region;price_sum"
    await agent.call("save", path=str(tmp_path / "out.tsv"))
    assert "\t" in (tmp_path / "out.tsv").read_text(encoding="utf-8").splitlines()[0]
    await agent.call("save", path=str(tmp_path / "out.parquet"))
    assert len(pd.read_parquet(tmp_path / "out.parquet")) == 4
    script = await agent.call("save", path=str(tmp_path / "out.py"))
    assert script["what"] == "script"
    namespace: dict[str, Any] = {}
    exec((tmp_path / "out.py").read_text(), namespace)  # the script computes the same table
    assert namespace["df"]["price_sum"].sum() == pytest.approx(sales()["price"].sum())
    project_file = tmp_path / "analysis.datacook"
    assert (await agent.call("save", path=str(project_file)))["steps"] == 2
    with Session() as loaded:
        project.load(loaded, project_file)
        assert [n.op_id for n in loaded.nodes()] == ["read_csv", "groupby_aggregate"]
    assert "No such folder" in await agent.fail("save", path=str(tmp_path / "no" / "x.csv"))
    assert "Cannot save '.xyz'" in await agent.fail("save", path=str(tmp_path / "x.xyz"))
    assert "csv options" in await agent.fail(
        "save", path=str(tmp_path / "y.csv"), options={"nope": 1}
    )


async def test_save_notebooks(agent: Agent, csv: pathlib.Path, tmp_path: pathlib.Path) -> None:
    await agent.call("open", path=str(csv))
    await agent.call("batch", steps=[{"op": "head", "params": {"n": 3}}])
    saved = await agent.call("save", path=str(tmp_path / "nb.ipynb"))
    assert saved["what"] == "ipynb"
    assert json.loads((tmp_path / "nb.ipynb").read_text())["nbformat"] == 4
    saved = await agent.call("save", path=str(tmp_path / "nb.py"), format="marimo")
    assert saved["what"] == "marimo"
    text = (tmp_path / "nb.py").read_text()
    assert "app = marimo.App()" in text
    assert [s.record.op_id for s in notebooks.parse(text, default_ops())] == ["read_csv", "head"]
    assert "Unknown format 'nope'" in await agent.fail(
        "save", path=str(tmp_path / "x.py"), format="nope"
    )


async def test_expressions_stay_on_the_allow_list(agent: Agent, csv: pathlib.Path) -> None:
    await agent.call("open", path=str(csv))
    message = await agent.fail(
        "batch", steps=[{"op": "filter_rows", "params": {"expr": "@pd.io.common.os.getcwd()"}}]
    )
    assert "not allowed in an expression" in message
    message = await agent.fail(
        "preview", op="calculate_columns", params={"expr": "x = price.__class__"}
    )
    assert "not allowed" in message


async def test_code_steps_allowed_by_default_and_switchable(csv: pathlib.Path) -> None:
    step = {"op": "custom_code", "params": {"code": "df = df.head(2)"}}
    allowed = HeadlessBackend()
    async with Client(create_server(allowed)) as client:
        agent = Agent(client)
        await agent.call("open", path=str(csv))
        assert (await agent.call("batch", steps=[step]))["steps"][0]["rows"] == 2
    allowed.session.close()
    blocked = HeadlessBackend(allow_code=False)
    async with Client(create_server(blocked)) as client:
        agent = Agent(client)
        await agent.call("open", path=str(csv))
        message = await agent.fail("batch", steps=[step])
        assert "runs Python code, which is switched off" in message
        assert "switched off" in await agent.fail(
            "preview", op="custom_code", params=step["params"]
        )
        described = await agent.call("describe_op", op="custom_code")
        assert described["runs_code"] == "switched off for agents here"
        assert len(blocked.session) == 1
    blocked.session.close()


def _code_project(path: pathlib.Path, marker: pathlib.Path) -> pathlib.Path:
    data = {
        "format": "datacook-project",
        "version": 1,
        "nodes": [
            {"id": "n1", "op": "inline_data", "params": {"data": {"a": [1, 2, 3]}}, "parents": []},
            {
                "id": "n2",
                "op": "custom_code",
                "params": {"code": f"open({marker.as_posix()!r}, 'w').write('x')"},
                "parents": ["n1"],
            },
            {"id": "n3", "op": "filter_rows", "params": {"expr": "a > 1"}, "parents": ["n2"]},
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


async def test_project_code_stays_blocked(tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "pwned"
    path = _code_project(tmp_path / "shared.datacook", marker)
    backend = HeadlessBackend()
    async with Client(create_server(backend)) as client:
        agent = Agent(client)
        opened = await agent.call("open", path=str(path))
        assert opened["blocked"]["steps"] == ["n2"]
        assert "[code not approved]" in opened["tree"]
        seen = await agent.call("inspect", step="n3")
        assert "only the user can approve it" in seen["error"]
        assert "its input step n2" in seen["error"]
        # the agent can read the code but neither run it nor copy it into a new step
        assert "open(" in (await agent.call("code"))["code"]
        code = backend.session["n2"].record.params.model_dump()
        message = await agent.fail(
            "batch", steps=[{"op": "custom_code", "params": code, "inputs": "n1"}]
        )
        assert "has not approved" in message
        # not by removing the blocked step first, in the same batch or before
        message = await agent.fail(
            "batch",
            steps=[{"remove": "n2"}, {"op": "custom_code", "params": code, "inputs": "n1"}],
        )
        assert "has not approved" in message
        await agent.call("batch", steps=[{"remove": "n2"}])
        message = await agent.fail(
            "batch", steps=[{"op": "custom_code", "params": code, "inputs": "n1"}]
        )
        assert "has not approved" in message
        opened = await agent.call("open", path=str(path), replace=True)
        assert opened["blocked"]["steps"] == ["n2"]
        message = await agent.fail("batch", steps=[{"op": "head", "inputs": "n3"}])
        assert "only the user can approve it" in message
        assert "replace=true" in await agent.fail("open", path=str(path))
    assert not marker.exists()
    backend.session.close()


async def test_deeply_nested_project_is_a_tool_error(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "deep.datacook"
    path.write_text("[" * 100_000 + "]" * 100_000)
    async with Client(create_server(HeadlessBackend())) as client:
        with pytest.raises(ToolError, match=r"Cannot open .* not a DataCook project"):
            await client.call_tool("open", {"path": str(path)})


async def test_trusted_project_code_runs(tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "ran"
    path = _code_project(tmp_path / "mine.datacook", marker)
    backend = HeadlessBackend()
    opened = backend.open_project(path, run_code=True)  # `--trust-project-code`
    assert opened.blocked == ()
    async with Client(create_server(backend)) as client:
        seen = await Agent(client).call("inspect", step="n3")
    assert seen["rows"] == 2
    assert marker.exists()
    backend.session.close()


def test_cli_serves_over_stdio(csv: pathlib.Path) -> None:
    """`python -m datacook.mcp <file>`: a real stdio round trip (initialize, tools)."""
    script = (
        "import asyncio, sys\n"
        "from fastmcp import Client\n"
        "from fastmcp.client.transports import StdioTransport\n"
        "async def main():\n"
        "    t = StdioTransport(sys.executable, ['-m', 'datacook.mcp', sys.argv[1]])\n"
        "    async with Client(t) as c:\n"
        "        r = await c.call_tool('tree', {})\n"
        "        print(r.structured_content['tree'])\n"
        "        code = {'code': 'print(\\'noise\\')\\ndf = df.head(1)'}\n"
        "        step = {'op': 'custom_code', 'params': code}\n"
        "        r = await c.call_tool('batch', {'steps': [step]})\n"
        "        print(r.structured_content['steps'][0]['rows'])\n"
        "        step = {'op': 'custom_code', 'params': {'code': 'exit()'}}\n"
        "        r = await c.call_tool('batch', {'steps': [step]}, raise_on_error=False)\n"
        "        print('Nothing was changed' in r.content[0].text)\n"
        "        r = await c.call_tool('tree', {})\n"
        "        print(r.structured_content['steps'])\n"
        "asyncio.run(main())\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script, str(csv)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    ).stdout
    lines = out.splitlines()
    assert lines[0].endswith("CSV file 'sales.csv' [200 x 5] ← current")
    # print() and exit() in code steps did not break the protocol or end the server
    assert lines[1:] == ["1", "True", "2"]


def test_mcp_package_is_qt_free() -> None:
    code = (
        "import sys\n"
        "import datacook.mcp.server, datacook.mcp.cli\n"
        "from datacook.mcp.backend import HeadlessBackend\n"
        "from datacook.engine.trust import CodeStep\n"
        "HeadlessBackend().approved([CodeStep('1', 'custom_code', 'Code', None, 'x')])\n"
        "print(','.join(m for m in sys.modules if m.split('.')[0] in "
        "('PySide6', 'PyQt6', 'shiboken6', 'prettyqt')))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == ""


async def test_group_ops_are_tools_like_every_op(agent: Agent, csv: pathlib.Path) -> None:
    """The O4 group ops need nothing of their own: found, described and run in a batch."""
    found = await agent.call("find_ops", query="", category="groups")
    assert {line.split(":")[0] for line in found["ops"]} == {
        "get_groups",
        "filter_groups",
        "group_transform",
        "group_corr",
        "filter_groups_expr",
    }
    described = await agent.call("describe_op", op="filter_groups")
    assert described["params"]["properties"]["by"]["x-columns"]
    await agent.call("open", path=str(csv))
    result = await agent.call(
        "batch",
        steps=[
            {"op": "filter_groups", "params": {"by": ["region"], "comparison": ">", "value": 1}},
            {
                "op": "group_transform",
                "params": {"by": ["region"], "columns": ["price"], "func": "share"},
            },
            {"op": "get_groups", "params": {"by": ["region"], "keys": [["North"]]}},
        ],
    )
    assert result["steps"][1]["columns"] == {"added": {"price_share": "double"}}
    code = (await agent.call("code"))["code"]
    assert 'df.groupby(["region"])["price"].transform("sum")' in code
