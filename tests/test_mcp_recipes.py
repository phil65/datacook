"""The MCP recipe tools (headless): library, save, apply, import recipes, code approval."""

import json
from typing import TYPE_CHECKING

import pandas as pd
import pytest


pytest.importorskip("fastmcp")

from fastmcp import Client

from datacook.app import settings as settings_mod
from datacook.app.settings import AppSettings
from datacook.engine import recipes, trust
from datacook.engine.ops import default_ops
from datacook.mcp.backend import HeadlessBackend
from datacook.mcp.server import create_server
from tests.test_mcp import Agent, sales


if TYPE_CHECKING:
    import pathlib


@pytest.fixture
def library(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "recipes"


@pytest.fixture
def settings(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The app's settings file (approved code) in tmp_path, empty."""
    path = tmp_path / "settings.json"
    monkeypatch.setattr(settings_mod, "default_path", lambda: path)
    return path


@pytest.fixture
async def backend(library: pathlib.Path, settings: pathlib.Path):
    backend = HeadlessBackend(recipe_folder=library)
    yield backend
    backend.session.close()


@pytest.fixture
async def agent(backend: HeadlessBackend):
    async with Client(create_server(backend)) as client:
        yield Agent(client)


@pytest.fixture
def files(tmp_path: pathlib.Path) -> list[pathlib.Path]:
    paths = []
    for name, rows in (("jan.csv", 40), ("feb.csv", 30), ("mar.csv", 20)):
        path = tmp_path / name
        sales(rows).to_csv(path, index=False)
        paths.append(path)
    return paths


async def test_save_list_describe_and_apply(
    agent: Agent, backend: HeadlessBackend, files: list[pathlib.Path]
) -> None:
    jan = (await agent.call("open", path=str(files[0])))["id"]
    built = await agent.call(
        "batch",
        steps=[
            {"op": "filter_rows", "params": {"expr": "quantity > 0"}, "name": "Sold"},
            {
                "op": "groupby_aggregate",
                "params": {"by": ["region"], "aggregations": [{"column": "price", "func": "sum"}]},
            },
        ],
    )
    last = built["steps"][-1]["id"]
    saved = await agent.call(
        "save_recipe", name="Revenue by region", step=last, after=jan, description="per region"
    )
    assert saved["steps"] == 2
    assert saved["applies_to"] == "step"
    assert saved["required_columns"] == ["quantity", "region", "price"]
    assert saved["code"] == "none"
    listed = await agent.call("recipes")
    assert listed["recipes"] == [
        {
            "name": "Revenue by region",
            "steps": 2,
            "applies_to": "step",
            "required_columns": ["quantity", "region", "price"],
            "code": "none",
            "description": "per region",
        }
    ]
    described = await agent.call("recipes", name="revenue by region")
    assert [s["op"] for s in described["steps"]] == ["filter_rows", "groupby_aggregate"]
    assert described["steps"][0]["params"] == {"expr": "quantity > 0"}
    assert described["steps"][0]["inputs"] == ["input"]
    assert described["steps"][1]["inputs"] == [1]
    assert described["steps"][0]["name"] == "Sold"

    feb = (await agent.call("open", path=str(files[1])))["id"]
    mar = (await agent.call("open", path=str(files[2])))["id"]
    before = len(backend.session)
    applied = await agent.call("apply_recipe", recipe="Revenue by region", steps=[feb, mar])
    assert [a["to"] for a in applied["applied"]] == [f"step {feb}", f"step {mar}"]
    assert applied["applied"][0]["result"]["rows"] == 4  # four regions
    assert len(backend.session) == before + 4
    leaf = applied["applied"][-1]["steps"][-1]
    assert applied["current"] == leaf
    assert backend.session[leaf].parents[0] == applied["applied"][-1]["steps"][0]
    assert "Did you mean: Revenue by region" in await agent.fail(
        "apply_recipe", recipe="Revenue by regon"
    )


async def test_missing_columns_change_nothing(
    agent: Agent, backend: HeadlessBackend, tmp_path: pathlib.Path, files: list[pathlib.Path]
) -> None:
    jan = (await agent.call("open", path=str(files[0])))["id"]
    step = await agent.call(
        "batch",
        steps=[{"op": "select_columns", "params": {"columns": ["region", "price", "product"]}}],
    )
    await agent.call("save_recipe", name="Pick", step=step["steps"][0]["id"], following=True)
    other = tmp_path / "other.csv"
    pd.DataFrame({"region": ["a"], "cost": [1]}).to_csv(other, index=False)
    bad = (await agent.call("open", path=str(other)))["id"]
    before = len(backend.session)
    message = await agent.fail("apply_recipe", recipe="Pick", steps=[jan, bad])
    assert "needs the columns region, price, product" in message
    assert f"step {bad}" in message
    assert "has no column price, product" in message
    assert "it has: region, cost" in message
    assert f"step {jan}" not in message  # it has them
    assert "Nothing was changed" in message
    assert len(backend.session) == before
    # a filter expression's columns are checked upfront too (#129)
    positive = await agent.call(
        "batch", steps=[{"op": "filter_rows", "params": {"expr": "cost > 0"}, "inputs": bad}]
    )
    await agent.call(
        "save_recipe", name="Positive", step=positive["steps"][0]["id"], following=True
    )
    before = len(backend.session)
    message = await agent.fail("apply_recipe", recipe="Positive", steps=jan)
    assert "needs the columns cost" in message
    assert "Nothing was changed" in message
    assert len(backend.session) == before
    # a step that fails on a table that DOES have the columns: all or nothing as well
    numeric_region = tmp_path / "numeric_region.csv"
    pd.DataFrame({"region": [1, 2]}).to_csv(numeric_region, index=False)
    num = (await agent.call("open", path=str(numeric_region)))["id"]
    type_mismatch = await agent.call(
        "batch", steps=[{"op": "filter_rows", "params": {"expr": "region > 0"}, "inputs": num}]
    )
    await agent.call(
        "save_recipe", name="NumRegion", step=type_mismatch["steps"][0]["id"], following=True
    )
    before = len(backend.session)
    message = await agent.fail("apply_recipe", recipe="NumRegion", steps=jan)
    assert message.startswith(f"Recipe step 1 (filter_rows) on step {jan} failed")
    assert "Nothing was changed" in message
    assert len(backend.session) == before
    assert "applies to steps, not files" in await agent.fail(
        "apply_recipe", recipe="Positive", files=[str(other)]
    )


async def test_import_recipe_runs_on_files(
    agent: Agent, backend: HeadlessBackend, files: list[pathlib.Path]
) -> None:
    await agent.call("open", path=str(files[0]))
    step = await agent.call("batch", steps=[{"op": "head", "params": {"n": 5}}])
    saved = await agent.call("save_recipe", name="First five", step=step["steps"][0]["id"])
    assert saved["applies_to"].startswith("import")
    assert "required_columns" not in saved
    before = len(backend.session)
    applied = await agent.call(
        "apply_recipe", recipe="First five", files=[str(f) for f in files[1:]]
    )
    assert [a["to"] for a in applied["applied"]] == ["file feb.csv", "file mar.csv"]
    assert all(a["result"]["rows"] == 5 for a in applied["applied"])
    reader = backend.session[applied["applied"][0]["steps"][0]]
    assert reader.parents == ()
    assert reader.record.params.path.endswith("feb.csv")
    assert len(backend.session) == before + 4
    message = await agent.fail(
        "apply_recipe", recipe="First five", files=[str(files[1]), "/no/such.csv"]
    )
    assert "No such file" in message
    assert len(backend.session) == before + 4
    assert "import recipe" in await agent.fail("apply_recipe", recipe="First five", steps=reader.id)
    assert "Empty steps / files" in await agent.fail("apply_recipe", recipe="First five", files=[])
    assert len(backend.session) == before + 4


async def test_save_recipe_names(agent: Agent, files: list[pathlib.Path]) -> None:
    opened = await agent.call("open", path=str(files[0]))
    step = (await agent.call("batch", steps=[{"op": "head"}]))["steps"][0]["id"]
    first = await agent.call("save_recipe", name="Head", step=step, following=True)
    message = await agent.fail("save_recipe", name="head", step=step, following=True)
    assert "replace=true" in message
    again = await agent.call("save_recipe", name="Head", step=step, following=True, replace=True)
    assert again["file"] == first["file"]
    assert len((await agent.call("recipes"))["recipes"]) == 1
    assert "following" in await agent.fail(
        "save_recipe", name="X", step=step, following=True, after=opened["id"]
    )
    assert "a name" in await agent.fail("save_recipe", name="  ", step=step)


def _code_recipe(library: pathlib.Path, marker: pathlib.Path) -> recipes.Recipe:
    registry = default_ops()
    code = registry["custom_code"].record(code=f"open({marker.as_posix()!r}, 'w').write('x')")
    recipe = recipes.Recipe(
        "Shared",
        (recipes.RecipeStep(code), recipes.RecipeStep(registry["head"].record(n=1), (0,))),
    )
    library.mkdir(parents=True, exist_ok=True)
    recipe.save(library / f"shared{recipes.SUFFIX}")
    return recipe


async def test_recipe_code_needs_the_users_approval(
    agent: Agent,
    backend: HeadlessBackend,
    library: pathlib.Path,
    settings: pathlib.Path,
    tmp_path: pathlib.Path,
    files: list[pathlib.Path],
) -> None:
    marker = tmp_path / "pwned"
    recipe = _code_recipe(library, marker)
    target = (await agent.call("open", path=str(files[0])))["id"]
    listed = (await agent.call("recipes"))["recipes"][0]
    assert listed["code"].startswith("not approved by the user")
    described = await agent.call("recipes", name="Shared")
    assert described["code_steps"][0]["step"] == 1
    assert "open(" in described["code_steps"][0]["code"]
    before = len(backend.session)
    message = await agent.fail("apply_recipe", recipe="Shared", steps=target)
    assert "the user has not approved" in message
    assert "1 (custom_code)" in message
    assert len(backend.session) == before
    assert not marker.exists()
    # approved in the app (its settings file): the agent may run it
    steps = trust.recipe_code_steps(recipe, default_ops())
    AppSettings(trusted_code=(trust.fingerprint(steps),)).save(settings)
    assert (await agent.call("recipes"))["recipes"][0]["code"] == "approved by the user"
    applied = await agent.call("apply_recipe", recipe="Shared", steps=target)
    assert applied["applied"][0]["result"]["rows"] == 1
    assert marker.exists()


async def test_no_code_blocks_recipes_with_code(
    library: pathlib.Path, settings: pathlib.Path, tmp_path: pathlib.Path, files: list[pathlib.Path]
) -> None:
    marker = tmp_path / "ran"
    recipe = _code_recipe(library, marker)
    steps = trust.recipe_code_steps(recipe, default_ops())
    AppSettings(trusted_code=(trust.fingerprint(steps),)).save(settings)  # even approved
    backend = HeadlessBackend(allow_code=False, recipe_folder=library)
    async with Client(create_server(backend)) as client:
        agent = Agent(client)
        target = (await agent.call("open", path=str(files[0])))["id"]
        listed = (await agent.call("recipes"))["recipes"][0]
        assert listed["code"] == "has code steps: switched off for agents here"
        message = await agent.fail("apply_recipe", recipe="Shared", steps=target)
        assert "switched off for agents" in message
    assert not marker.exists()
    backend.session.close()


async def test_agent_code_in_a_recipe_is_not_approved(
    agent: Agent, files: list[pathlib.Path], settings: pathlib.Path
) -> None:
    """The agent may write code steps, but a recipe of them needs the user's approval."""
    await agent.call("open", path=str(files[0]))
    step = await agent.call(
        "batch", steps=[{"op": "custom_code", "params": {"code": "df = df.head(3)"}}]
    )
    saved = await agent.call(
        "save_recipe", name="Mine", step=step["steps"][0]["id"], following=True
    )
    assert "approval in the app" in saved["note"]
    assert not settings.exists() or not json.loads(settings.read_text())["trusted_code"]
    assert "has not approved" in await agent.fail("apply_recipe", recipe="Mine")


async def test_broken_recipe_file(agent: Agent, library: pathlib.Path) -> None:
    library.mkdir(parents=True)
    (library / f"broken{recipes.SUFFIX}").write_text("{nope", encoding="utf-8")
    listed = await agent.call("recipes")
    assert listed["recipes"][0]["file"] == f"broken{recipes.SUFFIX}"
    assert "Not a DataCook recipe" in listed["recipes"][0]["error"]
    assert "cannot be read" in await agent.fail("recipes", name="broken")
    assert listed["folder"] == str(library)


async def test_empty_library(agent: Agent) -> None:
    listed = await agent.call("recipes")
    assert listed["recipes"] == []
    assert "save_recipe" in listed["hint"]
