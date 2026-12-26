"""The MCP plot tools (headless): kinds, saved plots on steps, plots as PNG images."""

import base64
import json
import struct
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest


pytest.importorskip("fastmcp")

from fastmcp import Client
from mcp.types import ImageContent, TextContent

from datacook.engine import project
from datacook.mcp.backend import HeadlessBackend
from datacook.mcp.server import create_server
from tests.test_mcp import Agent, sales


if TYPE_CHECKING:
    import pathlib


PNG = b"\x89PNG\r\n\x1a\n"


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == PNG
    width, height = struct.unpack(">II", data[16:24])  # IHDR
    return width, height


@pytest.fixture
async def backend():
    backend = HeadlessBackend()
    yield backend
    backend.session.close()


@pytest.fixture
async def client(backend: HeadlessBackend):
    async with Client(create_server(backend)) as client:
        yield client


@pytest.fixture
def agent(client: Client) -> Agent:
    return Agent(client)


@pytest.fixture
async def step(agent: Agent, tmp_path: pathlib.Path) -> str:
    path = tmp_path / "sales.parquet"
    frame = sales()
    frame["day"] = pd.date_range("2026-01-01", periods=len(frame), freq="D")
    frame.to_parquet(path)
    return (await agent.call("open", path=str(path)))["id"]


async def render(client: Client, **args: Any) -> tuple[dict[str, Any], bytes]:
    result = await client.call_tool("render_plot", args)
    text, image = result.content
    assert isinstance(text, TextContent)
    assert isinstance(image, ImageContent)
    assert image.mimeType == "image/png"
    assert result.structured_content == json.loads(text.text)
    return result.structured_content, base64.b64decode(image.data)


async def test_plot_kinds(agent: Agent) -> None:
    listed = await agent.call("plot_kinds")
    ids = [line.split(":")[0] for line in listed["kinds"]]
    assert ids == ["bar", "box", "heatmap", "histogram", "line", "scatter"]
    assert listed["kinds"][3].startswith("histogram: Histogram")
    assert "column*" in listed["kinds"][3]
    line = await agent.call("plot_kinds", kind="line")
    params = line["params"]
    assert params["required"] == ["y"]
    assert params["properties"]["y"]["x-columns"] == "a list of column names of the step's table"
    assert params["properties"]["x"]["x-columns"] == "a column name of the step's table"
    text = json.dumps(params)
    assert '"widget"' not in text
    assert '"title"' not in text
    assert "Did you mean: histogram" in await agent.fail("plot_kinds", kind="histogramm")


async def test_save_change_remove(
    agent: Agent, backend: HeadlessBackend, step: str, tmp_path: pathlib.Path
) -> None:
    saved = await agent.call("save_plot", step=step, kind="histogram", params={"column": "price"})
    assert saved["index"] == 0
    assert saved["params"] == {"column": "price"}
    assert saved["rows"] == 200
    assert saved["plots"] == ['0: histogram {"column": "price"}']
    second = await agent.call("save_plot", kind="bar", params={"x": "region"})  # current step
    assert second["index"] == 1
    assert backend.session[step].plots[1].plot_id == "bar"
    seen = await agent.call("inspect", step=step, rows=0)
    assert seen["plots"] == ['0: histogram {"column": "price"}', '1: bar {"x": "region"}']
    assert "[2 plots]" in (await agent.call("tree"))["tree"]
    # change: only the changed params (same kind)
    changed = await agent.call("save_plot", step=step, index=0, params={"bins": 10})
    assert changed["plots"][0] == '0: histogram {"column": "price", "bins": 10}'
    # in the project file
    path = tmp_path / "p.datacook"
    await agent.call("save", path=str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    node = next(n for n in data["nodes"] if n["id"] == step)
    assert [p["plot"] for p in node["plots"]] == ["histogram", "bar"]
    removed = await agent.call("remove_plot", step=step, index=0)
    assert removed["plots"] == ['0: bar {"x": "region"}']
    assert len(backend.session[step].plots) == 1
    assert "has no plot 3: its plots are 0 to 0" in await agent.fail(
        "remove_plot", step=step, index=3
    )


async def test_save_plot_checks_first(agent: Agent, backend: HeadlessBackend, step: str) -> None:
    message = await agent.fail("save_plot", kind="histogram", params={"column": "cost"})
    assert "has no column ['cost']" in message
    assert "it has: order, region" in message
    message = await agent.fail("save_plot", kind="histogram", params={"colum": "price"})
    assert "histogram params:" in message
    assert "plot_kinds('histogram')" in message
    assert "Which plot?" in await agent.fail("save_plot", params={"column": "price"})
    assert "Unknown plot kind" in await agent.fail("save_plot", kind="pie")
    assert "no saved plots" in await agent.fail("save_plot", index=0, params={"bins": 5})
    assert backend.session[step].plots == ()


async def test_render_saved_and_unsaved(client: Client, agent: Agent, step: str) -> None:
    await agent.call("save_plot", kind="box", params={"column": "price", "by": "region"})
    info, image = await render(client, step=step)
    assert info["plot"] == "saved plot 0"
    assert info["kind"] == "box"
    assert info["rows"] == 200
    assert info["x"]["label"] == "region"
    assert info["image"] == "PNG, 800 x 500 pixels"
    assert png_size(image) == (800, 500)
    info, image = await render(
        client, kind="line", params={"x": "day", "y": ["price"]}, width=1200, height=300
    )
    assert info["plot"] == "unsaved"
    assert png_size(image) == (1200, 300)
    assert info["x"]["range"][0].startswith("2026-01-01T")  # a time axis: ISO times
    assert len(image) < 500_000
    message = await agent.fail("render_plot", width=5000)
    assert "less than or equal to 1200" in message


async def test_range_of_a_time_y_axis_is_in_iso_times(client: Client, step: str) -> None:
    params = {"x": "day", "y": "day"}
    info, _image = await render(client, step=step, kind="scatter", params=params)
    assert info["y"]["range"][0].startswith("2026-01-01T")


async def test_render_errors(agent: Agent, backend: HeadlessBackend, step: str) -> None:
    assert "has no saved plots" in await agent.fail("render_plot", step=step)
    assert "not both" in await agent.fail(
        "render_plot", index=0, kind="histogram", params={"column": "price"}
    )
    assert "has no column ['nope']" in await agent.fail(
        "render_plot", kind="histogram", params={"column": "nope"}
    )
    backend.can_render_plots = lambda: False  # ty: ignore[invalid-assignment]
    message = await agent.fail("render_plot", kind="histogram", params={"column": "price"})
    assert "extra 'plots'" in message


async def test_render_large_scatter_is_bounded(
    client: Client, agent: Agent, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "big.parquet"
    rows = 300_000
    pd.DataFrame({"a": range(rows), "b": [i % 977 for i in range(rows)]}).to_parquet(path)
    await agent.call("open", path=str(path))
    info, image = await render(client, kind="scatter", params={"x": "a", "y": "b"})
    assert info["rows"] == rows
    assert "points per pixel" in info["note"]  # a density image, not every point
    assert png_size(image) == (800, 500)


async def test_plots_in_a_project_survive_open(tmp_path: pathlib.Path) -> None:
    from datacook.engine import Session
    from datacook.engine.ops import default_ops
    from datacook.engine.plots import default_plots

    with Session() as session:
        reader = session.add(default_ops()["inline_data"].record(data={"a": [1.0, 2.0, 2.5]}))
        session.update(reader.id, plots=[default_plots()["histogram"].record(column="a")])
        path = tmp_path / "p.datacook"
        project.save(session, path)
    backend = HeadlessBackend()
    backend.open_project(path)
    async with Client(create_server(backend)) as client:
        info, image = await render(client)
    assert info["kind"] == "histogram"
    assert png_size(image) == (800, 500)
    backend.session.close()


async def test_time_axis_before_1970(client: Client, agent: Agent, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "old.parquet"
    days = pd.date_range("1950-01-01", periods=50, freq="365D")
    pd.DataFrame({"day": days, "v": range(50)}).to_parquet(path)
    await agent.call("open", path=str(path))
    info, _image = await render(client, kind="line", params={"x": "day", "y": ["v"]})
    assert info["x"]["range"][0].startswith("1950-01-01")


async def test_plot_changed_meanwhile(backend: HeadlessBackend, step: str) -> None:
    from fastmcp.exceptions import ToolError

    from datacook.engine.plots import default_plots
    from datacook.mcp.plottools import PlotTools
    from datacook.mcp.tools import Tools

    kinds = default_plots()
    first = kinds["histogram"].record(column="price")
    bar = kinds["bar"].record(x="region")
    backend.session.update(step, plots=[first, bar])
    plots = PlotTools(Tools(backend))
    with pytest.raises(ToolError, match="changed meanwhile"):
        plots._current_plots(step, 0, bar)
    assert plots._current_plots(step, 0, first)[0] == first
