"""Recipe and plot tools in the app: live in the docks, one undo step, images by pyqtgraph."""

import base64
from typing import TYPE_CHECKING

import pandas as pd
import pytest


pytest.importorskip("fastmcp")
pytest.importorskip("pyqtgraph")

from datacook.app.agentserver import AgentIndicator
from datacook.app.controllers import AppController
from datacook.app.docks.plots import PlotDock
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings
from tests.app.test_agentserver import TIMEOUT, run_agent
from tests.test_mcp_plots import png_size


if TYPE_CHECKING:
    from collections.abc import Iterator
    import pathlib

    from fastmcp import Client


@pytest.fixture
def window(qapp, qtbot, tmp_path: pathlib.Path) -> Iterator[MainWindow]:
    settings = AppSettings(
        selection_debounce_ms=0,
        agent_port=0,
        agent_token="secret-token",
        recipe_folder=str(tmp_path / "recipes"),
    )
    app = AppController(settings=settings)
    win = MainWindow(app)
    qtbot.addWidget(win)
    win.show()
    yield win
    win.close()


def test_agent_plots_and_recipes_in_the_app(
    window: MainWindow, qtbot, tmp_path: pathlib.Path
) -> None:
    app = window.app
    path = tmp_path / "stores.csv"
    pd.DataFrame({
        "store": [1, 2, 3, 4, 5, 6],
        "region": ["n", "s", "n", "s", "e", "n"],
        "sales": [10.0, 25.5, 7.0, 31.0, 12.5, 18.0],
    }).to_csv(path, index=False)
    indicator = window.widgets["agents"]
    assert isinstance(indicator, AgentIndicator)
    server = indicator.server
    server.start()

    async def build(client: Client) -> dict:
        opened = await client.call_tool("open", {"path": str(path)})
        added = await client.call_tool(
            "batch", {"steps": [{"op": "filter_rows", "params": {"expr": "sales > 8"}}]}
        )
        step = added.structured_content["steps"][0]["id"]
        plot = await client.call_tool(
            "save_plot", {"step": step, "kind": "bar", "params": {"x": "region"}}
        )
        image = await client.call_tool("render_plot", {"step": step, "width": 640, "height": 400})
        saved = await client.call_tool(
            "save_recipe", {"name": "Big stores", "step": step, "following": True}
        )
        return {
            "reader": opened.structured_content["id"],
            "step": step,
            "plot": plot.structured_content,
            "image": image,
            "saved": saved.structured_content,
        }

    done = run_agent(qtbot, server, build)
    step = done["step"]
    # the plot is saved on the step, shown in the Plot dock (the user's current step)
    assert app.state.current == step
    assert done["plot"]["index"] == 0
    assert len(app.session[step].plots) == 1
    dock = window.widgets["plots"]
    assert isinstance(dock, PlotDock)
    assert dock.saved_index == 0
    assert dock.record == app.session[step].plots[0]
    assert app.commands.undo_stack.undoText() == "Agent: Save plot"
    # the image comes from the dock's renderer (pyqtgraph), at the size asked for
    _text, image = done["image"].content
    data = base64.b64decode(image.data)
    assert png_size(data) == (640, 400)
    (tmp_path / "app-plot.png").write_bytes(data)
    # the recipe is in the Recipes dock's list
    recipes = window.widgets["recipes"]
    qtbot.waitUntil(
        lambda: "Big stores" in recipes.names(),  # ty: ignore[unresolved-attribute]
        timeout=TIMEOUT,
    )
    assert done["saved"]["steps"] == 1

    # applying it: one undo step for every added step
    async def apply(client: Client) -> dict:
        result = await client.call_tool(
            "apply_recipe", {"recipe": "Big stores", "steps": done["reader"]}
        )
        return result.structured_content

    applied = run_agent(qtbot, server, apply)
    new = applied["applied"][0]["steps"]
    assert all(nid in app.session for nid in new)
    assert app.commands.undo_stack.undoText() == "Agent: Apply recipe Big stores"
    app.commands.undo()
    assert not any(nid in app.session for nid in new)
    app.commands.undo()  # the plot
    assert app.session[step].plots == ()
    server.stop()
