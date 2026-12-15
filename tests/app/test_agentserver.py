"""WP6.2: "Serve to agents": the open session over streamable HTTP, changes live + undoable."""

import asyncio
import threading
from typing import TYPE_CHECKING, Any
import urllib.error
import urllib.request

import pandas as pd
import pytest


pytest.importorskip("fastmcp")

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from datacook.app.agentserver import AgentDialog, AgentIndicator, AgentServer
from datacook.app.controllers import AppController
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator
    import pathlib


TIMEOUT = 20_000


@pytest.fixture
def window(qapp, qtbot) -> Iterator[MainWindow]:
    settings = AppSettings(selection_debounce_ms=0, agent_port=0, agent_token="secret-token")
    app = AppController(settings=settings)
    win = MainWindow(app)
    qtbot.addWidget(win)
    win.show()
    yield win
    win.close()


def indicator(window: MainWindow) -> AgentIndicator:
    widget = window.widgets["agents"]
    assert isinstance(widget, AgentIndicator)
    return widget


def run_agent[T](
    qtbot: Any,
    server: AgentServer,
    fn: Callable[[Client], Coroutine[Any, Any, T]],
    timeout: int = TIMEOUT,
) -> T:
    """Run `fn(client)` on a thread of its own while the GUI thread keeps its event loop."""
    result: dict[str, Any] = {}

    async def main() -> None:
        headers = {"Authorization": f"Bearer {server.token}"}
        async with Client(StreamableHttpTransport(server.url, headers=headers)) as client:
            result["value"] = await fn(client)

    def target() -> None:
        try:
            asyncio.run(main())
        except BaseException as e:  # noqa: BLE001
            result["error"] = e

    thread = threading.Thread(target=target)
    thread.start()
    qtbot.waitUntil(lambda: not thread.is_alive(), timeout=timeout)
    if "error" in result:
        raise result["error"]
    return result["value"]


def test_serve_to_agents(window: MainWindow, qtbot, tmp_path: pathlib.Path) -> None:
    app = window.app
    path = tmp_path / "stores.csv"
    pd.DataFrame({"store": [1, 2, 3, 4], "opened": [1999, 2005, 2010, 2021]}).to_csv(
        path, index=False
    )
    action = window.findChild(type(window.menu("file").actions()[0]), "action-serve-agents")
    assert action is not None
    status = indicator(window)
    assert not status.isVisible()
    action.trigger()  # starts and shows how to connect
    server = status.server
    assert server.running
    assert status.isVisible()
    assert str(server.port) in status.text()
    dialog = status.dialog
    assert isinstance(dialog, AgentDialog)
    assert server.url in dialog.status.text()
    assert "claude mcp add --transport http datacook" in dialog.claude.text.toPlainText()
    assert "Bearer secret-token" in dialog.json.text.toPlainText()

    async def build(client: Client) -> dict:
        opened = await client.call_tool("open", {"path": str(path)})
        added = await client.call_tool(
            "batch", {"steps": [{"op": "filter_rows", "params": {"expr": "opened > 2000"}}]}
        )
        tree = await client.call_tool("tree", {})
        return {
            "opened": opened.structured_content,
            "added": added.structured_content,
            "tree": tree.structured_content,
        }

    done = run_agent(qtbot, server, build)
    reader = done["opened"]["id"]
    step = done["added"]["steps"][0]["id"]
    assert done["added"]["steps"][0]["rows"] == 3
    # live in the Steps tree; the app follows the agent (the user looked at its input)
    tree_model = window.widgets["nodetree"].model  # ty: ignore[unresolved-attribute]
    qtbot.waitUntil(lambda: tree_model.index_of(step).isValid(), timeout=TIMEOUT)
    assert app.state.current == step
    assert f"{step} Filter rows" in done["tree"]["tree"]
    assert done["tree"]["selected"] == step
    assert app.commands.undo_stack.undoText() == "Agent: Filter rows"
    assert server.last_change == "Agent: Filter rows"
    # the user undoes the agent's step
    app.commands.undo()
    assert step not in app.session
    assert reader in app.session

    # the agent sees the user's selection and adds after it
    app.state.current = reader
    app.state.column = "store"

    async def look(client: Client) -> dict:
        seen = await client.call_tool("inspect", {"rows": 1})
        added = await client.call_tool("batch", {"steps": [{"op": "head", "params": {"n": 2}}]})
        return {"seen": seen.structured_content, "added": added.structured_content}

    looked = run_agent(qtbot, server, look)
    assert looked["seen"]["id"] == reader
    assert looked["seen"]["selected_by_user"] is True
    assert looked["seen"]["selected_column"] == "store"
    head = looked["added"]["steps"][0]["id"]
    assert app.session[head].parents == (reader,)

    # projects stay the user's business; code steps can be switched off
    app.state.update_settings(agent_code=False)

    async def refused(client: Client) -> list[str]:
        texts = []
        for name, args in (
            ("open", {"path": str(tmp_path / "x.datacook"), "replace": True}),
            ("batch", {"steps": [{"op": "custom_code", "params": {"code": "df = df"}}]}),
        ):
            (tmp_path / "x.datacook").write_text("{}")
            result = await client.call_tool(name, args, raise_on_error=False)
            texts.append(result.content[0].text)  # ty: ignore[unresolved-attribute]
        return texts

    project_text, code_text = run_agent(qtbot, server, refused)
    assert "opened by the user in the app" in project_text
    assert "switched off" in code_text

    # without the token nothing gets through
    request = urllib.request.Request(server.url, data=b"{}", method="POST")
    with pytest.raises(urllib.error.HTTPError) as refused_info:
        urllib.request.urlopen(request, timeout=10)
    assert refused_info.value.code == 401

    dialog.toggle.click()  # Stop serving
    assert not server.running
    assert not status.isVisible()


def test_stops_with_the_app(qapp, qtbot) -> None:
    app = AppController(settings=AppSettings(agent_port=0))
    win = MainWindow(app)
    qtbot.addWidget(win)
    server = indicator(win).server
    server.start()
    assert server.running
    win.close()
    assert not server.running
