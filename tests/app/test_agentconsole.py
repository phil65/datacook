"""Agents in the Console dock: visible cells, a queue shared with the user, code switch."""

import json
import sys
from typing import TYPE_CHECKING, Any

import pandas as pd
from prettyqt.qt import QtCore
import pytest


pytest.importorskip("fastmcp")
pytest.importorskip("qtconsole")
pytest.importorskip("ipykernel")

from datacook.app.controllers import AppController
from datacook.app.docks.console import ConsoleDock
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings
from tests.app.test_agentserver import indicator, run_agent
from tests.test_mcp_console import PNG


if TYPE_CHECKING:
    from collections.abc import Iterator
    import pathlib

    from fastmcp import Client


KERNEL_TIMEOUT = 90_000
"""ms; a kernel needs 1-2 s, a loaded CI runner much longer."""


@pytest.fixture
def window(qapp, qtbot) -> Iterator[MainWindow]:
    settings = AppSettings(selection_debounce_ms=0, agent_port=0, agent_token="secret-token")
    win = MainWindow(AppController(settings=settings))
    qtbot.addWidget(win)
    win.show()
    yield win
    win.close()


async def call(client: Client, tool: str, /, **args: Any) -> dict[str, Any]:
    result = await client.call_tool(tool, args, raise_on_error=False)
    text = result.content[0].text  # ty: ignore[unresolved-attribute]
    if result.is_error:
        return {"tool_error": text}
    return json.loads(text) | {"images": len(result.content) - 1}


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the console kernel starts too slowly on Windows CI runners at times",
)
def test_agent_runs_code_in_the_console(window: MainWindow, qtbot, tmp_path: pathlib.Path) -> None:
    app = window.app
    path = tmp_path / "stores.csv"
    pd.DataFrame({"store": [1, 2, 3], "opened": [1999, 2005, 2021]}).to_csv(path, index=False)
    server = indicator(window).server
    server.start()
    console = window.widgets["console"]
    assert isinstance(console, ConsoleDock)
    assert console.view is None  # not started yet

    async def first(client: Client) -> list[dict[str, Any]]:
        opened = await call(client, "open", path=str(path))
        return [
            opened,
            await call(client, "console_send"),
            await call(client, "console_run", code="print('hello'); df.opened.max()"),
            await call(
                client,
                "console_run",
                code=(
                    "from IPython.display import Image, display\nimport base64\n"
                    f"display(Image(data=base64.b64decode('{PNG}')))"
                ),
            ),
        ]

    opened, sent, ran, image = run_agent(qtbot, server, first, KERNEL_TIMEOUT)
    assert sent["sent"] == opened["id"]
    assert ran["stdout"] == "hello\n"
    assert ran["result"] == "2021"
    assert image["images"] == 1
    view = console.view
    assert view is not None
    assert window.docks["console"].isVisible()  # started and raised on first use
    text = view._control.toPlainText()
    assert "# agent: df = CSV file (3 rows, 2 columns)" in text
    assert "In [1]: # agent\n   ...: print('hello'); df.opened.max()\nhello\nOut[1]: 2021" in text
    assert "hello" in text
    assert console.sent_node == opened["id"]  # "Add as step" starts from it

    # the user's half-typed input comes back after an agent cell
    view.input_buffer = "x = 4"

    async def second(client: Client) -> dict[str, Any]:
        return await call(client, "console_run", code="y = 1")

    assert run_agent(qtbot, server, second, KERNEL_TIMEOUT)["status"] == "ok"
    # back once the prompt after the agent cell is there (a moment later on a slow runner)
    qtbot.waitUntil(lambda: view.input_buffer == "x = 4", timeout=10_000)
    view.input_buffer = ""

    # an agent cell waits for the user's running cell
    view.execute("import time; time.sleep(1.5); user_done = 1")

    async def queued(client: Client) -> list[dict[str, Any]]:
        return [
            await call(client, "console_run", code="print(user_done)"),
            await call(client, "console_run", code="while True: time.sleep(0.05)", timeout=1),
            await call(client, "console_vars"),
        ]

    after_user, stuck, variables = run_agent(qtbot, server, queued, KERNEL_TIMEOUT)
    assert after_user["stdout"] == "1\n"
    assert stuck["timed_out"] == "interrupted after the timeout"
    assert stuck["error"].startswith("KeyboardInterrupt")
    assert "df: DataFrame shape (3, 2)" in variables["variables"]
    assert "user_done: int = 1" in variables["variables"]

    # switched off while an agent cell waits behind the user's: it does not run
    view.execute("time.sleep(1.5)")
    QtCore.QTimer.singleShot(300, lambda: app.state.update_settings(agent_code=False))

    async def dropped(client: Client) -> dict[str, Any]:
        return await call(client, "console_run", code="ran_anyway = 1")

    late = run_agent(qtbot, server, dropped, KERNEL_TIMEOUT)
    assert late["status"] == "aborted"
    assert "switched off" in late["error"]
    assert "ran_anyway" not in view._control.toPlainText()

    # "Agents may run code" off: no console either

    async def refused(client: Client) -> dict[str, Any]:
        return await call(client, "console_run", code="1")

    assert "switched off" in run_agent(qtbot, server, refused)["tool_error"]
    server.stop()
