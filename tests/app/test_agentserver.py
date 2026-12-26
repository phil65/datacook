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
from fastmcp.exceptions import ToolError

from datacook.app.agentserver import AgentDialog, AgentIndicator, AgentServer, AppBackend
from datacook.app.controllers import AppController
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings
from datacook.engine.ops import rows, sources
from datacook.mcp.tools import AddSpec, Tools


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


def test_agent_server_starts_without_console_streams(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#140: GUI launches without stdout/stderr (pythonw.exe) still start uvicorn cleanly."""
    import sys

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    server = indicator(window).server
    server.start()
    try:
        assert server.running
    finally:
        server.stop()


def test_agent_save_to_other_project_path_keeps_open_project_and_dirty_state(
    window: MainWindow, qtbot, tmp_path: pathlib.Path
) -> None:
    """#144 & #152: agent save writes a copy without switching the open project."""
    from datacook.engine import Session, project as project_files
    from datacook.engine.ops import rows, sources

    app = window.app
    mine = tmp_path / "mine.datacook"
    agent_copy = tmp_path / "agent.datacook"
    root = app.commands.add_node(sources.InlineData.record(data={"a": [3, 1, 2]}))
    app.state.current = root
    assert window.project.save_as(mine)
    app.commands.add_node(rows.SortRows.record(by=["a"]), [root])  # unsaved work
    assert window.project.dirty

    server = indicator(window).server
    server.start()
    try:

        async def work(client: Client) -> dict:
            tools = {t.name: t.annotations for t in await client.list_tools()}
            saved = await client.call_tool("save", {"path": str(agent_copy)})
            return {"save_ann": tools["save"], "saved": saved.structured_content}

        out = run_agent(qtbot, server, work)
        # #152: save is declared destructive
        assert out["save_ann"].destructive_hint is True
        # #144: open project path, dirty state, and recent files are untouched
        assert window.project.path == mine
        assert window.project.dirty is True
        assert str(agent_copy) not in app.state.settings.recent_files
        assert agent_copy.exists()
        with Session() as s:
            project_files.load(s, agent_copy)
            assert len(s) == 2
        with Session() as s:
            project_files.load(s, mine)
            assert len(s) == 1
    finally:
        server.stop()


def test_batch_stays_with_its_undo_step_if_the_app_fails_after_it(
    window: MainWindow, qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The steps and the entry of the undo history belong together."""
    from datacook.app.agentserver import AppBackend

    def fail(_self: AppBackend, _node_id: str) -> None:
        raise ValueError("a dock failed")

    monkeypatch.setattr(AppBackend, "follow", fail)
    app = window.app
    server = indicator(window).server
    server.start()
    try:

        async def work(client: Client) -> bool:
            steps = [{"op": "inline_data", "params": {"data": {"a": [1, 2]}}, "name": "raw"}]
            result = await client.call_tool("batch", {"steps": steps}, raise_on_error=False)
            return result.is_error

        assert run_agent(qtbot, server, work)
        qtbot.wait(50)
        assert app.commands.undo_stack.count() == 1
        assert [n.name for n in app.session.nodes()] == ["raw"]
        app.commands.undo_stack.undo()
        assert list(app.session.nodes()) == []
    finally:
        server.stop()


@pytest.mark.parametrize("phase", ["adding", "computing", "committing"])
def test_batch_timeout_never_leaves_duplicate_or_non_undoable_steps(
    window: MainWindow, qtbot, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """#153: busy GUI during add/compute/commit never duplicates steps or skips undo history."""
    import time

    from datacook.app import agentserver
    from datacook.engine.edits import AddStep
    from datacook.mcp.tools import Tools

    monkeypatch.setattr(agentserver, "CALL_TIMEOUT", 0.3)
    app = window.app
    server = indicator(window).server
    server.start()
    steps = [{"op": "inline_data", "params": {"data": {"a": [1, 2]}}, "name": "raw"}]

    def slow_once(target: Any, attr: str) -> None:
        orig = getattr(target, attr)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            setattr(target, attr, orig)
            res = orig(*args, **kwargs)
            time.sleep(0.6)
            return res

        monkeypatch.setattr(target, attr, wrapped)

    if phase == "adding":
        slow_once(AddStep, "apply")
    elif phase == "committing":
        slow_once(app.commands, "push_applied")
    elif phase == "computing":
        orig_check = Tools._check

        def busy_check(self: Any, planned: Any) -> Any:
            monkeypatch.setattr(Tools, "_check", orig_check)
            app.bridge.post(time.sleep, 0.6)
            time.sleep(0.05)
            return orig_check(self, planned)

        monkeypatch.setattr(Tools, "_check", busy_check)

    try:

        async def work(client: Client) -> None:
            for _ in range(4):
                r = await client.call_tool("batch", {"steps": steps}, raise_on_error=False)
                if not r.is_error:
                    return
                await asyncio.sleep(0.5)
            pytest.fail("agent batch never succeeded after retry")

        run_agent(qtbot, server, work)
        qtbot.wait(50)
        assert [n.name for n in app.session.nodes()] == ["raw"]
        stack = app.commands.undo_stack
        assert stack.count() == 1
        stack.undo()
        assert list(app.session.nodes()) == []
    finally:
        server.stop()


@pytest.mark.parametrize("fails", [True, False])
@pytest.mark.parametrize("change", ["add", "rename", "delete before", "elsewhere"])
def test_user_changes_while_a_batch_computes(qapp, qtbot, *, fails: bool, change: str) -> None:
    """The user's change of the batch's steps keeps the batch, below it on the undo stack."""
    app = AppController(settings=AppSettings(selection_debounce_ms=0))
    window = MainWindow(app)
    qtbot.addWidget(window)
    backend = AppBackend(app, window)
    tools = Tools(backend)
    first = app.commands.add_node(sources.InlineData.record(data={"a": [1, 2, 3]}), name="data")
    root = app.commands.add_node(rows.Head.record(n=3), [first], name="root")
    computing, go_on = threading.Event(), threading.Event()
    check = tools._check

    def paused(planned: Any) -> Any:
        computing.set()
        assert go_on.wait(20)
        return check(planned)

    tools._check = paused  # ty: ignore[invalid-assignment]
    code = "1 / 0" if fails else "df = df.head(1)"
    steps = [
        AddSpec(op="head", params={"n": 2}, inputs=[root], name="agent 1"),
        AddSpec(op="custom_code", params={"code": code}, name="agent 2"),
    ]
    answer: list[object] = []

    def batch() -> None:
        try:
            answer.append(tools.batch(steps))
        except ToolError as e:
            answer.append(str(e))

    def names() -> list[str | None]:
        return [node.name for node in app.session.nodes()]

    thread = threading.Thread(target=batch)
    thread.start()
    try:
        qtbot.waitUntil(computing.is_set, timeout=TIMEOUT)
        agent_1 = next(n.id for n in app.session.nodes() if n.name == "agent 1")
        match change:
            case "add":
                app.commands.add_node(rows.Head.record(n=1), [agent_1], name="mine")
                seen = ["data", "root", "agent 1", "agent 2", "mine"]
            case "rename":
                app.commands.rename(agent_1, "mine")
                seen = ["data", "root", "mine", "agent 2"]
            case "delete before":
                app.commands.remove_subtree(root)
                seen = ["data"]
            case _:
                app.commands.add_node(rows.Head.record(n=1), [root], name="mine")
                kept = [] if fails else ["agent 1", "agent 2"]
                seen = ["data", "root", *kept, "mine"]
    finally:
        go_on.set()
    qtbot.waitUntil(lambda: not thread.is_alive(), timeout=TIMEOUT)
    assert names() == seen
    if fails and change != "delete before":  # deleted steps are not computed
        text = "Nothing was changed" if change == "elsewhere" else "all of them stay"
        assert text in str(answer[0])
    # undo and redo in the order of the changes
    stack = app.commands.undo_stack
    texts = [stack.command(i).text() for i in range(2, stack.count())]
    if change == "elsewhere":
        assert len(texts) == (1 if fails else 2)
    else:
        assert texts[0].startswith("Agent: ")
        assert len(texts) == 2
        app.commands.undo()
        assert names() == ["data", "root", "agent 1", "agent 2"]
    while stack.index() > 2:
        app.commands.undo()
    assert names() == ["data", "root"]
    while app.commands.can_redo():
        app.commands.redo()
    assert sorted(map(str, names())) == sorted(map(str, seen))
    assert app.commands.before_push == []
    window.close()
