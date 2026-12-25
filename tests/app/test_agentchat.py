"""WP6.3: the agent dock: an ACP v2 agent (a scripted fake: `fake_acp_agent.py`) in the app.

The fake agent runs as a subprocess (a "custom" agent), so these tests cover the real
lifecycle: spawn, `initialize`, `session/new` with DataCook's tools as an MCP-over-ACP server
(or the in-app HTTP server), streamed updates, permission requests, tool calls back into the
app, cancel, a crash, and the end of the process with the window.
"""

import os
import pathlib
import sys
from typing import TYPE_CHECKING, Any

import pandas as pd
import psutil
import pytest


pytest.importorskip("aclientp")
pytest.importorskip("prettyqt.custom_widgets.chat")
pytest.importorskip("fastmcp")

from aclientp.registry import (
    BinaryDistribution,
    DistributionUnion,
    NpxDistribution,
    RegistryAgent,
    UvxDistribution,
)
from prettyqt.custom_widgets.chat import ChatCard, PermissionCard, ToolCallCard

from datacook.app import agentconfig, agenthistory
from datacook.app.agentchat import AgentChat
from datacook.app.agentconfig import CustomAgent
from datacook.app.controllers import AppController
from datacook.app.docks import agentchat as dock_module
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings
from datacook.app.widgets.agentsetup import AgentSetupDialog, CustomAgentDialog
from datacook.engine.ops import sources


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


FAKE_AGENT = pathlib.Path(__file__).with_name("fake_acp_agent.py")
TIMEOUT = 30_000


def fake_settings(**env: str) -> AppSettings:
    agent = CustomAgent(name="Fake", command=(sys.executable, str(FAKE_AGENT)), env=env)
    return AppSettings(
        selection_debounce_ms=0,
        agent_port=0,
        agent_token="secret-token",
        agent="custom:fake",
        custom_agents={"fake": agent},
    )


@pytest.fixture(autouse=True)
def history_folder(tmp_path_factory, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The chat history goes to a temporary folder, not the user's data dir."""
    folder = tmp_path_factory.mktemp("history")
    monkeypatch.setattr(agenthistory, "default_folder", lambda: folder)
    return folder


@pytest.fixture
def make_window(qapp, qtbot) -> Iterator[Callable[..., MainWindow]]:
    windows: list[MainWindow] = []

    def make(settings: AppSettings | None = None) -> MainWindow:
        app = AppController(settings=settings or fake_settings())
        win = MainWindow(app)
        qtbot.addWidget(win)
        win.show()
        windows.append(win)
        return win

    yield make
    for win in windows:
        win.close()


@pytest.fixture
def window(make_window) -> MainWindow:
    return make_window()


def chat_dock(window: MainWindow) -> AgentChat:
    widget = window.widgets["agentchat"]
    assert isinstance(widget, AgentChat)
    return widget


def send(dock: AgentChat, text: str) -> None:
    dock.chat.input.set_text(text)
    assert dock.chat.input.submit()


def wait_idle(qtbot, dock: AgentChat) -> None:
    qtbot.waitUntil(
        lambda: dock.controller.phase == "session" and dock.chat.get_state() == "idle",
        timeout=TIMEOUT,
    )


def transcript(dock: AgentChat) -> str:
    dock.view.flush()
    return dock.view.to_markdown()


def cards(dock: AgentChat, kind: type) -> list[Any]:
    return [w for i in dock.view.get_ids() if isinstance(w := dock.view.get_widget(i), kind)]


def wait_text(qtbot, dock: AgentChat, text: str) -> None:
    qtbot.waitUntil(lambda: text in transcript(dock), timeout=TIMEOUT)


def with_data(window: MainWindow, tmp_path: pathlib.Path) -> str:
    path = tmp_path / "orders.csv"
    pd.DataFrame({"region": ["East", "West", "East", "North"], "units": [1, 2, 3, 4]}).to_csv(
        path, index=False
    )
    app = window.app
    reader = app.commands.add_node(sources.ReadCsv.record(path=str(path)), name="orders")
    app.state.current = reader
    return reader


def button(card: ChatCard, name: str) -> Any:
    found = next((b for b in card.buttons if b.objectName() == name), None)
    assert found is not None, [b.objectName() for b in card.buttons]
    return found


# --- conversation ------------------------------------------------------------------------------
def test_streaming_and_session_updates(window: MainWindow, qtbot) -> None:
    dock = chat_dock(window)
    assert dock.agent_button.text() == "Fake"
    send(dock, "hello")
    assert dock.chat.get_state() == "running"  # Send became Stop at once
    wait_text(qtbot, dock, "Hello from the **fake agent**.")
    wait_idle(qtbot, dock)
    view = dock.view
    assert view.get_role(view.get_ids()[0]) == "user"
    assert dock.controller.adapter.entry("thought", "thought-1") in view
    assert "plan" in view
    assert dock.chat.get_title() == "Greetings"
    assert dock.chat.input.get_commands() == ["summary", "clean"]
    footer = dock.chat.footer_label.text()
    assert "12.0k / 200.0k" in footer
    assert "1.5k" in footer
    assert dock.controller.tools == "acp"
    assert dock.status.full_text() == "tools over MCP-over-ACP"
    assert dock.controller.agent_name == "Fake agent"  # the agent's own name, once connected


def test_tool_batch_keep_and_undo(window: MainWindow, qtbot, tmp_path: pathlib.Path) -> None:
    dock = chat_dock(window)
    app = window.app
    reader = with_data(window, tmp_path)
    send(dock, "group")
    qtbot.waitUntil(lambda: bool(cards(dock, PermissionCard)), timeout=TIMEOUT)
    permission = cards(dock, PermissionCard)[0]
    assert permission.get_title() == "Add 2 steps to the project?"
    assert dock.chat.get_state() == "requires_action"
    tool = dock.view.get_widget(dock.controller.adapter.entry("tool", "call-batch"))
    assert isinstance(tool, ToolCallCard)
    button(permission, "chat_permission_allow").click()
    qtbot.waitUntil(lambda: len(cards(dock, ChatCard)) > 1, timeout=TIMEOUT)
    wait_idle(qtbot, dock)
    batch = next(c for c in cards(dock, ChatCard) if c.objectName().startswith("agent-batch"))
    assert batch.get_title() == "Agent added 2 steps"
    assert batch.get_text() == "Big orders, Units per region"
    session = app.session
    ops = [n.op_id for n in session.nodes()]
    assert ops == ["read_csv", "filter_rows", "groupby_aggregate"]
    added = session.nodes()[-1].id
    assert app.state.current == added  # the agent's new step is shown
    assert tool.get_status() in ("done", "completed")
    assert dock.controller.cwd() == tmp_path  # the data file's folder

    button(batch, "agent-undo").click()
    assert [n.id for n in session.nodes()] == [reader]
    assert batch.is_resolved()
    assert "Undone" in batch.get_note()
    app.commands.redo()  # Edit > Redo brings the steps back; the card says so
    assert len(session.nodes()) == 3
    assert "Redone" in batch.get_note()
    assert window.project is not None
    window.project.confirm_discard = lambda: True
    window.project.new()  # the undo stack is cleared
    assert "Project closed" in batch.get_note()


def test_keep_then_undo_from_the_menu(window: MainWindow, qtbot, tmp_path: pathlib.Path) -> None:
    dock = chat_dock(window)
    app = window.app
    with_data(window, tmp_path)
    send(dock, "group")
    qtbot.waitUntil(lambda: bool(cards(dock, PermissionCard)), timeout=TIMEOUT)
    button(cards(dock, PermissionCard)[0], "chat_permission_allow").click()
    wait_text(qtbot, dock, "Agent added 2 steps")
    wait_idle(qtbot, dock)
    batch = dock.controller.cards[0].card
    button(batch, "agent-keep").click()
    assert "Kept" in batch.get_note()
    app.commands.undo()
    assert "then undone" in batch.get_note()


def test_undo_stops_at_a_user_change(window: MainWindow, qtbot, tmp_path: pathlib.Path) -> None:
    dock = chat_dock(window)
    app = window.app
    with_data(window, tmp_path)
    send(dock, "group")
    qtbot.waitUntil(lambda: bool(cards(dock, PermissionCard)), timeout=TIMEOUT)
    button(cards(dock, PermissionCard)[0], "chat_permission_allow").click()
    wait_text(qtbot, dock, "Agent added 2 steps")
    wait_idle(qtbot, dock)
    last = app.session.nodes()[-1].id
    app.commands.rename(last, "mine")  # the user's change on top of the batch
    entry = dock.controller.cards[0]
    assert not dock.controller.undo(entry)
    assert len(app.session.nodes()) == 3
    assert "undo them first" in entry.card.get_note()


def test_permission_rejected(window: MainWindow, qtbot, tmp_path: pathlib.Path) -> None:
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "group")
    qtbot.waitUntil(lambda: bool(cards(dock, PermissionCard)), timeout=TIMEOUT)
    button(cards(dock, PermissionCard)[0], "chat_permission_reject").click()
    wait_text(qtbot, dock, "I did not add the steps")
    wait_idle(qtbot, dock)
    assert len(window.app.session.nodes()) == 1
    tool = dock.view.get_widget(dock.controller.adapter.entry("tool", "call-batch"))
    assert isinstance(tool, ToolCallCard)
    assert tool.get_status() == "failed"


def test_cancel(window: MainWindow, qtbot) -> None:
    dock = chat_dock(window)
    send(dock, "wait")
    wait_text(qtbot, dock, "Working…")
    assert dock.chat.is_busy()
    dock.chat.input.button.click()  # Stop
    wait_text(qtbot, dock, "Stopped.")
    wait_idle(qtbot, dock)
    send(dock, "hello")  # the session goes on
    wait_text(qtbot, dock, "fake agent")


def test_agent_crash_is_shown_and_restarts(window: MainWindow, qtbot) -> None:
    dock = chat_dock(window)
    send(dock, "crash")
    qtbot.waitUntil(
        lambda: any(c.objectName() == "agent-error" for c in cards(dock, ChatCard)),
        timeout=TIMEOUT,
    )
    card = next(c for c in cards(dock, ChatCard) if c.objectName() == "agent-error")
    assert card.get_title() == "Fake agent stopped"
    assert "Exit code 3." in card.get_text()
    assert "fake agent: boom" in card.get_text()
    assert dock.chat.get_state() == "idle"
    assert dock.controller.phase == "ended"
    button(card, "chat_card_action_0").click()  # Start again
    qtbot.waitUntil(lambda: dock.controller.phase == "session", timeout=TIMEOUT)


def test_missing_program(make_window, qtbot) -> None:
    settings = fake_settings().model_copy(
        update={"custom_agents": {"fake": CustomAgent(name="Nope", command=("no-such-agent-xyz",))}}
    )
    dock = chat_dock(make_window(settings))
    send(dock, "hello")
    qtbot.waitUntil(lambda: "did not start" in transcript(dock), timeout=TIMEOUT)
    assert "no-such-agent-xyz" in transcript(dock)
    assert "Traceback" not in transcript(dock)
    assert dock.chat.get_state() == "idle"


def test_http_fallback(make_window, qtbot, tmp_path: pathlib.Path) -> None:
    window = make_window(fake_settings(FAKE_AGENT_MCP="http"))
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "mcp")
    wait_text(qtbot, dock, "MCP: http datacook http://127.0.0.1:")
    assert "auth=True" in transcript(dock)
    assert dock.controller.tools == "http"
    server = window.widgets["agents"].server  # ty: ignore[unresolved-attribute]
    assert server.running
    wait_idle(qtbot, dock)
    send(dock, "group")
    qtbot.waitUntil(lambda: bool(cards(dock, PermissionCard)), timeout=TIMEOUT)
    button(cards(dock, PermissionCard)[0], "chat_permission_allow").click()
    wait_text(qtbot, dock, "Agent added 2 steps")
    wait_idle(qtbot, dock)
    assert len(window.app.session.nodes()) == 3
    button(dock.controller.cards[0].card, "agent-undo").click()
    assert len(window.app.session.nodes()) == 1


def test_agent_without_mcp(make_window, qtbot) -> None:
    dock = chat_dock(make_window(fake_settings(FAKE_AGENT_MCP="none")))
    send(dock, "mcp")
    wait_text(qtbot, dock, "MCP: none")
    assert "cannot use DataCook's tools" in transcript(dock)
    assert dock.status.full_text() == "no tools"


def test_login(make_window, qtbot) -> None:
    dock = chat_dock(make_window(fake_settings(FAKE_AGENT_AUTH="1")))
    send(dock, "hello")
    qtbot.waitUntil(
        lambda: any(c.objectName() == "agent-auth" for c in cards(dock, ChatCard)),
        timeout=TIMEOUT,
    )
    card = next(c for c in cards(dock, ChatCard) if c.objectName() == "agent-auth")
    assert "Log in to Fake agent first." in card.get_text()
    login = card.buttons[0]
    assert login.text() == "Log in"
    login.click()
    # the session starts and gets the message sent before the login
    wait_text(qtbot, dock, "fake agent")
    wait_idle(qtbot, dock)


def test_new_chat_and_project_change(window: MainWindow, qtbot) -> None:
    dock = chat_dock(window)
    send(dock, "hello")
    wait_text(qtbot, dock, "fake agent")
    wait_idle(qtbot, dock)
    dock.new_button.click()
    assert "fake agent" not in transcript(dock)
    assert dock.controller.phase == "connected"
    send(dock, "hello")
    wait_text(qtbot, dock, "fake agent")
    wait_idle(qtbot, dock)
    assert window.project is not None
    window.project.new()
    assert "Another project" in transcript(dock)
    assert dock.controller.phase == "connected"


def test_agent_ends_with_the_window(make_window, qtbot, tmp_path: pathlib.Path) -> None:
    window = make_window()
    dock = chat_dock(window)
    send(dock, "hello")
    wait_text(qtbot, dock, "fake agent")
    me = psutil.Process(os.getpid())
    agents = [p for p in me.children(recursive=True) if "fake_acp_agent" in " ".join(p.cmdline())]
    assert agents  # Windows: the venv's python.exe launcher and the real interpreter
    window.close()
    assert not dock.controller.client.running
    _gone, alive = psutil.wait_procs(agents, timeout=5)
    assert not alive


def test_stop_agent(window: MainWindow, qtbot) -> None:
    dock = chat_dock(window)
    send(dock, "hello")
    wait_text(qtbot, dock, "fake agent")
    wait_idle(qtbot, dock)
    dock.stop_button.click()
    qtbot.waitUntil(lambda: dock.controller.phase == "ended", timeout=TIMEOUT)
    assert "The agent was stopped." in transcript(dock)
    send(dock, "hello")  # starts it again
    qtbot.waitUntil(lambda: transcript(dock).count("fake agent") == 2, timeout=TIMEOUT)


# --- setup -------------------------------------------------------------------------------------
REGISTRY = [
    RegistryAgent(
        id="node-agent",
        name="Node agent",
        version="1.2.0",
        description="An agent run with npx",
        license="MIT",
        repository="https://example.com/node-agent",
        distribution=DistributionUnion(npx=NpxDistribution(package="@example/node-agent")),
    ),
    RegistryAgent(
        id="py-agent",
        name="Py agent",
        version="0.3.0",
        description="An agent run with uvx",
        license="MIT",
        distribution=DistributionUnion(uvx=UvxDistribution(package="py-agent", args=["acp"])),
    ),
    RegistryAgent(
        id="far-agent",
        name="Far agent",
        version="1",
        description="Only for another platform",
        license="MIT",
        distribution=DistributionUnion(
            binary={"plan9-mips": BinaryDistribution(archive="https://x/a.zip", cmd="./a")}
        ),
    ),
]


def test_setup_registry_and_custom(make_window, qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    async def registry() -> list[RegistryAgent]:
        return REGISTRY

    monkeypatch.setattr(agentconfig, "registry_agents", registry)
    window = make_window(AppSettings(selection_debounce_ms=0))
    dock = chat_dock(window)
    welcome = dock.view.get_widget("welcome")
    assert isinstance(welcome, ChatCard)
    assert dock.agent_button.text() == "Choose agent…"
    send(dock, "hello")  # no agent yet: says so, starts nothing
    assert "Choose an agent first" in transcript(dock)
    assert dock.controller.phase == "off"

    button(welcome, "agent-choose").click()
    dialog = dock.setup_dialog
    assert isinstance(dialog, AgentSetupDialog)
    qtbot.waitUntil(lambda: len(dialog.keys()) == 3, timeout=TIMEOUT)
    assert dialog.keys() == ["registry:far-agent", "registry:node-agent", "registry:py-agent"]
    assert dialog.select("registry:far-agent")
    assert not dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled()
    assert dialog.select("registry:node-agent")
    assert "npx (@example/node-agent)" in dialog.details.text()
    dialog.filter.setText("uvx")
    assert dialog.keys() == ["registry:py-agent"]
    dialog.filter.clear()
    dialog.accept()
    settings = window.app.state.settings
    assert settings.agent == "registry:node-agent"
    assert settings.agent_name == "Node agent"
    assert dock.agent_button.text() == "Node agent"
    assert "welcome" not in dock.view
    assert dock.chat.get_suggestions()  # prompts to start with

    dialog.edit_custom = lambda agent: CustomAgent(name="My agent", command=("my-agent", "--acp"))
    key = dialog.add_custom()
    assert key == "custom:my-agent"
    assert dialog.current_key() == key
    assert "Runs my-agent --acp" in dialog.details.text()
    dialog.accept()
    assert window.app.state.settings.agent == key
    dialog.select(key)
    dialog.remove_current()
    assert window.app.state.settings.custom_agents == {}
    assert window.app.state.settings.agent is None


@pytest.fixture
def setup(app, qtbot, monkeypatch: pytest.MonkeyPatch) -> AgentSetupDialog:
    """The setup dialog before the registry has arrived (`_on_loaded(REGISTRY)` brings it)."""
    monkeypatch.setattr(AgentSetupDialog, "load_registry", lambda _self: None)
    mine = {
        "one": CustomAgent(name="Agent one", command=("one",)),
        "two": CustomAgent(name="Agent two", command=("two",)),
    }
    app.state.update_settings(
        agent="registry:node-agent", agent_name="Node agent", custom_agents=mine
    )
    dialog = AgentSetupDialog(app)
    qtbot.addWidget(dialog)
    dialog.show()
    return dialog


def _can_accept(dialog: AgentSetupDialog) -> bool:
    return dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled()


def test_setup_keeps_the_choice_when_the_registry_arrives(setup, app) -> None:
    assert setup.current_key() is None  # the stored agent is not listed yet
    setup._on_loaded(REGISTRY)
    assert setup.current_key() == "registry:node-agent"
    setup._on_loaded(OSError("offline"))  # a retry
    assert setup.select("custom:two")
    setup._on_loaded(REGISTRY)
    assert setup.current_key() == "custom:two"
    setup.accept()
    assert app.state.settings.agent == "custom:two"


def test_setup_keeps_an_added_agent_when_the_registry_arrives(setup) -> None:
    setup.edit_custom = lambda agent: CustomAgent(name="New", command=("new",))
    setup.filter.setText("agent one")
    key = setup.add_custom()
    assert key == "custom:new"
    assert not setup.filter.text()  # it hides the new agent
    setup._on_loaded(REGISTRY)
    assert setup.current_key() == key
    setup.remove_current()
    assert setup.current_key() == "registry:node-agent"


def test_setup_uses_no_agent_that_the_filter_hides(setup, app) -> None:
    setup._on_loaded(REGISTRY)
    setup.filter.setText("py")
    assert setup.keys() == ["registry:py-agent"]
    assert setup.current_key() is None
    assert not setup.tree.selectedItems()
    assert not _can_accept(setup)
    setup.accept()
    assert setup.isVisible()
    assert app.state.settings.agent == "registry:node-agent"
    setup.filter.clear()
    assert setup.current_key() == "registry:node-agent"
    assert _can_accept(setup)
    setup.filter.setText("py")
    assert setup.select("registry:py-agent")
    setup.filter.clear()
    setup.accept()
    assert app.state.settings.agent == "registry:py-agent"


def test_setup_registry_offline(make_window, qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    async def offline() -> list[RegistryAgent]:
        raise OSError("network is unreachable")

    monkeypatch.setattr(agentconfig, "registry_agents", offline)
    dock = chat_dock(make_window())
    dialog = dock.show_setup()
    assert isinstance(dialog, AgentSetupDialog)
    qtbot.waitUntil(lambda: dialog.retry.isVisibleTo(dialog), timeout=TIMEOUT)
    assert "network is unreachable" in dialog.registry_status.text(0)
    assert dialog.keys() == ["custom:fake"]  # the custom agents still work
    assert dialog.current_key() == "custom:fake"


def test_custom_agent_dialog(qapp, qtbot) -> None:
    dialog = CustomAgentDialog()
    qtbot.addWidget(dialog)
    dialog.name.setText("Local")
    dialog.command.setText('my-agent --flag "two words"')
    dialog.env.setPlainText("KEY=${HOME}\n\nOTHER = 1")
    agent = dialog.value()
    assert agent.command == ("my-agent", "--flag", "two words")
    assert agent.env == {"KEY": "${HOME}", "OTHER": "1"}
    dialog.env.setPlainText("no separator")
    dialog.accept()
    assert dialog.error.isVisibleTo(dialog)
    assert "NAME=value" in dialog.error.text()
    dialog.remote.setChecked(True)
    dialog.url.setText("ftp://x")
    with pytest.raises(ValueError, match="http"):
        dialog.value()
    dialog.url.setText("https://agents.example.com/acp")
    dialog.headers.setPlainText("Authorization: Bearer ${TOKEN}")
    agent = dialog.value()
    assert agent.url == "https://agents.example.com/acp"
    assert agent.headers == {"Authorization": "Bearer ${TOKEN}"}
    edit = CustomAgentDialog(agent)
    qtbot.addWidget(edit)
    assert edit.remote.isChecked()
    assert edit.headers.toPlainText() == "Authorization: Bearer ${TOKEN}"


def test_without_the_extra(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dock_module, "available", lambda: False)
    app = AppController(settings=AppSettings())
    win = MainWindow(app)
    try:
        widget = win.widgets["agentchat"]
        assert isinstance(widget, dock_module.MissingExtra)
        assert "datacook-app[agents]" in widget.label.text()
    finally:
        win.close()


def test_editing_the_active_agent_restarts_it(window: MainWindow, qtbot) -> None:
    dock = chat_dock(window)
    send(dock, "hello")
    wait_text(qtbot, dock, "fake agent")
    wait_idle(qtbot, dock)
    agents = dict(window.app.state.settings.custom_agents)
    agents["fake"] = agents["fake"].model_copy(update={"name": "Fake 2"})
    window.app.state.update_settings(custom_agents=agents)
    assert dock.controller.phase == "ended"  # at once: the next message starts the new one
    assert "Switched to Fake 2" in transcript(dock)
    send(dock, "hello")
    qtbot.waitUntil(lambda: transcript(dock).count("fake agent") == 2, timeout=TIMEOUT)
    window.app.state.update_settings(agent=None)
    assert "No agent chosen" in transcript(dock)


# --- environment ------------------------------------------------------------------------------
ENV_NAMES = (
    "DC_EMPTY_API_KEY DC_TEST_API_KEY CLAUDE_CODE_OAUTH_TOKEN DC_DROP_ME DC_KEEP DC_SET_VAR HOME"
)


def test_environment_policy_reaches_the_agent(
    make_window, qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DC_EMPTY_API_KEY", "")
    monkeypatch.setenv("DC_TEST_API_KEY", "k")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "login")
    monkeypatch.setenv("DC_DROP_ME", "x")
    monkeypatch.setenv("DC_KEEP", "y")
    settings = fake_settings(DC_SET_VAR="explicit")
    window = make_window(settings)
    dock = chat_dock(window)
    assert "own login" not in dock.agent_button.toolTip()
    send(dock, f"env {ENV_NAMES}")
    wait_text(qtbot, dock, "ENV:")
    text = transcript(dock)
    assert "DC_EMPTY_API_KEY unset" in text  # empty credentials never go through
    assert "DC_TEST_API_KEY=k" in text
    assert "DC_DROP_ME=x" in text
    wait_idle(qtbot, dock)

    # HOME: one of aclientp's default variables, merged under the env unless set to None
    policy = agentconfig.AgentEnvPolicy(own_login=True, drop=("DC_DROP_ME", "HOME"))
    window.app.state.update_settings(agent_env={"custom:fake": policy})
    assert dock.controller.phase == "ended"  # restarts with the new environment
    assert "Fake's settings changed" in transcript(dock)
    assert "own login" in dock.agent_button.toolTip()
    send(dock, f"env {ENV_NAMES}")
    qtbot.waitUntil(lambda: transcript(dock).count("ENV:") == 2, timeout=TIMEOUT)
    text = transcript(dock).rpartition("ENV:")[2]
    assert "DC_TEST_API_KEY unset" in text
    assert "DC_DROP_ME unset" in text
    assert "HOME unset" in text
    assert "CLAUDE_CODE_OAUTH_TOKEN=login" in text  # the login stays
    assert "DC_KEEP=y" in text
    assert "DC_SET_VAR=explicit" in text  # the agent's own env


def test_setup_environment_box(make_window, qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    async def offline() -> list[RegistryAgent]:
        raise OSError("offline")

    monkeypatch.setattr(agentconfig, "registry_agents", offline)
    settings = fake_settings()
    remote = CustomAgent(name="Remote", url="https://agents.example.com/acp")
    settings = settings.model_copy(
        update={"custom_agents": {**settings.custom_agents, "remote": remote}}
    )
    window = make_window(settings)
    dialog = chat_dock(window).show_setup()
    assert isinstance(dialog, AgentSetupDialog)
    assert dialog.select("custom:fake")
    assert dialog.env_box.isVisibleTo(dialog)
    assert dialog.own_login.isEnabled()
    assert not dialog.env_note.isVisibleTo(dialog)
    dialog.own_login.setChecked(True)  # saved at once
    state = window.app.state
    assert state.settings.agent_env == {"custom:fake": agentconfig.AgentEnvPolicy(own_login=True)}
    dialog.drop_env.setText("DC_A, DC_B DC_A")
    assert dialog.select("custom:remote")  # moving on saves the shown agent's list
    assert state.settings.agent_env["custom:fake"].drop == ("DC_A", "DC_B")
    assert not dialog.own_login.isChecked()
    assert not dialog.own_login.isEnabled()
    assert dialog.env_note.isVisibleTo(dialog)
    assert "remote" in dialog.env_note.text()
    assert dialog.select("custom:fake")
    assert dialog.own_login.isChecked()
    assert dialog.drop_env.text() == "DC_A, DC_B"
    dialog.own_login.setChecked(False)
    dialog.drop_env.clear()
    dialog.accept()
    assert state.settings.agent_env == {}  # back to the default: nothing stored
    dialog.show()
    dialog.select("custom:fake")
    dialog.own_login.setChecked(True)
    dialog.remove_current()
    assert "custom:fake" not in state.settings.agent_env


def test_prettyqt_chat_texts_are_in_our_catalog(make_window) -> None:
    from prettyqt.custom_widgets import chat

    from datacook import i18n
    from datacook.app.agentchat import PRETTYQT_CHAT_LABELS

    assert set(chat.MESSAGES) <= set(PRETTYQT_CHAT_LABELS)
    window = make_window()
    dock = chat_dock(window)
    dock.view.add_tool_call("Read data", id="t", status="completed")
    i18n.set_language("de")
    try:
        dock.retranslate()
        assert dock.view.jump_button.text() == i18n.translate("Jump to latest") != "Jump to latest"
    finally:
        i18n.set_language("en")
        dock.retranslate()
