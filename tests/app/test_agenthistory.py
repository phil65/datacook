# ruff: noqa: F811
"""Agent dock: one Keep / Undo card per agent turn, and the chat history across restarts.

The fake ACP agent (`fake_acp_agent.py`) keeps its sessions in a JSON file
(`FAKE_AGENT_STORE`), so a second window (a restarted app) can `session/resume` them.
"""

import json
from typing import TYPE_CHECKING

import pytest


pytest.importorskip("aclientp")
pytest.importorskip("prettyqt.custom_widgets.chat")
pytest.importorskip("fastmcp")

from datacook.app import agenthistory
from datacook.app.agentchat import HistorySeparator

# the fixtures of test_agentchat (make_window, history_folder, ...) are imported, not redefined
from tests.app.test_agentchat import (  # noqa: F401
    TIMEOUT,
    button,
    chat_dock,
    fake_settings,
    history_folder,
    make_window,
    send,
    transcript,
    wait_idle,
    wait_text,
    with_data,
)
from tests.app.test_agentserver import run_agent


if TYPE_CHECKING:
    import pathlib

    from datacook.app.agentchat import AgentChat
    from datacook.app.mainwindow import MainWindow


def separators(dock: AgentChat) -> list[str]:
    texts = []
    for entry_id in dock.view.get_ids():
        widget = getattr(dock.view.get_widget(entry_id), "widget", None)
        if isinstance(widget, HistorySeparator):
            texts.append(widget.text())
    return texts


def store_settings(tmp_path: pathlib.Path, **env: str):
    return fake_settings(FAKE_AGENT_STORE=str(tmp_path / "agent-sessions.json"), **env)


def agent_sessions(path: pathlib.Path) -> dict | None:
    """The fake agent's saved sessions (None: it is replacing the file right now)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:  # Windows: no read while the file is replaced
        return None


def menu_entries(dock: AgentChat) -> list[str]:
    dock.fill_history_menu()
    return [a.text() for a in dock.history_menu.actions()]


def history_action(dock: AgentChat, conversation_id: str):
    dock.fill_history_menu()
    name = f"agent-history-{conversation_id}"
    return next(a for a in dock.history_menu.actions() if a.objectName() == name)


# --- one card per turn -------------------------------------------------------------------------
def test_one_card_per_turn(make_window, qtbot, tmp_path: pathlib.Path) -> None:
    window = make_window()
    dock = chat_dock(window)
    app = window.app
    reader = with_data(window, tmp_path)
    send(dock, "multi")
    wait_text(qtbot, dock, "one at a time")
    wait_idle(qtbot, dock)
    assert len(dock.controller.cards) == 1  # two batches, one card
    entry = dock.controller.cards[0]
    assert len(entry.commands) == 2
    assert entry.card.get_title() == "Agent added 2 steps"
    assert entry.card.get_text() == "Big orders, Units per region"
    ops = [n.op_id for n in app.session.nodes()]
    assert ops == ["read_csv", "filter_rows", "groupby_aggregate"]

    app.commands.undo()  # Edit > Undo: only the turn's last batch
    assert "Partly undone (Edit > Undo): 1 of 2 changes" in entry.card.get_note()
    assert not entry.card.is_resolved()  # Undo / Keep still there for the rest
    button(entry.card, "agent-undo").click()
    assert [n.id for n in app.session.nodes()] == [reader]
    assert entry.card.get_note() == "Undone"
    app.commands.redo()
    assert "Partly undone" in entry.card.get_note()
    app.commands.redo()
    assert "Redone" in entry.card.get_note()

    send(dock, "multi")  # the next turn: a card of its own
    wait_text(qtbot, dock, "Agent added 2 steps")
    wait_idle(qtbot, dock)
    assert len(dock.controller.cards) == 2


def test_user_change_inside_a_turn_blocks_undo(make_window, qtbot, tmp_path: pathlib.Path) -> None:
    window = make_window()
    dock = chat_dock(window)
    app = window.app
    with_data(window, tmp_path)
    send(dock, "multi")
    wait_idle(qtbot, dock)
    entry = dock.controller.cards[0]
    # the user's change between the turn's batches: put it there on the stack
    stack = app.commands.undo_stack
    stack.undo()
    app.commands.rename(app.session.nodes()[-1].id, "mine")  # drops batch 2 (redo history)
    assert "Partly undone" in entry.card.get_note()
    assert not dock.controller.undo(entry)
    assert "undo them first" in entry.card.get_note()


def test_batches_outside_a_turn_get_a_card_each(make_window, qtbot, tmp_path: pathlib.Path) -> None:
    window = make_window(fake_settings(FAKE_AGENT_MCP="http"))
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "multi")  # the dock's agent over HTTP: its turn is one card
    wait_text(qtbot, dock, "one at a time")
    wait_idle(qtbot, dock)
    assert len(dock.controller.cards) == 1
    server = window.widgets["agents"].server  # ty: ignore[unresolved-attribute]

    async def other_agent(client) -> None:
        for name in ("A", "B"):
            step = {"op": "filter_rows", "params": {"expr": "region != 'X'"}, "name": name}
            await client.call_tool("batch", {"steps": [step]})

    run_agent(qtbot, server, other_agent)
    qtbot.waitUntil(lambda: len(dock.controller.cards) == 3, timeout=TIMEOUT)
    assert [c.card.get_text() for c in dock.controller.cards[1:]] == ["A", "B"]
    assert all(c.turn is None for c in dock.controller.cards[1:])


# --- history -----------------------------------------------------------------------------------
def test_continue_after_restart(
    make_window, qtbot, tmp_path: pathlib.Path, history_folder: pathlib.Path
) -> None:
    settings = store_settings(tmp_path)
    window = make_window(settings)
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_text(qtbot, dock, "fake agent")
    wait_idle(qtbot, dock)
    session_id = dock.controller.session_id
    window.close()  # the app ends: the conversation is saved

    files = list(history_folder.glob("*.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text(encoding="utf-8"))
    assert saved["key"] == f"folder:{tmp_path}"
    (record,) = saved["conversations"]
    assert record["session_id"] == session_id
    assert [e["kind"] for e in record["entries"]] == ["user", "assistant"]
    assert record["title"] == "Greetings"

    window = make_window(settings)  # the app again
    dock = chat_dock(window)
    with_data(window, tmp_path)
    (conversation,) = dock.controller.conversations()
    assert dock.controller.can_continue(conversation)
    entries = menu_entries(dock)
    assert entries[0] == "Continue with Fake"
    assert "Greetings" in entries[1]
    history_action(dock, conversation.id).trigger()
    assert "Hello from the **fake agent**." in transcript(dock)  # shown from the record
    qtbot.waitUntil(lambda: bool(separators(dock)), timeout=TIMEOUT)
    assert separators(dock) == ["Continued: the agent remembers this conversation"]
    assert dock.controller.session_id == session_id
    send(dock, "recall")
    wait_text(qtbot, dock, "RECALL: hello")  # the agent remembers the earlier process' turn
    wait_idle(qtbot, dock)
    window.close()
    (record,) = agenthistory.HistoryStore(history_folder).load(f"folder:{tmp_path}")
    assert [e.text for e in record.entries if e.kind == "user"] == ["hello", "recall"]


def test_agent_that_cannot_resume(
    make_window, qtbot, tmp_path: pathlib.Path, history_folder: pathlib.Path
) -> None:
    settings = store_settings(tmp_path, FAKE_AGENT_RESUME="0")
    window = make_window(settings)
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    dock.new_button.click()
    (conversation,) = dock.controller.conversations()
    assert dock.controller.can_continue(conversation)  # not known yet: tried
    history_action(dock, conversation.id).trigger()
    sep = "Earlier conversation, the agent doesn't remember it"
    qtbot.waitUntil(lambda: sep in separators(dock), timeout=TIMEOUT)
    qtbot.waitUntil(lambda: dock.controller.phase == "session", timeout=TIMEOUT)
    assert "Hello from the **fake agent**." in transcript(dock)
    assert dock.controller.session_id != conversation.session_id  # a fresh session
    store = agenthistory.HistoryStore(history_folder)
    assert store.no_resume("custom:fake")  # remembered: next time shown read only at once
    assert not dock.controller.can_continue(conversation)
    assert menu_entries(dock)[0] == "Show (the agent doesn't remember it)"
    send(dock, "recall")
    wait_text(qtbot, dock, "RECALL: recall")
    wait_idle(qtbot, dock)
    assert len(store.load(f"folder:{tmp_path}")) == 2


def test_v1_agent_that_says_it_cannot_resume(
    make_window, qtbot, tmp_path: pathlib.Path, history_folder: pathlib.Path
) -> None:
    v1 = json.dumps({"load": False, "resume": False, "list": False, "close": False})
    settings = store_settings(tmp_path, FAKE_AGENT_V1_COMPAT=v1)
    window = make_window(settings)
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    store = agenthistory.HistoryStore(history_folder)
    assert store.no_resume("custom:fake")  # known from `initialize`, no resume tried
    assert not dock.controller.listed  # no `session/list` sent
    dock.new_button.click()
    (conversation,) = dock.controller.conversations()
    assert not dock.controller.can_continue(conversation)
    assert menu_entries(dock)[0] == "Show (the agent doesn't remember it)"


def test_conversation_of_another_agent_is_shown_read_only(
    make_window, qtbot, tmp_path: pathlib.Path
) -> None:
    window = make_window(store_settings(tmp_path))
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    dock.controller.new_chat()
    (conversation,) = dock.controller.conversations()
    conversation.agent = "registry:someone-else"
    dock.controller.open_conversation(conversation)
    assert separators(dock) == ["Earlier conversation, the agent doesn't remember it"]
    assert "Hello from the **fake agent**." in transcript(dock)
    assert dock.controller.conversation is None  # the next message starts a fresh record


def test_history_off_and_clear(
    make_window, qtbot, tmp_path: pathlib.Path, history_folder: pathlib.Path
) -> None:
    store_file = tmp_path / "agent-sessions.json"
    window = make_window(store_settings(tmp_path))
    dock = chat_dock(window)
    with_data(window, tmp_path)
    dock.fill_history_menu()
    keep = next(a for a in dock.history_menu.actions() if a.objectName() == "agent-history-keep")
    assert keep.isChecked()
    keep.trigger()  # off
    assert not window.app.state.settings.agent_history
    send(dock, "hello")
    wait_idle(qtbot, dock)
    dock.controller.new_chat()
    assert not list(history_folder.glob("*.json"))  # nothing kept
    assert menu_entries(dock)[0] == "No earlier conversations"

    dock.controller.set_keep_history(True)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    session_id = dock.controller.session_id
    dock.controller.new_chat()
    assert len(dock.controller.conversations()) == 1
    asked: list[int] = []
    dock.controller.confirm_clear = lambda count: asked.append(count) or True
    dock.fill_history_menu()
    clear = next(a for a in dock.history_menu.actions() if a.objectName() == "agent-history-clear")
    assert clear.isEnabled()
    clear.trigger()
    assert asked == [1]
    assert dock.controller.conversations() == []
    assert not list(history_folder.glob("*.json"))

    # the agent supports `session/delete`: its own copy goes too
    def deleted() -> bool:
        sessions = agent_sessions(store_file)
        return sessions is not None and session_id not in sessions

    qtbot.waitUntil(deleted, timeout=TIMEOUT)


def test_saving_the_project_moves_its_conversation(
    make_window, qtbot, tmp_path: pathlib.Path, history_folder: pathlib.Path
) -> None:
    window: MainWindow = make_window()
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    store = agenthistory.HistoryStore(history_folder)
    assert len(store.load(f"folder:{tmp_path}")) == 1
    path = tmp_path / "orders.datacook"
    assert window.project is not None
    assert window.project.save_as(path)
    assert store.load(f"folder:{tmp_path}") == []
    assert len(store.load(f"project:{path}")) == 1
    assert dock.controller.history_key() == f"project:{path}"


def test_sessions_started_after_the_list_can_be_continued(
    make_window, qtbot, tmp_path: pathlib.Path
) -> None:
    window = make_window(store_settings(tmp_path))
    dock = chat_dock(window)
    with_data(window, tmp_path)
    for _ in range(2):
        send(dock, "hello")
        wait_idle(qtbot, dock)
        dock.controller.new_chat()
    conversations = dock.controller.conversations()
    assert len(conversations) == 2
    assert str(tmp_path) in dock.controller.listed  # the agent listed its sessions
    assert all(dock.controller.can_continue(c) for c in conversations)


def test_empty_session_list_does_not_hide_earlier_conversations(
    make_window, qtbot, tmp_path: pathlib.Path
) -> None:
    """An agent that lists nothing (a v1 agent through the compat layer: `[]`) stays "unknown"."""
    window = make_window(store_settings(tmp_path, FAKE_AGENT_LIST="0"))
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    dock.controller.stop_agent()  # the earlier conversation: another agent process
    send(dock, "hello")
    wait_idle(qtbot, dock)
    assert dock.controller.listed == {}
    conversations = dock.controller.conversations()
    assert len(conversations) == 1
    assert dock.controller.can_continue(conversations[0])


def test_message_sent_while_a_resume_fails_goes_to_the_fresh_session(
    make_window, qtbot, tmp_path: pathlib.Path, history_folder: pathlib.Path
) -> None:
    window = make_window(store_settings(tmp_path, FAKE_AGENT_RESUME="0"))
    dock = chat_dock(window)
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    dock.controller.stop_agent()
    (old,) = dock.controller.conversations()
    dock.controller.open_conversation(old)  # starts the agent, then tries to resume
    send(dock, "recall")  # before the resume failed
    wait_text(qtbot, dock, "RECALL: recall")  # answered in the fresh session
    wait_idle(qtbot, dock)
    store = agenthistory.HistoryStore(history_folder)
    records = store.load(f"folder:{tmp_path}")
    by_id = {c.id: c for c in records}
    assert [e.text for e in by_id[old.id].entries if e.kind == "user"] == ["hello"]
    (fresh,) = [c for c in records if c.id != old.id]
    assert [e.text for e in fresh.entries if e.kind == "user"] == ["recall"]


def test_message_sent_while_the_agent_answers_a_resume(
    make_window, qtbot, tmp_path: pathlib.Path
) -> None:
    window = make_window(store_settings(tmp_path, FAKE_AGENT_DELAY="0.5"))
    dock = chat_dock(window)
    controller = dock.controller
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    session = controller.session_id
    controller.new_chat()
    (old,) = controller.conversations()
    controller.open_conversation(old)
    assert controller.phase == "connected"  # the agent has not answered yet
    send(dock, "recall")
    wait_text(qtbot, dock, "RECALL: hello")  # once: the earlier session answers
    wait_idle(qtbot, dock)
    assert controller.session_id == session
    send(dock, "recall again")
    qtbot.waitUntil(lambda: transcript(dock).count("RECALL: hello") == 2, timeout=TIMEOUT)
    wait_idle(qtbot, dock)


def test_messages_sent_while_a_session_starts_go_to_that_session(
    make_window, qtbot, tmp_path: pathlib.Path
) -> None:
    window = make_window(store_settings(tmp_path, FAKE_AGENT_DELAY="0.5"))
    dock = chat_dock(window)
    with_data(window, tmp_path)
    dock.controller.start()
    qtbot.waitUntil(lambda: dock.controller.phase == "connected", timeout=TIMEOUT)
    send(dock, "recall")
    wait_text(qtbot, dock, "RECALL: recall")
    wait_idle(qtbot, dock)
    assert len(agent_sessions(tmp_path / "agent-sessions.json") or {}) == 1


@pytest.mark.parametrize("clear", [False, True])
def test_a_new_chat_does_not_wait_for_a_resume_it_left(
    make_window, qtbot, tmp_path: pathlib.Path, *, clear: bool
) -> None:
    window = make_window(store_settings(tmp_path, FAKE_AGENT_DELAY="0.5"))
    dock = chat_dock(window)
    controller = dock.controller
    with_data(window, tmp_path)
    send(dock, "hello")
    wait_idle(qtbot, dock)
    session = controller.session_id
    controller.new_chat()
    controller.open_conversation(controller.conversations()[0])
    if clear:  # the message waits for the resume of a conversation that is deleted
        send(dock, "recall")
        controller.confirm_clear = lambda _count: True
        assert controller.clear_history()
    else:
        controller.new_chat()
        send(dock, "recall")
    wait_text(qtbot, dock, "RECALL: recall")
    wait_idle(qtbot, dock)
    assert controller.session_id != session
