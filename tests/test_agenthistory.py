"""The agent dock's chat history store (Qt-free): `datacook.app.agenthistory`."""

import json
from typing import TYPE_CHECKING

import pytest

from datacook.app import agenthistory
from datacook.app.agenthistory import Conversation, HistoryEntry, HistoryStore


if TYPE_CHECKING:
    import pathlib


def conversation(*texts: str, agent: str = "custom:fake") -> Conversation:
    return Conversation(
        agent=agent,
        session_id="s-1",
        cwd="/data",
        entries=[HistoryEntry(kind="user", text=t) for t in texts],
    )


def test_project_key(tmp_path: pathlib.Path) -> None:
    project = tmp_path / "p.datacook"
    assert agenthistory.project_key(project, tmp_path) == f"project:{project}"
    assert agenthistory.project_key(None, tmp_path) == f"folder:{tmp_path}"


def test_save_load_newest_first_and_cap(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = HistoryStore(tmp_path)
    first, second = conversation("one"), conversation("two")
    store.save("k", first)
    store.save("k", second)
    assert [c.first_prompt() for c in store.load("k")] == ["two", "one"]
    store.save("k", first)  # updated: newest again, not duplicated
    assert [c.id for c in store.load("k")] == [first.id, second.id]
    assert store.load("other") == []
    store.save("k", Conversation())  # nothing said yet: not kept
    assert len(store.load("k")) == 2

    monkeypatch.setattr(agenthistory, "MAX_CONVERSATIONS", 2)
    store.save("k", conversation("three"))
    assert [c.first_prompt() for c in store.load("k")] == ["three", "one"]


def test_entries_and_texts_are_capped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agenthistory, "MAX_ENTRIES", 3)
    store = HistoryStore(tmp_path)
    store.save("k", conversation(*"abcde"))
    assert [e.text for e in store.load("k")[0].entries] == ["c", "d", "e"]


def test_file_has_no_live_refs_and_is_keyed(tmp_path: pathlib.Path) -> None:
    store = HistoryStore(tmp_path)
    item = conversation("hi")
    item.entries[0].ref = "1/agent:x"
    store.save("project:/a.datacook", item)
    data = json.loads(store.path("project:/a.datacook").read_text(encoding="utf-8"))
    assert data["key"] == "project:/a.datacook"
    assert "ref" not in data["conversations"][0]["entries"][0]
    # a file of another key (hash clash, copied file) is not read as this project's
    store.path("project:/b.datacook").write_text(
        store.path("project:/a.datacook").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert store.load("project:/b.datacook") == []


def test_invalid_file_is_ignored(tmp_path: pathlib.Path) -> None:
    store = HistoryStore(tmp_path)
    store.path("k").write_text("{not json", encoding="utf-8")
    assert store.load("k") == []
    store.save("k", conversation("hi"))
    assert len(store.load("k")) == 1


def test_move_remove_clear(tmp_path: pathlib.Path) -> None:
    store = HistoryStore(tmp_path)
    item = conversation("hi")
    store.save("folder:/data", item)
    store.move("folder:/data", "project:/data/p.datacook", item.id)
    assert store.load("folder:/data") == []
    assert store.load("project:/data/p.datacook")[0].id == item.id
    assert not store.path("folder:/data").exists()  # an empty history leaves no file
    removed = store.clear("project:/data/p.datacook")
    assert [c.id for c in removed] == [item.id]
    assert not list(tmp_path.glob("*.json"))


def test_move_keeps_the_old_record_when_the_new_one_cannot_be_written(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = HistoryStore(tmp_path)
    item = conversation("hi")
    store.save("old", item)

    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(agenthistory, "_write_atomic", fail)
    store.move("old", "new", item.id)
    monkeypatch.undo()
    assert [c.id for c in store.load("old")] == [item.id]


def test_no_resume_is_remembered_per_agent(tmp_path: pathlib.Path) -> None:
    store = HistoryStore(tmp_path)
    assert not store.no_resume("custom:fake")
    store.set_no_resume("custom:fake", "1.0")
    assert HistoryStore(tmp_path).no_resume("custom:fake")
    assert not store.no_resume("registry:other")
    store.agent_seen("custom:fake", "1.0")
    assert store.no_resume("custom:fake")
    store.agent_seen("custom:fake", "2.0")  # an update may resume: tried again
    assert not store.no_resume("custom:fake")
    store.set_no_resume("custom:fake", "2.0")
    store.set_no_resume("custom:fake", None)
    assert not store.no_resume("custom:fake")


def test_recorder_keeps_texts_and_tool_titles_only() -> None:
    pytest.importorskip("aclientp")
    from aclientp.schema.v2 import (
        AgentMessageChunk,
        AgentThoughtChunk,
        SessionInfoUpdate,
        TextContent,
        ToolCallSessionUpdate,
    )

    item = Conversation()
    recorder = agenthistory.Recorder(item)
    recorder.user("Sum units per region")
    chunk = AgentMessageChunk(message_id="m", content=TextContent(text="Sure, "))
    assert recorder.update(chunk, "1/agent:m")
    chunk = AgentMessageChunk(message_id="m", content=TextContent(text="done."))
    recorder.update(chunk, "1/agent:m")
    thought = AgentThoughtChunk(message_id="t", content=TextContent(text="secret thinking"))
    assert not recorder.update(thought, "1/thought:t")
    call = ToolCallSessionUpdate(
        tool_call_id="c", title="Add steps", status="in_progress", raw_input={"rows": [1, 2]}
    )
    recorder.update(call, "1/tool:c")
    recorder.update(
        ToolCallSessionUpdate(tool_call_id="c", status="completed", raw_output={"x": 1}),
        "1/tool:c",
    )
    recorder.update(SessionInfoUpdate(title="Units"), "")
    recorder.card("agent-batch-1", "Agent added a step", "Big orders", "")
    recorder.card("agent-batch-1", "Agent added a step", "Big orders", "Kept")
    kinds = [(e.kind, e.text, e.title, e.status) for e in item.entries]
    assert kinds == [
        ("user", "Sum units per region", "", ""),
        ("assistant", "Sure, done.", "", ""),
        ("tool", "", "Add steps", "completed"),
        ("card", "Big orders", "Agent added a step", "Kept"),
    ]
    assert item.title == "Units"
    assert item.label() == "Units"
    dumped = item.model_dump_json()
    assert "rows" not in dumped  # tool input / output (table data) are not kept
    assert "secret thinking" not in dumped
