"""The agent dock's chat history (Qt-free): a local transcript per project.

Closing the app or "New chat" ends a conversation; this keeps what the user needs to find it
again: one JSON file per project in the user data dir (`<data dir>/agent-history`, the file
name a hash of the project key), with the project's recent conversations, newest first.

**What is kept:** the user's messages, the agent's message texts, its tool calls as title and
status only (no input or output: those carry table data), the Keep / Undo cards (title, step
names, outcome) and the agent's session id. Thoughts, plans and tool results are not kept.
`AppSettings.agent_history = False` keeps nothing new; `HistoryStore.clear(key)` deletes a
project's file.

**Project key** (`project_key`): the project file once it is saved, else the folder the chat
session runs in (the first data file's); saving a project moves the open conversation to the
project file's key (`HistoryStore.move`).

**Continue or show** (the dock decides, `agentchat.AgentController`): a conversation of the
agent chosen now, with an ACP session id, is continued with `session/resume` unless the agent
is known not to resume (`HistoryStore.no_resume`: a resume it refused, remembered per agent)
or its `session/list` for the folder does not have it; else, or when the resume fails, the
transcript is shown read-only above a fresh session.
"""

from datetime import UTC, datetime
import hashlib
import json
import logging
import os
import pathlib
import tempfile
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field, ValidationError


logger = logging.getLogger(__name__)

VERSION = 1
MAX_CONVERSATIONS = 30
"""Conversations kept per project (the oldest go)."""
MAX_ENTRIES = 500
"""Entries kept per conversation (the oldest go)."""
MAX_TEXT = 20_000
"""Characters kept per message."""
META_FILE = "agents.json"


def default_folder() -> pathlib.Path:
    from datacook.core.application import DATA_DIR

    return DATA_DIR / "agent-history"


def project_key(project_path: pathlib.Path | str | None, cwd: pathlib.Path | str) -> str:
    """The key a project's history is filed under (see the module docstring)."""
    if project_path is not None:
        return "project:" + str(pathlib.Path(project_path).expanduser().absolute())
    return "folder:" + str(pathlib.Path(cwd).expanduser().absolute())


def _now() -> datetime:
    return datetime.now(UTC)


EntryKind = Literal["user", "assistant", "tool", "card"]


class HistoryEntry(BaseModel):
    """One entry of a transcript."""

    kind: EntryKind
    text: str = ""
    """Message text (Markdown); a card's step names."""
    title: str = ""
    """A tool call's or a card's title."""
    status: str = ""
    """A tool call's status; a card's outcome (its note, e.g. "Kept")."""
    ref: str = Field("", exclude=True)
    """Id of the live chat entry it records (to update it while it streams); not saved."""


class Conversation(BaseModel):
    """One conversation (a chat session) of a project."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    agent: str | None = None
    """The agent choice key (`AppSettings.agent`, `registry:<id>` / `custom:<id>`)."""
    agent_name: str = ""
    session_id: str | None = None
    """The agent's ACP session id (`session/resume`)."""
    cwd: str = ""
    started: datetime = Field(default_factory=_now)
    updated: datetime = Field(default_factory=_now)
    title: str = ""
    """The agent's session title, if it sent one."""
    entries: list[HistoryEntry] = Field(default_factory=list)

    def first_prompt(self) -> str:
        return next((e.text for e in self.entries if e.kind == "user"), "")

    def label(self) -> str:
        """The session title, else the first message (one line)."""
        text = self.title or self.first_prompt()
        return " ".join(text.split())


class ProjectHistory(BaseModel):
    version: int = VERSION
    key: str
    conversations: list[Conversation] = Field(default_factory=list)
    """Newest first."""


class HistoryStore:
    """The history files in `folder` (one per project key)."""

    def __init__(self, folder: pathlib.Path) -> None:
        self.folder = folder

    def path(self, key: str) -> pathlib.Path:
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        return self.folder / f"{digest}.json"

    def _read(self, key: str) -> ProjectHistory:
        path = self.path(key)
        try:
            history = ProjectHistory.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return ProjectHistory(key=key)
        except (OSError, ValidationError, ValueError) as e:
            logger.warning("ignoring invalid chat history %s: %s", path, e)
            return ProjectHistory(key=key)
        if history.key != key or history.version != VERSION:
            return ProjectHistory(key=key)
        return history

    def _write(self, history: ProjectHistory) -> None:
        path = self.path(history.key)
        if not history.conversations:
            path.unlink(missing_ok=True)
            return
        _write_atomic(path, history.model_dump_json(indent=1))

    def load(self, key: str) -> list[Conversation]:
        """The project's conversations, newest first."""
        return self._read(key).conversations

    def get(self, key: str, conversation_id: str) -> Conversation | None:
        return next((c for c in self.load(key) if c.id == conversation_id), None)

    def save(self, key: str, conversation: Conversation) -> None:
        """Add or replace the conversation (it becomes the newest)."""
        if not conversation.entries:
            return
        history = self._read(key)
        trimmed = conversation.model_copy(
            update={"entries": conversation.entries[-MAX_ENTRIES:]}, deep=True
        )
        rest = [c for c in history.conversations if c.id != conversation.id]
        history.conversations = [trimmed, *rest][:MAX_CONVERSATIONS]
        try:
            self._write(history)
        except OSError as e:
            logger.warning("could not save the chat history: %s", e)

    def remove(self, key: str, conversation_id: str) -> None:
        history = self._read(key)
        history.conversations = [c for c in history.conversations if c.id != conversation_id]
        with _logged("remove from"):
            self._write(history)

    def move(self, old: str, new: str, conversation_id: str) -> None:
        """File a conversation under another key (the project was saved under a name)."""
        if old == new or (conversation := self.get(old, conversation_id)) is None:
            return
        self.save(new, conversation)
        if self.get(new, conversation_id) is not None:  # saved: only then gone from the old
            self.remove(old, conversation_id)

    def clear(self, key: str) -> list[Conversation]:
        """Delete the project's history; returns what it held."""
        conversations = self.load(key)
        with _logged("clear"):
            self.path(key).unlink(missing_ok=True)
        return conversations

    # --- what the dock learnt about agents --------------------------------------------------
    def _meta(self) -> dict[str, Any]:
        try:
            data = json.loads((self.folder / META_FILE).read_text(encoding="utf-8"))
        except OSError, ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def _no_resume(self) -> dict[str, str]:
        agents = self._meta().get("no_resume", {})
        return agents if isinstance(agents, dict) else {}

    def no_resume(self, agent: str | None) -> bool:
        """The agent refused `session/resume` before (it cannot continue a conversation)."""
        return agent is not None and agent in self._no_resume()

    def set_no_resume(self, agent: str, version: str | None = "") -> None:
        """Remember that the agent (in this version) cannot resume; `None`: forget it."""
        meta = self._meta()
        agents = {k: v for k, v in self._no_resume().items() if k != agent}
        if version is not None:
            agents[agent] = version
        meta["no_resume"] = agents
        with _logged("save"):
            _write_atomic(self.folder / META_FILE, json.dumps(meta, indent=1))

    def agent_seen(self, agent: str, version: str) -> None:
        """The agent connected in `version`: another version (an update) may resume, try it."""
        known = self._no_resume().get(agent)
        if known is not None and known != version:
            self.set_no_resume(agent, None)


class _logged:  # noqa: N801
    """Log (do not raise) a failed write: the chat goes on without its history."""

    def __init__(self, what: str) -> None:
        self.what = what

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: object, error: object, _tb: object) -> bool:
        if isinstance(error, OSError):
            logger.warning("could not %s the chat history: %s", self.what, error)
            return True
        return False


def _write_atomic(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        pathlib.Path(tmp).replace(path)
    except BaseException:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise


def _text_of(content: Any) -> str:
    if getattr(content, "type", None) == "text":
        return content.text
    return ""


def _set(value: Any) -> bool:
    from aclientp.schema.v2.base import is_set

    return value is not None and is_set(value)


class Recorder:
    """Writes a conversation's transcript from the chat's events (see the module docstring)."""

    def __init__(self, conversation: Conversation) -> None:
        self.conversation = conversation
        self._refs: dict[str, HistoryEntry] = {}
        """Live chat entry ids -> their records (of this run only: ids repeat across runs)."""

    def _add(self, entry: HistoryEntry) -> HistoryEntry:
        self.conversation.entries.append(entry)
        if entry.ref:
            self._refs[entry.ref] = entry
        self.conversation.updated = _now()
        return entry

    def user(self, text: str) -> None:
        self._add(HistoryEntry(kind="user", text=text[:MAX_TEXT]))

    def update(self, update: Any, ref: str) -> bool:
        """Record a v2 `session/update` (`ref`: the chat entry id); whether anything changed."""
        match getattr(update, "session_update", None):
            case "agent_message_chunk":
                text = _text_of(update.content)
                if not text:
                    return False
                entry = self._refs.get(ref) or self._add(HistoryEntry(kind="assistant", ref=ref))
                entry.text = (entry.text + text)[:MAX_TEXT]
            case "agent_message":
                if not _set(update.content):
                    return False
                text = "".join(_text_of(c) for c in update.content or ())
                entry = self._refs.get(ref) or self._add(HistoryEntry(kind="assistant", ref=ref))
                entry.text = text[:MAX_TEXT]
            case "tool_call_update":
                entry = self._refs.get(ref)
                title = update.title if _set(update.title) and update.title else ""
                status = update.status if _set(update.status) and update.status else ""
                if entry is None:
                    name = update.name if _set(update.name) and update.name else ""
                    entry = self._add(HistoryEntry(kind="tool", title=title or name, ref=ref))
                elif title:
                    entry.title = title
                if status:
                    entry.status = status
            case "session_info_update":
                if not (_set(update.title) and update.title):
                    return False
                self.conversation.title = update.title
            case _:
                return False
        self.conversation.updated = _now()
        return True

    def card(self, ref: str, title: str, text: str, outcome: str) -> None:
        """Add or update the record of a Keep / Undo card."""
        entry = self._refs.get(ref)
        if entry is None:
            self._add(HistoryEntry(kind="card", title=title, text=text, status=outcome, ref=ref))
            return
        entry.title, entry.text, entry.status = title, text, outcome
        self.conversation.updated = _now()
