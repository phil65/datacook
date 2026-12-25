"""The agent dock: chat with an ACP v2 agent that works on the open project.

Needs the extra `agents` (aclientp + prettyqt's chat widget); `docks/agentchat.py` registers
the dock and shows how to get the extra without it.

- `AgentChat` (the dock widget): a header (the agent: opens the setup dialog
  `widgets/agentsetup.py`; History; New chat; Stop agent) above prettyqt's `ChatWidget`.
- `AgentController`: the `acpclient.AcpClient` (agent process, ACP v2 over aclientp, its own
  asyncio thread) and what its events do in the chat (`ChatAdapter`). Events reach the GUI
  thread through a queue and a queued wake-up signal (`_Relay`), in order.
- `DockBackend`: DataCook's MCP tools (`datacook.mcp.create_server`) on the running app, served
  to the agent over MCP-over-ACP (fallback: the in-app HTTP server, `agentserver.py`). Each
  agent batch is one undo step, and the batch's last new step becomes the current one. The
  dock adds **one card per agent turn** ("Agent added 5 steps: …"; the batches of one prompt
  until the agent is idle again) with **Keep** (resolves the card) and **Undo** (undoes all of
  the turn's batches through the undo stack, newest first; later agent batches on top of them
  go with them, a user change on top or in between stops it). Edit > Undo of some of them
  shows "Partly undone" on the card. Batches outside a turn of the dock's agent (another
  agent connected to "Serve to agents" over HTTP: MCP has no turns) get a card each: the
  batch is the only unit such a client declares, and a time window would merge unrelated
  changes of two agents or split one long turn.
- History (`agenthistory.py`, Qt-free): each conversation's transcript is kept per project
  (texts, tool call titles, card outcomes; no table data; `AppSettings.agent_history`). The
  header's History menu lists the project's conversations: one of the agent chosen now is
  continued with ACP `session/resume` (the transcript shown, no replay), unless the agent is
  known not to resume or its `session/list` lacks it; others (or a failed resume) are shown
  read-only above a separator ("the agent doesn't remember it"), the next message starts a
  fresh session.
- `ChatAdapter`: ACP v2 session updates -> chat entries (messages, thoughts, tool calls,
  plans, permission requests, slash commands, running / idle, usage footer, session title).

One chat session per project: a new / opened project ends the session, the next message
starts one in the project's folder (or its first data file's). The agent process ends with
the window (`app.closing`) or with "Stop agent".
"""

from collections import deque
import contextlib
import json
import logging
import pathlib
import threading
from typing import TYPE_CHECKING, Any, cast

from aclientp.schema.v2.base import is_set
from prettyqt import iconprovider
from prettyqt.custom_widgets.chat import (
    ChatCard,
    ChatWidget,
    ComrakRenderer,
    PermissionCard,
    QtMarkdownRenderer,
)
from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.app import acpclient, agentconfig, agenthistory
from datacook.app.agentserver import AppBackend
from datacook.engine import edits
from datacook.i18n import N_, _, translate


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from prettyqt.custom_widgets.chat import MarkdownRenderer

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.engine import Session
    from datacook.engine.edits import Edit


logger = logging.getLogger(__name__)

# prettyqt's chat widget texts (`prettyqt.custom_widgets.chat.MESSAGES`), translated through
# `translate`; listed so that the gettext scan keeps them in our catalog
# (`tests/app/test_agentchat.py` checks the list is complete).
PRETTYQT_CHAT_LABELS = (
    N_("You"),
    N_("Assistant"),
    N_("System"),
    N_("Tool"),
    N_("Copy message"),
    N_("Copy code block"),
    N_("Thinking…"),
    N_("Thought"),
    N_("Thought for {seconds} s"),
    N_("Pending"),
    N_("Running"),
    N_("Paused"),
    N_("Done"),
    N_("Failed"),
    N_("Cancelled"),
    N_("Read"),
    N_("Edit"),
    N_("Delete"),
    N_("Move"),
    N_("Search"),
    N_("Execute"),
    N_("Think"),
    N_("Fetch"),
    N_("Switch mode"),
    N_("Other"),
    N_("Show input and output"),
    N_("Input"),
    N_("Output"),
    N_("Changes"),
    N_("Tool call: {title} ({status})"),
    N_("✓ {option}"),
    N_("Plan"),
    N_("In progress"),
    N_("Completed"),
    N_("high priority"),
    N_("medium priority"),
    N_("low priority"),
    N_("{status}, {priority}"),
    N_("{done} / {total}"),
    N_("Jump to latest"),
    N_("Message…"),
    N_("Send (Enter); new line: Shift+Enter"),
    N_("Stop"),
    N_("Waiting for your answer above…"),
    N_("Copy"),
)

SYSTEM_PROMPT = """\
You work inside DataCook, a desktop app for table analysis, next to the user. Use the \
`datacook` MCP tools: they work on the project the user has open. Every step you add shows up \
in the user's Steps tree and data view right away, and the user keeps or undoes each of your \
batches. "This table" is the step the user selected (`tree` and `inspect` name it). Prefer ops \
over custom code."""
"""Sent as the session's system prompt (append) when the agent supports one."""

HISTORY_MENU_ENTRIES = 15
"""Conversations listed in the History menu."""
HISTORY_LABEL_CHARS = 60
CANCEL_GRACE_MS = 8000
"""After Stop: the chat goes idle by itself if the agent does not confirm in this time."""
INPUT_LIMIT = 4000
"""Characters of a tool call's input / output shown on its card."""


def _text_of(content: Any) -> str:
    """The text of a content block (resource links and other blocks: empty)."""
    match getattr(content, "type", None):
        case "text":
            return content.text
        case "resource":
            resource = content.resource
            text = getattr(resource, "text", None)
            return text if isinstance(text, str) else ""
    return ""


def _json(value: Any, limit: int = INPUT_LIMIT) -> str:
    if value is None or not is_set(value):
        return ""
    text = value if isinstance(value, str) else json.dumps(value, indent=1, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "\n…"


def _tokens(count: int) -> str:
    if count >= 1_000_000:  # noqa: PLR2004
        return f"{count / 1_000_000:.1f}M"
    return f"{count / 1000:.1f}k" if count >= 1000 else str(count)  # noqa: PLR2004


class ChatAdapter:
    """Maps ACP v2 session updates onto a `ChatWidget` (ids prefixed: no clash with ours)."""

    def __init__(self, chat: ChatWidget) -> None:
        self.chat = chat
        self.view = chat.view
        self.context: tuple[int | None, int | None] = (None, None)
        self.cost: str = ""
        self.turn_tokens: int | None = None
        self.sessions = 0
        """Sessions started: the ACP ids (messages, tool calls) are unique per session only."""

    def entry(self, kind: str, ident: str) -> str:
        """The chat entry id of an ACP message / thought / tool call of the current session."""
        return f"{self.sessions}/{kind}:{ident}"

    def reset(self) -> None:
        self.context = (None, None)
        self.cost = ""
        self.turn_tokens = None
        self.chat.set_footer_text("")
        self.chat.set_title("")
        self.chat.set_suggestions([])

    # --- updates ------------------------------------------------------------------------------
    def apply(self, update: Any) -> None:
        kind = getattr(update, "session_update", None)
        match kind:
            case "agent_message_chunk":
                self._chunk(self.entry("agent", update.message_id), update.content, "assistant")
            case "agent_thought_chunk":
                self._chunk(self.entry("thought", update.message_id), update.content, "thinking")
            case "agent_message" | "agent_thought":
                if is_set(update.content):
                    role = "assistant" if kind == "agent_message" else "thinking"
                    prefix = "agent" if role == "assistant" else "thought"
                    text = "".join(_text_of(c) for c in update.content or ())
                    self.view.upsert_message(self.entry(prefix, update.message_id), role, text)
            case "state_update":
                self.state(update)
            case "tool_call_update":
                self.tool_call(update)
            case "tool_call_content_chunk":
                entry = self.entry("tool", update.tool_call_id)
                if entry in self.view:
                    self.view.update_tool_call(entry, append_output=self._tool_text(update.content))
            case "plan_update":
                self.plan(update.plan)
            case "plan_removed":
                if "plan" in self.view:
                    self.view.remove("plan")
            case "available_commands_update":
                self.chat.set_commands(dict(acpclient.command_pairs(update.available_commands)))
            case "session_info_update":
                if is_set(update.title):
                    self.chat.set_title(update.title or "")
            case "usage_update":
                used, size = self.context
                if is_set(update.used):
                    used = update.used
                if is_set(update.size):
                    size = update.size
                self.context = (used, size)
                if is_set(update.cost):
                    cost = update.cost
                    self.cost = f"{cost.amount:.2f} {cost.currency}" if cost else ""
                self.footer()
            case "notice":
                text = f"**{update.title}**"
                if is_set(update.description) and update.description:
                    text += f"\n\n{update.description}"
                self.view.add_message("system", text)
            case "prompt_suggestions_update":
                texts = ["".join(_text_of(c) for c in s.prompt).strip() for s in update.suggestions]
                self.chat.set_suggestions([t for t in texts if t])
            case _:
                pass  # user messages (shown when sent), terminals, cursors, subagents, ...

    def _chunk(self, entry: str, content: Any, role: str) -> None:
        match getattr(content, "type", None):
            case "image" if role == "assistant":
                import base64

                if entry not in self.view:
                    self.view.add_message("assistant", id=entry)
                with contextlib.suppress(ValueError):
                    self.view.add_image(entry, base64.b64decode(content.data))
            case "resource_link" if role == "assistant":
                if entry not in self.view:
                    self.view.add_message("assistant", id=entry)
                self.view.add_resource_link(entry, content.uri, content.name)
            case _:
                if text := _text_of(content):
                    self.view.append_text(entry, text, role=cast("Any", role))

    def state(self, update: Any) -> None:
        state = update.state
        if state == "idle":
            self.chat.set_state("idle")
            if is_set(update.usage) and update.usage is not None:
                self.turn_tokens = update.usage.total_tokens
                self.footer()
            reason = update.stop_reason if is_set(update.stop_reason) else None
            match reason:
                case "error":
                    error = update.error if is_set(update.error) else None
                    detail = getattr(error, "message", "") if error is not None else ""
                    text = str(_("The agent stopped with an error: {error}")).format(
                        error=detail or "?"
                    )
                    self.view.add_message("system", text)
                case "cancelled":
                    self.view.add_message("system", str(_("Stopped.")))
                case "max_tokens" | "max_turn_requests":
                    self.view.add_message("system", str(_("The agent reached its limit.")))
                case "refusal":
                    self.view.add_message("system", str(_("The agent refused to continue.")))
        elif state in ("running", "requires_action"):
            self.chat.set_state(state)  # requires_action: prettyqt's "Waiting for your answer"

    def tool_call(self, update: Any) -> None:
        entry = self.entry("tool", update.tool_call_id)
        title = update.title if is_set(update.title) and update.title else None
        if title is None and entry not in self.view:
            name = update.name if is_set(update.name) and update.name else None
            title = name or str(_("Tool call"))
        output: str | None = None
        diff: str | None = None
        if is_set(update.content) and update.content is not None:
            output = "\n".join(t for c in update.content if (t := self._tool_text(c)))
            diffs = [
                c.patch.text
                for c in update.content
                if getattr(c, "type", None) == "diff" and is_set(c.patch) and c.patch
            ]
            diff = "\n".join(diffs) or None
        if not output and is_set(update.raw_output) and update.raw_output is not None:
            output = _json(update.raw_output)
        locations = None
        if is_set(update.locations) and update.locations is not None:
            locations = [
                (loc.path, loc.line if is_set(loc.line) else None) for loc in update.locations
            ]
        self.view.upsert_tool_call(
            entry,
            title,
            kind=update.kind if is_set(update.kind) and update.kind else None,
            status=update.status if is_set(update.status) and update.status else None,
            input=_json(update.raw_input) or None,
            output=output or None,
            diff=diff,
            locations=locations,
        )

    @staticmethod
    def _tool_text(content: Any) -> str:
        if getattr(content, "type", None) == "content":
            return _text_of(content.content)
        return ""

    def plan(self, plan: Any) -> None:
        title = str(_("Plan"))
        match getattr(plan, "type", None):
            case "items":
                items = [(e.content, e.status, e.priority) for e in plan.entries]
                self.view.set_plan(items, title=title)
            case "markdown":
                self.view.set_plan(markdown=plan.content, title=title)

    def footer(self) -> None:
        parts = []
        used, size = self.context
        if used is not None and size:
            parts.append(
                str(_("Context {used} / {size}")).format(used=_tokens(used), size=_tokens(size))
            )
        if self.turn_tokens is not None:
            parts.append(
                str(_("Last turn {tokens} tokens")).format(tokens=_tokens(self.turn_tokens))
            )
        if self.cost:
            parts.append(self.cost)
        self.chat.set_footer_text(" · ".join(parts))


class DockBackend(AppBackend):
    """The app backend of the dock's agent: a card per batch, its new step selected."""

    def __init__(self, controller: AgentController) -> None:
        super().__init__(controller.app, controller.window)
        self.committed = controller.batch_committed

    def follow(self, node_id: str) -> None:
        self.app.state.current = node_id


class BatchCard:
    """Keep / Undo card of one agent turn (its batches: commands on the undo stack)."""

    def __init__(
        self,
        card: ChatCard,
        command: QtGui.QUndoCommand,
        applied: Sequence[Edit],
        turn: int | None,
    ) -> None:
        self.card = card
        self.commands: list[QtGui.QUndoCommand] = [command]
        self.edits: list[Edit] = list(applied)
        self.turn = turn
        """The agent turn (None: a batch outside a turn, e.g. another agent over HTTP)."""
        self.kept = False
        self.state = "open"
        """open, kept, partial (some batches undone), undone or closed (project changed)."""

    @property
    def command(self) -> QtGui.QUndoCommand:
        """The first batch's command."""
        return self.commands[0]


class HistorySeparator(QtWidgets.QFrame):
    """A line with a centred text between an earlier conversation and the live one."""

    def __init__(self, text: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("agent-history-separator")
        self.label = QtWidgets.QLabel(text, self)
        self.label.setObjectName("agent-history-separator-text")
        self.label.setWordWrap(True)
        self.label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        palette = self.label.palette()
        palette.setColor(
            QtGui.QPalette.ColorRole.WindowText,
            palette.color(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.WindowText),
        )
        self.label.setPalette(palette)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 6)
        for widget in (self._line(), self.label, self._line()):
            layout.addWidget(widget, 1 if widget is not self.label else 3)

    def _line(self) -> QtWidgets.QFrame:
        line = QtWidgets.QFrame(self)
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
        return line

    def text(self) -> str:
        return self.label.text()


class _Relay(QtCore.QObject):
    """Events from the client's thread -> `handler` on the GUI thread, in order.

    Like `SessionBridge.post`: a thread-safe queue plus an argument-free queued wake-up
    signal, so no Python object travels in a Qt event across threads.
    """

    _wake = QtCore.Signal()

    def __init__(self, handler: Callable[[object], None], parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self._handler = handler
        self._items: deque[object] = deque()
        self._lock = threading.Lock()
        self._scheduled = False
        self.closed = False
        self._wake.connect(self._drain, QtCore.Qt.ConnectionType.QueuedConnection)

    def put(self, event: object) -> None:
        """Any thread."""
        with self._lock:
            if self.closed:
                return
            self._items.append(event)
            wake, self._scheduled = not self._scheduled, True
        if wake:
            with contextlib.suppress(RuntimeError):  # the dock is gone
                self._wake.emit()

    def _drain(self) -> None:
        with self._lock:
            items = list(self._items)
            self._items.clear()
            self._scheduled = False
        for item in items:
            if self.closed:
                return
            self._handler(item)

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self._items.clear()


class AgentController(QtCore.QObject):
    """The dock's agent session: see the module docstring."""

    status_changed = QtCore.Signal()

    def __init__(self, app: AppController, window: MainWindow, chat: ChatWidget) -> None:
        super().__init__(chat)
        self.setObjectName("agent-controller")
        self.app = app
        self.window = window
        self.chat = chat
        self.view = chat.view
        self.adapter = ChatAdapter(chat)
        self.backend = DockBackend(self)
        self.relay = _Relay(self._on_event, self)
        from datacook import __version__

        self.client = acpclient.AcpClient(
            self.relay.put,
            mcp_factory=self._mcp_server,
            client_version=__version__,
        )
        self.phase = "off"
        """off (not started), starting, connected (no session), session, ended."""
        self.agent_name: str | None = None
        self.agent_version = ""
        self.tools: str | None = None
        self.transports: frozenset[str] = frozenset()
        self.pending: list[str] = []
        """Messages sent before the session was ready."""
        self.cards: list[BatchCard] = []
        self._batches = 0
        self._turn = 0
        """Prompts sent (the current or last turn's number)."""
        self._turn_open = False
        """A prompt of ours runs: its batches share a card."""
        self.history = agenthistory.HistoryStore(agenthistory.default_folder())
        self.conversation: agenthistory.Conversation | None = None
        """The live conversation's record (from its first message; continued: the old one)."""
        self._recorder: agenthistory.Recorder | None = None
        self._history_key: str | None = None
        self._resume: agenthistory.Conversation | None = None
        """A conversation to continue: the next session is `session/resume` of it."""
        self._opening = False
        """A session was asked for and the agent did not answer yet: `pending` waits for it."""
        self.listed: dict[str, frozenset[str]] = {}
        """The running agent's saved sessions per folder (`session/list`)."""
        self.confirm_clear: Callable[[int], bool] = self._confirm_clear
        """Hook: ask before deleting the project's history (the number of conversations)."""
        self._cwd: pathlib.Path | None = None
        self._http: Any = None
        """The "Serve to agents" server, when the agent gets the tools over HTTP."""
        self._watching = False
        self._agent = self._agent_key(app.state.settings)
        self.session_id: str | None = None
        """The chat's session: updates of another (an old one) are dropped."""
        self._closing = False
        self._cancel_timer = QtCore.QTimer(self)
        self._cancel_timer.setSingleShot(True)
        self._cancel_timer.timeout.connect(self._cancel_timeout)
        chat.submitted.connect(self.submit)
        chat.stop_requested.connect(self.cancel)
        self.view.permission_selected.connect(self._on_permission)
        app.commands.undo_stack.indexChanged.connect(self._refresh_cards)
        app.state.settings_changed.connect(self._on_settings)
        app.closing.connect(self.shutdown)
        app.project_reset.connect(self._on_project)

    # --- tools ------------------------------------------------------------------------------
    def _mcp_server(self) -> Any:
        from datacook.mcp.server import create_server

        return create_server(self.backend)

    # --- user actions -------------------------------------------------------------------------
    def submit(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.view.add_message("user", text)
        self.chat.set_suggestions([])
        if agentconfig.parse_choice(self.app.state.settings.agent) is None:
            self.view.add_message(
                "system", str(_("Choose an agent first (the agent button above)."))
            )
            return
        self._turn += 1
        self._turn_open = True
        self.chat.set_state("running")
        if self.phase == "session":
            self._record_user(text)
            self.client.prompt(text)
            return
        self.pending.append(text)
        if self.phase in ("off", "ended"):
            self.start()
        elif self.phase == "connected" and not self._opening:
            self._open_session()

    def start(self) -> None:
        """Start the chosen agent (the session follows when it is connected)."""
        settings = self.app.state.settings
        name = agentconfig.choice_name(settings) or "?"
        self.agent_name = name
        self.phase = "starting"
        self.status_changed.emit()
        self._cwd = self.cwd()

        async def resolve() -> agentconfig.Launch:
            return await agentconfig.launch(settings)

        self.client.connect(resolve, self._cwd, name=name)

    def cancel(self) -> None:
        self.pending.clear()
        if self.phase != "session":  # still starting: nothing to cancel, stop it
            self.stop_agent()
            return
        self.client.cancel()
        self._cancel_timer.start(CANCEL_GRACE_MS)

    def _leave_session(self) -> None:
        """The chat leaves its session (new chat, other project): idle, nothing pending."""
        if self.phase == "session":
            if self.chat.get_state() != "idle":
                self.client.cancel()
            self.client.close_session()
            self.phase = "connected"
        self.session_id = None
        self.tools = None
        if self._resume is not None:  # its answer is dropped; a new session is taken over
            self._opening = False
        self._resume = None
        self._watch_http(False)
        self.pending.clear()
        self._cancel_timer.stop()
        self._end_turn()
        self.chat.set_state("idle")
        self.status_changed.emit()

    def _stopped(self, text: str) -> None:
        """The agent is being ended (its `Ended` event is ignored): say so, go idle."""
        self.client.disconnect()
        self.phase = "ended"
        self.session_id = None
        self.tools = None
        self._resume = None
        self.listed.clear()
        self._end_conversation()  # its session ends with the agent: the next one is new
        self._watch_http(False)
        self.pending.clear()
        self._cancel_timer.stop()
        self._end_turn()
        self.chat.set_state("idle")
        self.view.add_message("system", text)
        self.status_changed.emit()

    def new_chat(self) -> None:
        self._clear_chat()
        self.welcome()
        self.status_changed.emit()

    def _clear_chat(self) -> None:
        """Leave the session and empty the chat (the conversation's record ends)."""
        self._leave_session()
        self._close_cards(str(_("Chat closed")))
        self._end_conversation()
        self.cards.clear()
        self.view.clear()
        self.adapter.reset()
        self.chat.set_state("idle")

    def stop_agent(self) -> None:
        """End the agent process (the next message starts it again)."""
        if self.phase in ("off", "ended"):
            return
        self._stopped(str(_("The agent was stopped.")))

    def shutdown(self) -> None:
        """The window closes: end the agent and the client's thread."""
        self._closing = True  # events still queued must not start anything (HTTP server)
        self._end_conversation()
        with contextlib.suppress(RuntimeError, TypeError):  # the stack goes with the app
            self.app.commands.undo_stack.indexChanged.disconnect(self._refresh_cards)
        self.relay.close()
        self.client.close(pump=QtCore.QCoreApplication.processEvents)
        self.backend.close()
        self.phase = "off"

    def cwd(self) -> pathlib.Path:
        """The session's folder: the project's, else the first data file's, else home."""
        project = getattr(self.window, "project", None)
        path = getattr(project, "path", None)
        if path is not None:
            return pathlib.Path(path).absolute().parent
        session = cast("Session", self.app.session)
        for node in session.nodes():
            file = getattr(node.record.params, "path", None)
            if isinstance(file, str) and file:
                folder = pathlib.Path(file).expanduser().absolute().parent
                if folder.is_dir():
                    return folder
        return pathlib.Path.home()

    # --- events -------------------------------------------------------------------------------
    def _on_event(self, event: object) -> None:
        if self._closing:
            return
        match event:
            case acpclient.Starting():
                self.phase = "starting"
            case acpclient.Connected():
                self.phase = "connected"
                self.agent_name = event.agent
                self.agent_version = event.version
                self.transports = event.transports
                self.listed.clear()
                if agent := self.app.state.settings.agent:
                    self.history.agent_seen(agent, event.version)
                    if event.can_resume is False:  # a v1 agent says so up front
                        self.history.set_no_resume(agent, event.version)
                self.view.set_role_name("assistant", event.agent)
                self._open_session()
                if event.can_list is not False:
                    self.client.list_sessions(self.cwd())
            case acpclient.SessionsListed():
                if event.session_ids:  # empty: none, or not supported (v1): unknown
                    old = self.listed.get(event.cwd, frozenset())
                    self.listed[event.cwd] = old | event.session_ids
            case acpclient.ResumeFailed():
                self.resume_failed(event)
            case acpclient.SessionStarted():
                resume = self._resume
                wanted = resume.session_id if resume is not None else None
                if event.session_id != wanted and (event.resumed or wanted):
                    self.client.close_session(event.session_id)  # left meanwhile
                    return
                self._opening = False
                self.phase = "session"
                self.session_id = event.session_id
                self.adapter.sessions += 1
                self.tools = event.tools
                cwd = str(self._cwd) if self._cwd is not None else None
                if cwd in self.listed:  # the list is from the start: ours since count too
                    self.listed[cwd] = self.listed[cwd] | {event.session_id}
                if event.resumed:
                    self._resume = None
                    self.separator(_("Continued: the agent remembers this conversation"))
                if self.conversation is not None:
                    self.conversation.session_id = event.session_id
                    self.conversation.agent_name = self.agent_name or ""
                    self._save()
                self._watch_http(event.tools == "http")
                self.chat.set_commands(dict(event.commands))
                if event.tools is None:
                    self.view.add_message(
                        "system",
                        str(
                            _(
                                "{agent} cannot use DataCook's tools (it takes neither "
                                "MCP-over-ACP nor HTTP MCP servers): it can only chat, not "
                                "change the project."
                            )
                        ).format(agent=self.agent_name),
                    )
                pending, self.pending = self.pending, []
                for text in pending:
                    self._record_user(text)  # now: it goes to this session
                    self.client.prompt(text)
                self.chat.set_state("running" if pending else "idle")
            case acpclient.AuthRequired():
                self._opening = False
                self.chat.set_state("idle")
                self.auth_card(event)
            case acpclient.LoggedIn():
                self.view.add_message("system", str(_("Logged in.")))
                if self.phase != "session":
                    self._open_session()
            case acpclient.Update():
                if event.session_id != self.session_id:
                    return  # an old session's (new chat, other project)
                update = event.update
                idle = update.session_update == "state_update" and update.state == "idle"
                if idle:
                    self._cancel_timer.stop()
                self.adapter.apply(update)
                self._record_update(update)
                if idle:
                    self._end_turn()
            case acpclient.PermissionAsked():
                if event.request.session_id != self.session_id:
                    self.client.answer(event.request_id, None)
                    return
                self.permission(event)
            case acpclient.PermissionClosed():
                entry = f"permission:{event.request_id}"
                if entry in self.view:
                    card = self.view.get_widget(entry)
                    if isinstance(card, PermissionCard) and not card.is_resolved():
                        card.set_cancelled()
            case acpclient.Failed():
                self.failed(event)
            case acpclient.Ended():
                self.ended(event)
        self.status_changed.emit()

    def _open_session(self) -> None:
        self._opening = True
        http: tuple[str, dict[str, str]] | None = None
        if "acp" not in self.transports and "http" in self.transports:
            http = self._http_server()
        resume = self._resume
        if resume is not None and resume.session_id:
            self._cwd = pathlib.Path(resume.cwd) if resume.cwd else self.cwd()
            self.client.resume_session(
                resume.session_id, self._cwd, http=http, system_prompt=SYSTEM_PROMPT
            )
            return
        self._cwd = self.cwd()
        self.client.open_session(self._cwd, http=http, system_prompt=SYSTEM_PROMPT)

    def _http_server(self) -> tuple[str, dict[str, str]] | None:
        """The in-app HTTP MCP server ("Serve to agents"), started if needed."""
        from datacook.app import agentserver

        indicator = self.window.widgets.get("agents")
        if not isinstance(indicator, agentserver.AgentIndicator):
            return None
        server = indicator.server
        if not server.running and not agentserver.start(server):
            return None
        self._http = server
        return server.url, {"Authorization": f"Bearer {server.token}"}

    def _watch_http(self, on: bool) -> None:
        """Cards for the batches that come in over the HTTP server while our session uses it.

        (Another agent connected to "Serve to agents" at the same time gets cards too.)
        """
        server = self._http
        if server is None or on == self._watching:
            return
        if on:
            server.committed.connect(self.batch_committed)
        else:
            with contextlib.suppress(RuntimeError, TypeError):
                server.committed.disconnect(self.batch_committed)
        self._watching = on

    def failed(self, event: acpclient.Failed) -> None:
        name = self.agent_name or "?"
        match event.stage:
            case "start":
                title = str(_("{agent} did not start")).format(agent=name)
                self.error_card(title, event.text + output_text(event.stderr), restart=True)
                self.pending.clear()
            case "session":
                title = str(_("{agent} could not start a chat")).format(agent=name)
                self.error_card(title, event.text, restart=False)
                self._opening = False
                self.pending.clear()
            case "login":
                self.view.add_message(
                    "system", str(_("Login failed: {error}")).format(error=event.text)
                )
            case _:
                self.view.add_message(
                    "system", str(_("The agent did not take it: {error}")).format(error=event.text)
                )
        self._end_turn()
        self.chat.set_state("idle")

    def ended(self, event: acpclient.Ended) -> None:
        if event.expected:
            return  # we stopped it (`_stopped` said so) or restarted it
        was = self.phase
        self.phase = "ended"
        self.session_id = None
        self.tools = None
        self._resume = None
        self.listed.clear()
        self._end_conversation()  # its session ends with the agent: the next one is new
        self._watch_http(False)
        self.pending.clear()
        self._end_turn()
        self.chat.set_state("idle")
        self._cancel_timer.stop()
        if was == "starting":
            return  # it never started: `Failed` said why
        title = str(_("{agent} stopped")).format(agent=self.agent_name or "?")
        text = ""
        if event.exit_code is not None:
            text = str(_("Exit code {code}.")).format(code=event.exit_code)
        self.error_card(title, (text + output_text(event.stderr)).strip(), restart=True)

    # --- cards --------------------------------------------------------------------------------
    def welcome(self) -> None:
        """The first card while the chat is empty: what the dock does, the agent to choose."""
        if agentconfig.parse_choice(self.app.state.settings.agent) is None:
            card = ChatCard(
                str(_("Chat with an AI agent")),
                str(
                    _(
                        "An agent works on this project with DataCook's tools: you see every "
                        "step it adds and keep or undo it. Choose an agent from the ACP "
                        "registry, or add your own."
                    )
                ),
                icon="mdi.robot-outline",
            )
            button = card.add_action(str(_("Choose agent…")), self.choose_agent, primary=True)
            button.setObjectName("agent-choose")
            self.view.add_card(card, id="welcome")
            return
        self.chat.set_suggestions([
            str(_("Describe this table")),
            str(_("Sum a column per group")),
            str(_("Find rows with missing values")),
        ])

    def choose_agent(self) -> None:
        dock = self.parent()
        while dock is not None and not isinstance(dock, AgentChat):
            dock = dock.parent()
        if isinstance(dock, AgentChat):
            dock.show_setup()

    def error_card(self, title: str, text: str, *, restart: bool) -> ChatCard:
        card = ChatCard(title, text, icon="mdi.alert-circle-outline")
        card.setObjectName("agent-error")
        if restart:

            def again() -> None:
                card.set_resolved(str(_("Restarted")))
                self.start()

            card.add_action(str(_("Start again")), again, primary=True)
        card.add_action(str(_("Choose agent…")), self.choose_agent)
        self.view.add_card(card)
        return card

    def auth_card(self, event: acpclient.AuthRequired) -> ChatCard:
        name = self.agent_name or "?"
        text = event.message
        terminal = [m for m in event.methods if m.kind == "terminal"]
        for method in terminal:
            text += "\n\n" + str(_("{method}: run `{command}` in a terminal.")).format(
                method=method.name,
                command=method.command or method.name,
            )
        card = ChatCard(
            str(_("{agent} needs a login")).format(agent=name), text, icon="mdi.account-key"
        )
        card.setObjectName("agent-auth")
        for method in event.methods:
            if method.kind != "agent":
                continue

            def login(method_id: str = method.method_id) -> None:
                card.set_resolved(str(_("Logging in…")))
                self.client.login(method_id)

            button = card.add_action(method.name, login, primary=True)
            if method.description:
                button.setToolTip(method.description)
        if not any(m.kind == "agent" for m in event.methods):

            def retry() -> None:
                card.set_resolved(str(_("Trying again…")))
                self._open_session()

            card.add_action(str(_("Try again")), retry, primary=True)
        self.view.add_card(card)
        return card

    def permission(self, event: acpclient.PermissionAsked) -> None:
        request = event.request
        subject: Any = request.subject if is_set(request.subject) else None
        description = request.description if is_set(request.description) else ""
        match getattr(subject, "type", None):
            case "tool_call":
                self.adapter.tool_call(subject.tool_call)
            case "command":
                description = f"{description or ''}\n\n```\n{subject.command}\n```".strip()
        options = [(o.option_id, o.name, o.kind) for o in request.options]
        self.view.add_permission_request(
            request.title,
            options,
            id=f"permission:{event.request_id}",
            description=description or "",
        )
        self.chat.set_state("requires_action")

    def _on_permission(self, entry: str, option_id: str) -> None:
        if entry.startswith("permission:"):
            self.client.answer(entry.removeprefix("permission:"), option_id)
            self.chat.set_state("running")

    # --- agent batches: Keep / Undo -------------------------------------------------------------
    def batch_committed(self, applied: Sequence[Edit], command: QtGui.QUndoCommand) -> None:
        """An agent batch went onto the undo stack (GUI thread): the turn's Keep / Undo card."""
        turn = self._turn if self._turn_open else None
        last = self.cards[-1] if self.cards else None
        if turn is not None and last is not None and last.turn == turn and last.state == "open":
            last.commands.append(command)
            last.edits.extend(applied)
            self._describe(last)
            self._card_changed(last)
            return
        card = ChatCard("", "", icon="mdi.source-branch")
        self._batches += 1
        card.setObjectName(f"agent-batch-{self._batches}")
        entry = BatchCard(card, command, applied, turn)
        keep = card.add_action(str(_("Keep")), lambda: self.keep(entry), primary=True)
        keep.setObjectName("agent-keep")
        undo = card.add_action(str(_("Undo")), lambda: self.undo(entry))
        undo.setObjectName("agent-undo")
        undo.setToolTip(str(_("Undo these changes (and later agent changes after them)")))
        self._describe(entry)
        self.cards.append(entry)
        self.view.add_card(card, id=f"batch-{self._batches}")
        self._card_changed(entry)

    def _describe(self, entry: BatchCard) -> None:
        """The card's title and text from all its batches' edits."""
        session = cast("Session", self.app.session)
        registry = session.registry
        names: list[str] = []
        for edit in entry.edits:
            node = session.get(edit.node_id)
            if node is None:
                continue
            title = str(registry[node.op_id].title) if node.op_id in registry else node.op_id
            names.append(node.name or title)
        if all(isinstance(e, edits.AddStep) for e in entry.edits):
            added = len({e.node_id for e in entry.edits})
            title = (
                str(_("Agent added a step"))
                if added == 1
                else str(_("Agent added {count} steps")).format(count=added)
            )
        else:
            count = len({e.node_id for e in entry.edits})
            title = (
                str(_("Agent changed a step"))
                if count == 1
                else str(_("Agent changed {count} steps")).format(count=count)
            )
        entry.card.set_title(title)
        entry.card.set_text(", ".join(dict.fromkeys(names)))

    def keep(self, entry: BatchCard) -> None:
        entry.kept = True
        entry.state = "kept"
        entry.card.set_resolved(str(_("Kept")))
        self._card_changed(entry)

    def _index(self, command: QtGui.QUndoCommand) -> int | None:
        stack = self.app.commands.undo_stack
        return next((i for i in range(stack.count()) if stack.command(i) is command), None)

    def _applied(self, entry: BatchCard) -> list[int]:
        """Stack indices of the card's batches that are applied now."""
        top = self.app.commands.undo_stack.index()
        return [i for c in entry.commands if (i := self._index(c)) is not None and i < top]

    def undo(self, entry: BatchCard) -> bool:
        """Undo the turn's batches (and agent batches on top); not past a change of the user."""
        stack = self.app.commands.undo_stack
        applied = self._applied(entry)
        if not applied:
            self._refresh_cards()
            return False
        lowest = min(applied)
        ours = {id(c) for card in self.cards for c in card.commands}
        for i in range(lowest + 1, stack.index()):
            if id(stack.command(i)) not in ours:
                entry.card.set_note(
                    str(_("Changes made after it are in the way: undo them first (Edit > Undo)."))
                )
                return False
        stack.setIndex(lowest)  # newest first; `indexChanged` resolves the cards ("Undone")
        self._refresh_cards()
        return True

    def _refresh_cards(self, *_args: object) -> None:
        for entry in self.cards:
            if entry.state != "closed" and self._refresh_card(entry):
                self._card_changed(entry)

    def _refresh_card(self, entry: BatchCard) -> bool:
        """The card's state from its batches on the undo stack; whether it changed."""
        card = entry.card
        total = len(entry.commands)
        on_stack = [i for c in entry.commands if (i := self._index(c)) is not None]
        applied = len(self._applied(entry))
        before = entry.state
        if not on_stack and entry.state != "undone":
            # an applied command only leaves the stack when it is cleared (new project)
            card.set_resolved(str(_("Project closed")))
            entry.state = "closed"
        elif applied == total:
            if entry.state in ("undone", "partial"):
                # Keep / Undo again: the user decides anew about the redone changes
                card.reopen(str(_("Redone (Edit > Redo)")))
                entry.kept = False
                entry.state = "open"
        elif applied == 0:
            if entry.state != "undone":
                if entry.kept:
                    card.set_resolved(str(_("Kept, then undone (Edit > Undo)")))
                else:
                    card.set_resolved(str(_("Undone")))
                entry.state = "undone"
        else:
            text = str(_("Partly undone (Edit > Undo): {count} of {total} changes")).format(
                count=total - applied, total=total
            )
            if card.get_note() == text:
                return False
            if entry.kept:
                card.set_resolved(text)
            else:
                card.reopen(text)  # Undo undoes the rest, Keep keeps it
            entry.state = "partial"
            return True
        return entry.state != before

    def _close_cards(self, note: str) -> None:
        for entry in self.cards:
            if entry.state in ("open", "partial") and not entry.kept:
                entry.card.set_resolved(note)
            if entry.state != "closed":
                entry.state = "closed"
                self._card_changed(entry)

    def _card_changed(self, entry: BatchCard) -> None:
        """Record the card in the conversation's history."""
        if self._recorder is None:
            return
        card = entry.card
        note = card.get_note()
        self._recorder.card(card.objectName(), card.get_title(), card.get_text(), note)
        self._save()

    # --- history --------------------------------------------------------------------------------
    def _end_turn(self) -> None:
        if self._turn_open:
            self._turn_open = False
            self._save()

    def history_key(self) -> str:
        """This project's key in the history (`agenthistory.project_key`)."""
        project = getattr(self.window, "project", None)
        return agenthistory.project_key(getattr(project, "path", None), self.cwd())

    def keeps_history(self) -> bool:
        return self.app.state.settings.agent_history

    def _record_user(self, text: str) -> None:
        if not self.keeps_history():
            return  # nothing recorded, also not in memory
        if self.conversation is None:
            settings = self.app.state.settings
            self.conversation = agenthistory.Conversation(
                agent=settings.agent,
                agent_name=self.agent_name or agentconfig.choice_name(settings) or "",
                session_id=self.session_id,
                cwd=str(self.cwd()),
            )
            self._recorder = agenthistory.Recorder(self.conversation)
            self._history_key = self.history_key()
        assert self._recorder is not None
        self._recorder.user(text)
        self._save()

    def _record_update(self, update: Any) -> None:
        recorder = self._recorder
        if recorder is None:
            return
        match update.session_update:
            case "agent_message_chunk" | "agent_message":
                ref = self.adapter.entry("agent", update.message_id)
            case "tool_call_update":
                ref = self.adapter.entry("tool", update.tool_call_id)
            case _:
                ref = ""
        recorder.update(update, ref)

    def _save(self) -> None:
        conversation, key = self.conversation, self._history_key
        if conversation is None or key is None or not self.keeps_history():
            return
        self.history.save(key, conversation)

    def _end_conversation(self) -> None:
        self._save()
        self.conversation = None
        self._recorder = None
        self._history_key = None

    def project_path_changed(self, *_args: object) -> None:
        """The project was saved under a (new) name: its open conversation goes with it."""
        old, conversation = self._history_key, self.conversation
        if old is None or conversation is None:
            return
        new = self.history_key()
        if new != old and self.keeps_history():
            self.history.move(old, new, conversation.id)
        self._history_key = new

    def conversations(self) -> list[agenthistory.Conversation]:
        """This project's earlier conversations, newest first (not the live one)."""
        live = self.conversation.id if self.conversation is not None else None
        return [c for c in self.history.load(self.history_key()) if c.id != live]

    def can_continue(self, conversation: agenthistory.Conversation) -> bool:
        """Whether the agent chosen now can continue it (`session/resume`; see the module doc)."""
        agent = self.app.state.settings.agent
        if conversation.agent != agent or not conversation.session_id:
            return False
        if self.history.no_resume(agent):
            return False
        if conversation.cwd and not pathlib.Path(conversation.cwd).is_dir():
            return False
        listed = self.listed.get(conversation.cwd)
        # an empty list: no sessions, or the agent cannot list them (v1): unknown, try it
        return not listed or conversation.session_id in listed

    def open_conversation(self, conversation: agenthistory.Conversation) -> None:
        """History menu: continue the conversation, or show it above a fresh session."""
        self._clear_chat()
        self.show_transcript(conversation)
        if conversation.title:
            self.chat.set_title(conversation.title)
        if not self.can_continue(conversation):
            self.separator(_("Earlier conversation, the agent doesn't remember it"))
            self.status_changed.emit()
            return
        # the record goes on; the next session is a `session/resume` of it
        if self.keeps_history():
            self.conversation = conversation
            self._recorder = agenthistory.Recorder(conversation)
            self._history_key = self.history_key()
        self._resume = conversation  # the header says "starting…" meanwhile
        if self.phase == "connected":
            self._open_session()
        elif self.phase in ("off", "ended"):
            self.start()
        self.status_changed.emit()

    def resume_failed(self, event: acpclient.ResumeFailed) -> None:
        """The agent cannot continue it: shown read-only, a fresh session instead."""
        resume = self._resume
        if resume is None or resume.session_id != event.session_id:
            return  # a resume the chat left meanwhile
        agent = self.app.state.settings.agent
        if event.unsupported and agent:
            self.history.set_no_resume(agent, self.agent_version)
        self._resume = None
        self._end_conversation()  # a fresh record for the fresh session
        self.separator(_("Earlier conversation, the agent doesn't remember it"))
        logger.info("agent dock: resume failed: %s", event.text)
        self._open_session()

    def show_transcript(self, conversation: agenthistory.Conversation) -> None:
        """An earlier conversation's entries in the chat (they do nothing)."""
        prefix = f"history/{conversation.id}"
        name = conversation.agent_name or None
        for i, entry in enumerate(conversation.entries):
            entry_id = f"{prefix}/{i}"
            match entry.kind:
                case "user":
                    self.view.add_message("user", entry.text, id=entry_id)
                case "assistant":
                    self.view.add_message("assistant", entry.text, id=entry_id, name=name)
                case "tool":
                    status = entry.status or "completed"
                    if status in ("pending", "in_progress", "running"):
                        status = "cancelled"  # it never finished
                    self.view.add_tool_call(
                        entry.title or str(_("Tool call")), id=entry_id, status=status
                    )
                case "card":
                    card = ChatCard(entry.title, entry.text, icon="mdi.source-branch")
                    card.setObjectName("agent-history-card")
                    card.set_resolved(entry.status or str(_("Chat closed")))
                    self.view.add_card(card, id=entry_id)
        self.view.flush()

    def separator(self, text: object) -> None:
        self.view.add_card(HistorySeparator(str(text)))

    def set_keep_history(self, on: bool) -> None:
        """Off: the live conversation is no longer recorded (on again: from the next message)."""
        self.app.state.update_settings(agent_history=bool(on))
        if not on:
            self.conversation = None
            self._recorder = None
            self._history_key = None

    def clear_history(self) -> bool:
        """Delete this project's history (asks first); the agent's own copies where it can."""
        key = self.history_key()
        stored = self.history.load(key)
        if not stored or not self.confirm_clear(len(stored)):
            return False
        agent = self.app.state.settings.agent
        ids = [c.session_id for c in stored if c.session_id and c.agent == agent]
        if ids and self.phase in ("connected", "session"):
            self.client.delete_sessions([i for i in ids if i != self.session_id])
        self.history.clear(key)
        if self._resume is not None and self._resume.session_id in ids:
            self._resume = None  # a resume still on its way: not of a deleted conversation
            self._opening = False
            if self.phase == "connected" and self.pending:  # they waited for it
                self._open_session()
        if self.conversation is not None:  # the live one starts again from here
            self.conversation = None
            self._recorder = None
            self._history_key = None
        self.status_changed.emit()
        return True

    def _confirm_clear(self, count: int) -> bool:
        parent = self.chat.window()
        text = str(
            _(
                "Delete the {count} saved conversations of this project? The agent may keep "
                "its own copy of them."
            )
        ).format(count=count)
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            parent, str(_("Clear history")), text, buttons.Yes | buttons.No, buttons.No
        )
        return answer == buttons.Yes

    # --- app changes --------------------------------------------------------------------------
    def _on_project(self) -> None:
        """File > New / Open: the session ends, the next message starts one in the new folder."""
        self._close_cards(str(_("Project closed")))
        had_session = self.phase == "session"
        self._leave_session()
        self._end_conversation()
        if had_session:
            self.view.add_message(
                "system", str(_("Another project: your next message starts a new chat."))
            )

    @staticmethod
    def _agent_key(settings: Any) -> tuple[str | None, object, object]:
        """The choice, a custom agent's definition, the environment policy (edits restart)."""
        parsed = agentconfig.parse_choice(settings.agent)
        custom = None
        if parsed is not None and parsed[0] == agentconfig.CUSTOM:
            custom = settings.custom_agents.get(parsed[1])
        return settings.agent, custom, agentconfig.env_policy(settings)

    def _on_settings(self, settings: Any) -> None:
        key = self._agent_key(settings)
        if key == self._agent:
            return
        policy_only = key[:2] == self._agent[:2]  # only the environment changed
        self._agent = key
        if not policy_only:
            self._end_conversation()  # its record names the agent that had it
            self._resume = None
            if self._agent[0] and self._agent[1] is not None:  # a custom agent was edited
                self.history.set_no_resume(self._agent[0], None)
        self.agent_name = agentconfig.choice_name(settings)
        if "welcome" in self.view and settings.agent:
            self.view.remove("welcome")
            self.welcome()
        if self.phase not in ("off", "ended"):
            if not self.agent_name:
                text = _("No agent chosen: the agent was stopped.")
            elif policy_only:
                text = _("{agent}'s settings changed: it starts again with your next message.")
            else:
                text = _("Switched to {agent}: it starts with your next message.")
            self._stopped(str(text).format(agent=self.agent_name))
        self.status_changed.emit()

    def _cancel_timeout(self) -> None:
        self._end_turn()
        if self.chat.get_state() != "idle":
            self.chat.set_state("idle")
            self.view.add_message("system", str(_("The agent did not confirm the stop.")))

    def status_text(self) -> str:
        match self.phase:
            case "starting":
                return str(_("starting…"))
            case "connected":
                return str(_("connected"))
            case "session":
                return {
                    "acp": str(_("tools over MCP-over-ACP")),
                    "http": str(_("tools over HTTP")),
                }.get(self.tools or "", str(_("no tools")))
            case "ended":
                return str(_("stopped"))
        return ""


def output_text(lines: Sequence[str], count: int = 8) -> str:
    """The agent's last stderr lines as a Markdown block ("" without any)."""
    if not lines:
        return ""
    block = "\n".join(line.rstrip() for line in lines[-count:])
    return "\n\n" + str(_("Its last output:")) + f"\n\n```\n{block}\n```"


def placeholder() -> str:
    return str(_("Ask the agent about this table…"))


def renderer() -> MarkdownRenderer:
    """Comrak (extra `markdown`) or Qt's own parser ("Copy" comes from the view, translated)."""
    try:
        return ComrakRenderer()
    except ImportError:
        return QtMarkdownRenderer()


class ElidedLabel(QtWidgets.QLabel):
    """A one-line label that elides its text to its width."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred
        )

    def set_full_text(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._elide()

    def full_text(self) -> str:
        return self._full

    def _elide(self) -> None:
        metrics = self.fontMetrics()
        self.setText(
            metrics.elidedText(self._full, QtCore.Qt.TextElideMode.ElideRight, self.width())
        )

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._elide()


class AgentChat(QtWidgets.QWidget):
    """The dock widget: header (agent, status, History, New chat, Stop agent) + the chat."""

    def __init__(self, app: AppController, window: MainWindow) -> None:
        super().__init__(window)
        self.setObjectName("agent-chat")
        self.app = app
        self.window_ = window
        self.chat = ChatWidget(
            self, renderer=renderer(), placeholder_text=placeholder(), translate=translate
        )
        self.chat.setObjectName("agent-chat-widget")
        self.view = self.chat.view
        self.controller = AgentController(app, window, self.chat)
        self.setup_dialog: QtWidgets.QDialog | None = None

        self.agent_button = QtWidgets.QToolButton(self)
        self.agent_button.setObjectName("agent-button")
        self.agent_button.setAutoRaise(True)
        self.agent_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.agent_button.clicked.connect(self.show_setup)
        self.status = ElidedLabel(self)
        self.status.setObjectName("agent-status-text")
        palette = self.status.palette()
        palette.setColor(
            QtGui.QPalette.ColorRole.WindowText,
            palette.color(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.WindowText),
        )
        self.status.setPalette(palette)
        self.history_menu = QtWidgets.QMenu(self)
        self.history_menu.setObjectName("agent-history-menu")
        self.history_menu.aboutToShow.connect(self.fill_history_menu)
        self.history_button = QtWidgets.QToolButton(self)
        self.history_button.setObjectName("agent-history")
        self.history_button.setAutoRaise(True)
        self.history_button.setMenu(self.history_menu)
        self.history_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.new_button = QtWidgets.QToolButton(self)
        self.new_button.setObjectName("agent-new-chat")
        self.new_button.setAutoRaise(True)
        self.new_button.clicked.connect(self.controller.new_chat)
        self.stop_button = QtWidgets.QToolButton(self)
        self.stop_button.setObjectName("agent-stop")
        self.stop_button.setAutoRaise(True)
        self.stop_button.clicked.connect(self.controller.stop_agent)
        with contextlib.suppress(Exception):  # an icon font missing must not stop the app
            self.agent_button.setIcon(iconprovider.get_icon("mdi.robot-outline"))
            self.history_button.setIcon(iconprovider.get_icon("mdi.history"))
            self.new_button.setIcon(iconprovider.get_icon("mdi.chat-plus-outline"))
            self.stop_button.setIcon(iconprovider.get_icon("mdi.power"))
        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(4, 2, 4, 0)
        header.setSpacing(2)
        header.addWidget(self.agent_button)
        header.addWidget(self.status, 1)
        header.addWidget(self.history_button)
        header.addWidget(self.new_button)
        header.addWidget(self.stop_button)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.chat, 1)
        self.view.link_activated.connect(self._open_link)
        self.controller.status_changed.connect(self.refresh)
        app.state.language_changed.connect(self.retranslate)
        self.controller.welcome()
        self.retranslate()

    def retranslate(self, *_args: object) -> None:
        self.history_button.setToolTip(str(_("Earlier conversations of this project")))
        self.new_button.setToolTip(str(_("New chat")))
        self.stop_button.setToolTip(
            str(_("Stop the agent (it starts again with your next message)"))
        )
        self.chat.retranslate()  # prettyqt's own texts (roles, statuses, "Copy", ...)
        self.chat.set_placeholder_text(placeholder(), base=True)  # stays across states
        self.view.set_role_name("system", "DataCook")
        self.refresh()

    def refresh(self, *_args: object) -> None:
        controller = self.controller
        name = controller.agent_name or agentconfig.choice_name(self.app.state.settings)
        self.agent_button.setText(name or str(_("Choose agent…")))
        tip = str(_("Agent: choose or set up"))
        settings = self.app.state.settings
        if (
            agentconfig.is_local(settings, settings.agent)
            and agentconfig.env_policy(settings).own_login
        ):
            tip += "\n" + str(_("Uses the agent's own login (API keys are not passed)"))
        self.agent_button.setToolTip(tip)
        self.status.set_full_text(controller.status_text())
        self.stop_button.setEnabled(controller.phase in ("starting", "connected", "session"))

    def fill_history_menu(self) -> None:
        """The project's conversations: Continue (the agent can) / Show (read only)."""
        menu = self.history_menu
        menu.clear()
        controller = self.controller
        conversations = controller.conversations()[:HISTORY_MENU_ENTRIES]
        resumable = [c for c in conversations if controller.can_continue(c)]
        others = [c for c in conversations if c not in resumable]
        if resumable:
            menu.addSection(str(_("Continue with {agent}")).format(agent=self._agent_name()))
            for conversation in resumable:
                self._history_action(conversation, "mdi.play-circle-outline", resume=True)
        if others:
            menu.addSection(str(_("Show (the agent doesn't remember it)")))
            for conversation in others:
                self._history_action(conversation, "mdi.history", resume=False)
        if not conversations:
            empty = menu.addAction(str(_("No earlier conversations")))
            empty.setEnabled(False)
        menu.addSeparator()
        keep = menu.addAction(str(_("Keep chat history")))
        keep.setObjectName("agent-history-keep")
        keep.setCheckable(True)
        keep.setChecked(controller.keeps_history())
        keep.setToolTip(
            str(
                _(
                    "Keep this project's conversations on this computer (texts and tool "
                    "names, no table data)"
                )
            )
        )
        keep.toggled.connect(controller.set_keep_history)
        clear = menu.addAction(str(_("Clear history of this project…")))
        clear.setObjectName("agent-history-clear")
        clear.setEnabled(bool(controller.history.load(controller.history_key())))
        clear.triggered.connect(controller.clear_history)
        menu.setToolTipsVisible(True)

    def _agent_name(self) -> str:
        return self.controller.agent_name or agentconfig.choice_name(self.app.state.settings) or "?"

    def _history_action(
        self, conversation: agenthistory.Conversation, icon: str, *, resume: bool
    ) -> QtGui.QAction:
        when = QtCore.QDateTime.fromSecsSinceEpoch(int(conversation.updated.timestamp()))
        date = QtCore.QLocale().toString(when.toLocalTime(), QtCore.QLocale.FormatType.ShortFormat)
        label = conversation.label() or str(_("(no message)"))
        if len(label) > HISTORY_LABEL_CHARS:
            label = label[: HISTORY_LABEL_CHARS - 1] + "…"
        action = self.history_menu.addAction(f"{date} · {label}")
        action.setObjectName(f"agent-history-{conversation.id}")
        with contextlib.suppress(Exception):
            action.setIcon(iconprovider.get_icon(icon))
        agent = conversation.agent_name or "?"
        tip = (
            str(_("Continue this conversation with {agent}"))
            if resume
            else str(_("Show this conversation with {agent} (read only)"))
        )
        action.setToolTip(tip.format(agent=agent))
        action.triggered.connect(lambda: self.controller.open_conversation(conversation))
        return action

    def show_setup(self) -> QtWidgets.QDialog:
        from datacook.app.widgets.agentsetup import AgentSetupDialog

        if self.setup_dialog is None:
            self.setup_dialog = AgentSetupDialog(self.app, self.window())
        dialog = self.setup_dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _open_link(self, url: str) -> None:
        # web links only: a link from the agent must not open (run) a local or UNC file
        if url.startswith(("http://", "https://")):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))
