"""The agent dock: chat with an ACP v2 agent that works on the open project.

Needs the extra `agents` (aclientp + prettyqt's chat widget); `docks/agentchat.py` registers
the dock and shows how to get the extra without it.

- `AgentChat` (the dock widget): a header (the agent: opens the setup dialog
  `widgets/agentsetup.py`; New chat; Stop agent) above prettyqt's `ChatWidget`.
- `AgentController`: the `acpclient.AcpClient` (agent process, ACP v2 over aclientp, its own
  asyncio thread) and what its events do in the chat (`ChatAdapter`). Events reach the GUI
  thread through a queue and a queued wake-up signal (`_Relay`), in order.
- `DockBackend`: DataCook's MCP tools (`datacook.mcp.create_server`) on the running app, served
  to the agent over MCP-over-ACP (fallback: the in-app HTTP server, `agentserver.py`). Each
  agent batch is one undo step; the dock adds a card for it ("Agent added 2 steps: …") with
  **Keep** (resolves the card) and **Undo** (undoes that batch through the undo stack; later
  agent batches on top of it go with it, a user change on top stops it), and the batch's
  last new step becomes the current one.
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

from datacook.app import acpclient, agentconfig
from datacook.app.agentserver import AppBackend
from datacook.engine import edits
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from prettyqt.custom_widgets.chat import MarkdownRenderer

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.engine import Session
    from datacook.engine.edits import Edit


logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You work inside DataCook, a desktop app for table analysis, next to the user. Use the \
`datacook` MCP tools: they work on the project the user has open. Every step you add shows up \
in the user's Steps tree and data view right away, and the user keeps or undoes each of your \
batches. "This table" is the step the user selected (`tree` and `inspect` name it). Prefer ops \
over custom code."""
"""Sent as the session's system prompt (append) when the agent supports one."""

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
            self.chat.set_placeholder_text(placeholder())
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
            self.chat.set_state(state)
            if state == "requires_action":
                self.chat.set_placeholder_text(str(_("Waiting for your answer above…")))
            else:
                self.chat.set_placeholder_text(placeholder())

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
    """Keep / Undo card of one agent batch (one command on the undo stack)."""

    def __init__(self, card: ChatCard, command: QtGui.QUndoCommand) -> None:
        self.card = card
        self.command = command
        self.state = "open"
        """open, kept, undone or closed (the project changed)."""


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
        self.tools: str | None = None
        self.transports: frozenset[str] = frozenset()
        self.pending: list[str] = []
        """Messages sent before the session was ready."""
        self.cards: list[BatchCard] = []
        self._batches = 0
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
        self.chat.set_state("running")
        if self.phase == "session":
            self.client.prompt(text)
            return
        self.pending.append(text)
        if self.phase in ("off", "ended"):
            self.start()
        elif self.phase == "connected":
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
        self._watch_http(False)
        self.pending.clear()
        self._cancel_timer.stop()
        self.chat.set_state("idle")
        self.chat.set_placeholder_text(placeholder())
        self.status_changed.emit()

    def _stopped(self, text: str) -> None:
        """The agent is being ended (its `Ended` event is ignored): say so, go idle."""
        self.client.disconnect()
        self.phase = "ended"
        self.session_id = None
        self.tools = None
        self._watch_http(False)
        self.pending.clear()
        self._cancel_timer.stop()
        self.chat.set_state("idle")
        self.chat.set_placeholder_text(placeholder())
        self.view.add_message("system", text)
        self.status_changed.emit()

    def new_chat(self) -> None:
        self._leave_session()
        self._close_cards(str(_("Chat closed")))
        self.cards.clear()
        self.view.clear()
        self.adapter.reset()
        self.chat.set_state("idle")
        self.welcome()
        self.status_changed.emit()

    def stop_agent(self) -> None:
        """End the agent process (the next message starts it again)."""
        if self.phase in ("off", "ended"):
            return
        self._stopped(str(_("The agent was stopped.")))

    def shutdown(self) -> None:
        """The window closes: end the agent and the client's thread."""
        self._closing = True  # events still queued must not start anything (HTTP server)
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
                self.transports = event.transports
                self.view.set_role_name("assistant", event.agent)
                self._open_session()
            case acpclient.SessionStarted():
                self.phase = "session"
                self.session_id = event.session_id
                self.adapter.sessions += 1
                self.tools = event.tools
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
                    self.client.prompt(text)
                self.chat.set_state("running" if pending else "idle")
            case acpclient.AuthRequired():
                self.chat.set_state("idle")
                self.auth_card(event)
            case acpclient.LoggedIn():
                self.view.add_message("system", str(_("Logged in.")))
                if self.phase != "session":
                    self._open_session()
            case acpclient.Update():
                if event.session_id != self.session_id:
                    return  # an old session's (new chat, other project)
                if event.update.session_update == "state_update" and event.update.state == "idle":
                    self._cancel_timer.stop()
                self.adapter.apply(event.update)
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
                        card.set_cancelled(str(_("Cancelled")))
            case acpclient.Failed():
                self.failed(event)
            case acpclient.Ended():
                self.ended(event)
        self.status_changed.emit()

    def _open_session(self) -> None:
        http: tuple[str, dict[str, str]] | None = None
        if "acp" not in self.transports and "http" in self.transports:
            http = self._http_server()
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
                self.pending.clear()
            case "login":
                self.view.add_message(
                    "system", str(_("Login failed: {error}")).format(error=event.text)
                )
            case _:
                self.view.add_message(
                    "system", str(_("The agent did not take it: {error}")).format(error=event.text)
                )
        self.chat.set_state("idle")

    def ended(self, event: acpclient.Ended) -> None:
        if event.expected:
            return  # we stopped it (`_stopped` said so) or restarted it
        was = self.phase
        self.phase = "ended"
        self.session_id = None
        self.tools = None
        self._watch_http(False)
        self.pending.clear()
        self.chat.set_state("idle")
        self.chat.set_placeholder_text(placeholder())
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
        self.chat.set_placeholder_text(str(_("Waiting for your answer above…")))

    def _on_permission(self, entry: str, option_id: str) -> None:
        if entry.startswith("permission:"):
            self.client.answer(entry.removeprefix("permission:"), option_id)
            self.chat.set_state("running")
            self.chat.set_placeholder_text(placeholder())

    # --- agent batches: Keep / Undo -------------------------------------------------------------
    def batch_committed(self, applied: Sequence[Edit], command: QtGui.QUndoCommand) -> None:
        """An agent batch went onto the undo stack (GUI thread): its Keep / Undo card."""
        session = cast("Session", self.app.session)
        registry = session.registry
        names: list[str] = []
        for edit in applied:
            node = session.get(edit.node_id)
            if node is None:
                continue
            title = str(registry[node.op_id].title) if node.op_id in registry else node.op_id
            names.append(node.name or title)
        added = sum(isinstance(e, edits.AddStep) for e in applied)
        if added == len(applied):
            title = (
                str(_("Agent added a step"))
                if added == 1
                else str(_("Agent added {count} steps")).format(count=added)
            )
        else:
            count = len({e.node_id for e in applied})
            title = (
                str(_("Agent changed a step"))
                if count == 1
                else str(_("Agent changed {count} steps")).format(count=count)
            )
        text = ", ".join(dict.fromkeys(names))
        card = ChatCard(title, text, icon="mdi.source-branch")
        self._batches += 1
        card.setObjectName(f"agent-batch-{self._batches}")
        entry = BatchCard(card, command)
        keep = card.add_action(str(_("Keep")), lambda: self.keep(entry), primary=True)
        keep.setObjectName("agent-keep")
        undo = card.add_action(str(_("Undo")), lambda: self.undo(entry))
        undo.setObjectName("agent-undo")
        undo.setToolTip(str(_("Undo these changes (and later agent changes after them)")))
        self.cards.append(entry)
        self.view.add_card(card, id=f"batch-{self._batches}")

    def keep(self, entry: BatchCard) -> None:
        entry.state = "kept"
        entry.card.set_resolved(str(_("Kept")))

    def _index(self, command: QtGui.QUndoCommand) -> int | None:
        stack = self.app.commands.undo_stack
        return next((i for i in range(stack.count()) if stack.command(i) is command), None)

    def undo(self, entry: BatchCard) -> bool:
        """Undo the batch (and agent batches on top of it); not past a change of the user."""
        stack = self.app.commands.undo_stack
        index = self._index(entry.command)
        if index is None or index >= stack.index():
            self._refresh_cards()
            return False
        ours = {id(card.command) for card in self.cards}
        for i in range(index + 1, stack.index()):
            if id(stack.command(i)) not in ours:
                entry.card.note_label.setText(
                    str(_("Changes made after it are in the way: undo them first (Edit > Undo)."))
                )
                entry.card.note_label.setVisible(True)
                return False
        stack.setIndex(index)  # `indexChanged` resolves the cards (this one: "Undone")
        self._refresh_cards()
        return True

    def _refresh_cards(self, *_args: object) -> None:
        stack = self.app.commands.undo_stack
        for entry in self.cards:
            if entry.state == "closed":
                continue
            index = self._index(entry.command)
            applied = index is not None and index < stack.index()
            card = entry.card
            if index is None and entry.state in ("open", "kept"):
                # an applied command only leaves the stack when it is cleared (new project)
                card.set_resolved(str(_("Project closed")))
                entry.state = "closed"
            elif not applied and entry.state in ("open", "kept"):
                if entry.state == "kept":
                    card.set_resolved(str(_("Kept, then undone (Edit > Undo)")))
                else:
                    card.set_resolved(str(_("Undone")))
                entry.state = "undone"
            elif applied and entry.state == "undone":
                card.set_resolved(str(_("Redone (Edit > Redo)")))
                entry.state = "kept"

    def _close_cards(self, note: str) -> None:
        for entry in self.cards:
            if entry.state == "open":
                entry.card.set_resolved(note)
            entry.state = "closed"

    # --- app changes --------------------------------------------------------------------------
    def _on_project(self) -> None:
        """File > New / Open: the session ends, the next message starts one in the new folder."""
        self._close_cards(str(_("Project closed")))
        had_session = self.phase == "session"
        self._leave_session()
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
    """Comrak (extra `markdown`) or Qt's own parser, with our "Copy" text."""
    copy_text = str(_("Copy"))
    try:
        return ComrakRenderer(copy_text=copy_text)
    except ImportError:
        return QtMarkdownRenderer(copy_text=copy_text)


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
    """The dock widget: header (agent, status, New chat, Stop agent) + the chat."""

    def __init__(self, app: AppController, window: MainWindow) -> None:
        super().__init__(window)
        self.setObjectName("agent-chat")
        self.app = app
        self.window_ = window
        self.chat = ChatWidget(self, renderer=renderer(), placeholder_text=placeholder())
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
            self.new_button.setIcon(iconprovider.get_icon("mdi.chat-plus-outline"))
            self.stop_button.setIcon(iconprovider.get_icon("mdi.power"))
        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(4, 2, 4, 0)
        header.setSpacing(2)
        header.addWidget(self.agent_button)
        header.addWidget(self.status, 1)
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
        self.new_button.setToolTip(str(_("New chat")))
        self.stop_button.setToolTip(
            str(_("Stop the agent (it starts again with your next message)"))
        )
        self.chat.set_placeholder_text(placeholder())
        self.view.jump_button.setText(str(_("Jump to latest")))
        self.view.set_role_name("user", str(_("You")))
        self.view.set_role_name("system", "DataCook")
        self.view.set_renderer(renderer())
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
