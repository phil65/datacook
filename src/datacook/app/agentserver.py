"""Serve to agents: the open session as an MCP server (streamable HTTP on 127.0.0.1).

File > "Serve to agents…" starts it and shows how to connect (URL, token, a `claude mcp add`
line and a JSON config to copy); the status bar shows it while it runs (click: the same
dialog, with Stop). The tools are the headless server's (`datacook.mcp`) on an
`AppBackend`:

- tool calls run on the server's threads; changes to the tree run on the GUI thread
  (`bridge.post`, the worker waits), so the Steps tree and the Code dock show them live;
- an agent's batch is one step on the undo stack ("Agent: Filter rows, …"): the user can
  undo it like their own. While a batch computes (after its edits ran, before the push) its
  steps are already in the tree; a failing batch removes them again. If the user changes
  these steps or adds one after them in that moment, the batch goes onto the undo stack
  before the user's change and stays, also if it fails (the agent is told);
- `tree` / `inspect` tell the agent the user's selected step and column, and steps the agent
  adds go after the selected step unless it names others; the app selects the agent's new
  step only while the user looks at its line (the selected step is one of its inputs);
- the agent cannot open or close projects, and code from a file that the user has not
  approved stays blocked; "Agents may run code" (`AppSettings.agent_code`) switches custom
  code steps and the console tools off;
- the console tools (`app/agentconsole.py`) run code in the Console dock, visibly.

Every request needs `Authorization: Bearer <token>` (`AppSettings.agent_token`, made once);
the server also checks Host / Origin (no DNS rebinding from a web page).
"""

import asyncio
import contextlib
from dataclasses import dataclass
import hmac
import importlib.util
import json
import logging
import pathlib
import secrets
import socket
import sys
import threading
from typing import TYPE_CHECKING, Any, cast
lazy import concurrent.futures

from prettyqt import iconprovider
from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.app import trust as app_trust
from datacook.app.uimodules import DockSpec
from datacook.engine.edits import AddStep, EditStep, RemoveSubtree
from datacook.engine.recipes import RecipeLibrary
from datacook.i18n import _
from datacook.mcp.backend import Backend, Selection


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from datacook.app.agentconsole import AgentConsole
    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.engine import Session
    from datacook.engine.edits import Edit
    from datacook.engine.plots import PlotData
    from datacook.engine.trust import CodeStep


logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
PATH = "/mcp"
SERVER_NAME = "datacook"
CALL_TIMEOUT = 60.0
"""Seconds a tool waits for the GUI thread (a modal dialog blocks the GUI)."""
START_TIMEOUT = 10.0
GRACEFUL_TIMEOUT = 1
"""Seconds open requests (an agent's SSE stream) get when the server stops."""


@dataclass
class _Batch:
    """An agent's batch whose steps are in the tree and compute."""

    applied: Sequence[Edit]
    label: str
    added: set[str]
    """The new steps."""
    steps: set[str]
    """All steps it adds or changes."""
    kept: bool = False
    """It is on the undo stack, because a later change there needs its steps."""


class AppBackend(Backend):
    """The running app: changes on the GUI thread through the undo stack."""

    can_open_projects = False
    name = "app"

    def __init__(self, app: AppController, window: MainWindow) -> None:
        super().__init__()
        self.app = app
        self.window = window
        self.session = cast("Session", app.session)
        self.changed: Callable[[str], None] | None = None
        """Called on the GUI thread with the undo text of each committed batch."""
        self.committed: Callable[[Sequence[Edit], QtGui.QUndoCommand], None] | None = None
        """Called on the GUI thread with each committed batch and its undo command."""
        self._batch: _Batch | None = None
        self._console: AgentConsole | None = None
        self._console_lock = threading.Lock()
        self._pending: set[concurrent.futures.Future[Any]] = set()
        self._pending_lock = threading.Lock()
        self._closed = False

    def console(self) -> AgentConsole | None:
        """The Console dock (None if the window has none or the extra is missing)."""
        with self._console_lock:  # tool threads: one console object
            if self._console is None:
                from datacook.app.docks.console import ConsoleDock

                dock = self.window.widgets.get("console")
                if isinstance(dock, ConsoleDock) and dock.available:
                    from datacook.app.agentconsole import AgentConsole

                    self._console = AgentConsole(self, dock)
            return self._console

    def close(self) -> None:
        with self._pending_lock:
            self._closed = True
            pending = list(self._pending)
        for future in pending:
            future.cancel()
        with self._console_lock:
            console = self._console
        if console is not None:
            console.close()

    @property
    def allow_code(self) -> bool:
        return self.app.state.settings.agent_code

    def post(self, fn: Callable[[], object]) -> None:
        """Queue `fn` for the GUI thread without waiting (revert after a timed-out call)."""
        self.app.bridge.post(fn)

    def call[T](self, fn: Callable[[], T]) -> T:
        if QtCore.QThread.currentThread() is self.app.thread():
            return fn()
        future: concurrent.futures.Future[T] = concurrent.futures.Future()

        def run() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                future.set_result(fn())
            except BaseException as e:  # noqa: BLE001 - handed to the waiting thread
                future.set_exception(e)

        with self._pending_lock:
            if self._closed:
                msg = "DataCook is closing"
                raise RuntimeError(msg)
            self._pending.add(future)
        try:
            self.app.bridge.post(run)
            try:
                return future.result(timeout=CALL_TIMEOUT)
            except concurrent.futures.TimeoutError:
                if not future.cancel():
                    # `run()` already started on the GUI thread: cancelling has no effect,
                    # so wait for its outcome instead of reporting failure while it runs.
                    return future.result()
                msg = "DataCook is busy (a dialog is open?): try again"
                raise TimeoutError(msg) from None
        finally:
            with self._pending_lock:
                self._pending.discard(future)

    def begin(self, applied: Sequence[Edit], label: str) -> None:
        self._batch = _Batch(
            applied,
            label,
            added={e.node_id for e in applied if isinstance(e, AddStep)},
            steps={e.node_id for e in applied},
        )
        if self._on_push not in self.app.commands.before_push:
            self.app.commands.before_push.append(self._on_push)

    def _on_push(self, applied: Sequence[Edit]) -> None:
        """A change of the user (or of another agent) while the batch computes."""
        batch = self._batch
        if batch is None or batch.kept:
            return
        if any(
            e.node_id in batch.steps
            or (isinstance(e, AddStep) and batch.added.intersection(e.parents))
            or (isinstance(e, RemoveSubtree) and batch.steps & e.removed())
            for e in applied
        ):
            batch.kept = True  # first: `_push` comes back here
            self._push(batch.applied, batch.label)

    def _finish(self, applied: Sequence[Edit]) -> bool:
        """The batch ends; whether it is on the undo stack already."""
        batch = self._batch
        if batch is None or batch.applied is not applied:
            return False
        self._batch = None
        if self._on_push in self.app.commands.before_push:
            self.app.commands.before_push.remove(self._on_push)
        return batch.kept

    def discard(self, applied: Sequence[Edit]) -> bool:
        return not self._finish(applied) and super().discard(applied)

    def commit(self, applied: Sequence[Edit], label: str) -> None:
        """One undo step, unless the user removed every step of the batch meanwhile."""
        if self._finish(applied):
            return
        if all(
            isinstance(e, AddStep | EditStep) and e.node_id not in self.session for e in applied
        ):
            return
        self._push(applied, label)

    def _push(self, applied: Sequence[Edit], label: str) -> None:
        text = str(_("Agent: {steps}")).format(steps=label) if label else str(_("Agent changes"))
        command = self.app.commands.push_applied(applied, text)
        if self.changed is not None:
            self.changed(text)
        if self.committed is not None:
            self.committed(applied, command)

    def selection(self) -> Selection:
        state = self.app.state
        return self.call(lambda: Selection(state.current, state.column))

    def follow(self, node_id: str) -> None:
        current = self.app.state.current
        if current is None or current in {n.id for n in self.session.ancestors(node_id)}:
            self.app.state.current = node_id

    def approved(self, steps: Sequence[CodeStep]) -> bool:
        return app_trust.is_trusted(self.app.state.settings, steps)

    def recipe_library(self) -> RecipeLibrary:
        """The Recipes dock's library (the folder of the settings without the dock)."""
        library = getattr(getattr(self.window, "recipes", None), "library", None)
        if isinstance(library, RecipeLibrary):
            return library
        from datacook.app.docks.recipes import default_folder

        folder = self.app.state.settings.recipe_folder
        return RecipeLibrary(
            pathlib.Path(folder) if folder else default_folder(), self.session.registry
        )

    def recipes_changed(self) -> None:
        """The Recipes dock lists the agent's new recipe."""
        controller = getattr(self.window, "recipes", None)
        if controller is not None:
            controller.library_changed.emit()

    def plot_saved(self, node_id: str, index: int) -> None:
        """The Plot dock shows the agent's plot if it is on the user's current step."""
        from datacook.app.docks.plots import PlotDock

        dock = self.window.widgets.get("plots")
        if isinstance(dock, PlotDock) and self.app.state.current == node_id:
            dock.select_saved(index)

    def can_render_plots(self) -> bool:
        return importlib.util.find_spec("pyqtgraph") is not None or super().can_render_plots()

    def render_plot(self, data: PlotData, width: int, height: int) -> bytes:
        """The Plot dock's renderer (pyqtgraph) off screen on the GUI thread.

        pyqtgraph is imported there too (the first time, if the dock drew nothing yet).
        """
        if importlib.util.find_spec("pyqtgraph") is None:
            return super().render_plot(data, width, height)

        def render() -> bytes:
            from datacook.app.widgets.plotview import render_png

            return render_png(data, width, height)

        return self.call(render)

    def save_project(self, path: pathlib.Path) -> None:
        project = self.window.project
        current = getattr(project, "path", None)
        save_as = getattr(project, "save_as", None)
        if save_as is None or (current is not None and current.resolve() != path.resolve()):
            super().save_project(path)
            return
        if not self.call(lambda: save_as(path)):
            msg = "the app could not save it (see its Messages)"
            raise OSError(msg)


class TokenGuard:
    """ASGI middleware: HTTP requests need `Authorization: Bearer <token>`."""

    def __init__(self, app: Any, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            given = dict(scope.get("headers") or ()).get(b"authorization", b"")
            if not hmac.compare_digest(given, self.expected):
                body = json.dumps({"error": "missing or wrong token"}).encode()
                await send({
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"www-authenticate", b"Bearer"),
                    ],
                })
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def bind(port: int) -> socket.socket:
    """A listening socket on 127.0.0.1:`port`, or on a free port if that one is taken."""
    for candidate in dict.fromkeys((port, 0)):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform != "win32":  # POSIX: rebind despite TIME_WAIT (Windows: would share)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, candidate))
        except OSError:
            sock.close()
            continue
        sock.listen(16)
        sock.setblocking(False)
        return sock
    msg = f"no free port on {HOST}"
    raise OSError(msg)


class AgentServer(QtCore.QObject):
    """Runs the MCP server on a thread of its own (uvicorn + fastmcp's HTTP app)."""

    state_changed = QtCore.Signal()
    """Started or stopped."""
    changed = QtCore.Signal(str)
    """An agent's batch went onto the undo stack (its undo text)."""
    committed = QtCore.Signal(object, object)
    """(edits, undo command) of the same batch (the agent dock's Keep / Undo card)."""

    def __init__(self, app: AppController, window: MainWindow) -> None:
        super().__init__(window)
        self.setObjectName("agent-server")
        self.app = app
        self.window = window
        self.port: int | None = None
        self.last_change: str | None = None
        self._server: Any = None
        self._backend: AppBackend | None = None
        self._thread: threading.Thread | None = None
        app.closing.connect(self.stop)

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}{PATH}"

    @property
    def token(self) -> str:
        """The bearer token (made and saved in the settings on first use)."""
        token = self.app.state.settings.agent_token
        if not token:
            token = secrets.token_urlsafe(24)
            self.app.state.update_settings(agent_token=token)
        return token

    def start(self) -> None:
        """Start serving (raises OSError / ImportError: no port, fastmcp missing)."""
        if self.running:
            return
        import uvicorn

        from datacook.mcp.server import create_server

        backend = self._backend = AppBackend(self.app, self.window)
        backend.changed = self._on_changed
        backend.committed = self.committed.emit
        mcp = create_server(backend, name=SERVER_NAME)
        asgi = mcp.http_app(
            path=PATH,
            host_origin_protection=True,
            allowed_hosts=[HOST, "localhost"],
        )
        config = uvicorn.Config(
            TokenGuard(asgi, self.token),
            lifespan="on",
            log_config=None,
            log_level="warning",
            access_log=False,
            timeout_graceful_shutdown=GRACEFUL_TIMEOUT,
        )
        server = uvicorn.Server(config)
        sock = bind(self.app.state.settings.agent_port)
        try:
            self.port = sock.getsockname()[1]
            self._server = server

            def serve() -> None:
                try:
                    asyncio.run(server.serve(sockets=[sock]))
                except Exception:
                    logger.exception("agent server stopped")
                finally:
                    sock.close()

            self._thread = threading.Thread(target=serve, name="datacook-agents", daemon=True)
            self._thread.start()
        except BaseException:
            sock.close()
            raise
        deadline = QtCore.QDeadlineTimer(int(START_TIMEOUT * 1000))
        while not server.started and self._thread.is_alive() and not deadline.hasExpired():
            self._thread.join(0.02)
        if not server.started:
            self.stop()
            msg = "the agent server did not start (see the log)"
            raise OSError(msg)
        self.state_changed.emit()

    def stop(self) -> None:
        server, thread = self._server, self._thread
        if server is None:
            return
        self._server = self._thread = None  # a second stop() while this one waits: no-op
        server.should_exit = True
        if thread is not None:
            # the server thread may wait for the GUI thread (a tool call): keep it running;
            # open SSE streams end after the graceful timeout
            deadline = QtCore.QDeadlineTimer(int((GRACEFUL_TIMEOUT + 3) * 1000))
            while thread.is_alive() and not deadline.hasExpired():
                QtCore.QCoreApplication.processEvents()
                thread.join(0.02)
            if thread.is_alive():
                logger.warning("the agent server thread did not stop in time")
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self.state_changed.emit()

    def _on_changed(self, text: str) -> None:
        self.last_change = text
        self.changed.emit(text)

    # --- connect snippets ----------------------------------------------------------------
    def claude_command(self) -> str:
        return (
            f"claude mcp add --transport http {SERVER_NAME} {self.url} "
            f'--header "Authorization: Bearer {self.token}"'
        )

    def json_config(self) -> str:
        config = {
            "mcpServers": {
                SERVER_NAME: {
                    "type": "http",
                    "url": self.url,
                    "headers": {"Authorization": f"Bearer {self.token}"},
                }
            }
        }
        return json.dumps(config, indent=2)


class _Snippet(QtWidgets.QWidget):
    """A read-only text with a Copy button."""

    def __init__(self, name: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(name)
        self.text = QtWidgets.QPlainTextEdit(self)
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        self.text.setFont(font)
        self.copy = QtWidgets.QPushButton(self)
        self.copy.setObjectName(f"{name}-copy")
        self.copy.clicked.connect(self._copy)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.text, 1)
        layout.addWidget(self.copy, 0, QtCore.Qt.AlignmentFlag.AlignTop)

    def set_text(self, text: str, lines: int) -> None:
        self.text.setPlainText(text)
        metrics = self.text.fontMetrics()
        self.text.setFixedHeight(metrics.lineSpacing() * lines + 14)

    def _copy(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.text.toPlainText())


class AgentDialog(QtWidgets.QDialog):
    """How to connect an agent; Stop / Start; whether agents may add code steps."""

    def __init__(self, server: AgentServer, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("agent-dialog")
        self.server = server
        self.status = QtWidgets.QLabel(self)
        self.status.setObjectName("agent-status")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.claude_label = QtWidgets.QLabel(self)
        self.claude = _Snippet("agent-claude", self)
        self.json_label = QtWidgets.QLabel(self)
        self.json = _Snippet("agent-json", self)
        self.allow_code = QtWidgets.QCheckBox(self)
        self.allow_code.setObjectName("agent-allow-code")
        self.allow_code.setChecked(server.app.state.settings.agent_code)
        self.allow_code.toggled.connect(
            lambda on: server.app.state.update_settings(agent_code=bool(on))
        )
        self.toggle = QtWidgets.QPushButton(self)
        self.toggle.setObjectName("agent-toggle")
        self.toggle.clicked.connect(self._toggle)
        self.close_button = QtWidgets.QPushButton(self)
        self.close_button.clicked.connect(self.close)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.allow_code, 1)
        buttons.addWidget(self.toggle)
        buttons.addWidget(self.close_button)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 12)
        layout.addWidget(self.status)
        layout.addSpacing(6)
        layout.addWidget(self.claude_label)
        layout.addWidget(self.claude)
        layout.addWidget(self.json_label)
        layout.addWidget(self.json)
        layout.addStretch(1)
        layout.addLayout(buttons)
        server.state_changed.connect(self.refresh)
        server.app.state.language_changed.connect(self.refresh)
        self.resize(640, 420)
        self.refresh()

    def refresh(self, *_args: object) -> None:
        server = self.server
        self.setWindowTitle(str(_("Serve to agents")))
        self.claude_label.setText(str(_("Claude Code:")))
        self.json_label.setText(str(_("Other agents (MCP config, streamable HTTP):")))
        self.allow_code.setText(str(_("Agents may run code")))
        self.allow_code.setToolTip(
            str(
                _(
                    "Custom code steps and the console run Python on this computer. Code steps "
                    "of project files you have not approved stay blocked either way."
                )
            )
        )
        for snippet in (self.claude, self.json):
            snippet.copy.setText(str(_("Copy")))
        self.close_button.setText(str(_("Close")))
        running = server.running
        self.toggle.setText(str(_("Stop serving") if running else _("Start serving")))
        for widget in (self.claude_label, self.claude, self.json_label, self.json):
            widget.setVisible(running)
        if running:
            text = _(
                "Agents can now work on this project at {url}: they add steps you see in the "
                "Steps tree and the Code dock, and you can undo each of their changes. They see "
                "the step you select."
            )
            self.status.setText(str(text).format(url=server.url))
            self.claude.set_text(server.claude_command(), 3)
            self.json.set_text(server.json_config(), 11)
        else:
            self.status.setText(
                str(_("Not serving. Start to let agents (Claude Code, …) work on this project."))
            )

    def _toggle(self) -> None:
        if self.server.running:
            self.server.stop()
        else:
            start(self.server)


def start(server: AgentServer) -> bool:
    """Start serving; errors go to the Messages dock."""
    try:
        server.start()
    except ImportError as e:
        msg = _("Serving to agents needs the extra 'mcp' (datacook-app[mcp]): {error}")
        server.app.notify(str(msg).format(error=e), "error")
        return False
    except Exception as e:
        logger.exception("cannot start agent server")
        msg = _("Cannot serve to agents: {error}")
        server.app.notify(str(msg).format(error=e), "error")
        return False
    server.app.notify(str(_("Serving to agents at {url}")).format(url=server.url))
    return True


class AgentIndicator(QtWidgets.QToolButton):
    """Status bar: shown while the server runs; click: the connect dialog."""

    def __init__(self, server: AgentServer, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("agent-indicator")
        self.server = server
        self.dialog: AgentDialog | None = None
        self.setAutoRaise(True)
        self.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        with contextlib.suppress(Exception):  # an icon font missing must not stop the app
            self.setIcon(iconprovider.get_icon("mdi.robot-outline"))
        self.clicked.connect(self.show_dialog)
        server.state_changed.connect(self.refresh)
        server.changed.connect(self.refresh)
        server.app.state.language_changed.connect(self.refresh)
        self.hide()
        self.refresh()

    def refresh(self, *_args: object) -> None:
        server = self.server
        self.setVisible(server.running)
        if not server.running:
            return
        self.setText(str(_("Agents: port {port}")).format(port=server.port))
        tip = str(_("Serving to agents at {url}")).format(url=server.url)
        if server.last_change:
            tip += "\n" + str(_("Last change: {text}")).format(text=server.last_change)
        self.setToolTip(tip)

    def show_dialog(self) -> AgentDialog:
        if self.dialog is None:
            self.dialog = AgentDialog(self.server, self.window())
        self.dialog.refresh()
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
        return self.dialog


def create(app: AppController, window: MainWindow) -> QtWidgets.QWidget:
    return AgentIndicator(AgentServer(app, window))


def install(app: AppController, window: MainWindow) -> None:
    indicator = window.widgets.get("agents")
    if not isinstance(indicator, AgentIndicator):
        return
    action = QtGui.QAction(window)
    action.setObjectName("action-serve-agents")

    def retranslate(*_args: object) -> None:
        action.setText(str(_("Serve to agents…")))
        action.setToolTip(str(_("Let agents (Claude Code, …) build steps in this project")))

    def trigger() -> None:
        if not indicator.server.running:
            start(indicator.server)
        indicator.show_dialog()

    retranslate()
    action.triggered.connect(trigger)
    app.state.language_changed.connect(retranslate)
    window.menu("file").addAction(action)  # after Export (the project module's entries)


DOCKS = (DockSpec("agents", _("Agents"), "status", create),)
