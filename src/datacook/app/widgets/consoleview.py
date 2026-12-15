"""IPython console in its own process (qtconsole; optional `console` extra).

`ConsoleView` is qtconsole's widget plus the kernel it talks to: a child process with the
application's Python environment, so a crash, an endless loop or a full memory there does
not touch the application.

- The connection goes through Unix sockets in a directory only the user can access (TCP on
  localhost, authenticated by a key, on Windows).
- The kernel ends with the application, also if that crashes (ipykernel watches its parent).
- `load_table()` sets `df` from a file of `datacook.frameshare`, as a hidden request in
  order with the user's cells: a busy kernel takes the table when its cell is done.
- `log` (`CellLog`) follows the kernel's messages: the code for "Add as step".
- Agents (`app/agentconsole.py`): `run_agent()` runs code visibly, as if typed, under a
  first line `# agent`; agent cells wait in a queue until no cell (the user's or an
  agent's) runs, and the user's half-typed input comes back afterwards. `evaluate()` asks
  the kernel silently (the variables list).
"""

import pathlib
import shutil
import tempfile
from typing import TYPE_CHECKING, Any

from jupyter_client.kernelspec import KernelSpec
from prettyqt.qt import QtCore, QtGui
from qtconsole.manager import QtKernelManager
from qtconsole.rich_jupyter_widget import RichJupyterWidget

from datacook import frameshare, kernel
from datacook.app import style
from datacook.app.consolelog import VAR, CellLog
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Callable

    from prettyqt.qt import QtWidgets

    type Loaded = Callable[[str], object]
    """Called with the error text of a table load ("" if it worked)."""


_STYLE = """
QPlainTextEdit, QTextEdit {{
    background-color: {base}; color: {text}; border: none;
    selection-background-color: {highlight}; selection-color: {highlighted_text};
}}
.error {{ color: #e05252; }}
.in-prompt {{ color: {accent}; }}
.in-prompt-number {{ font-weight: bold; }}
.out-prompt {{ color: {muted}; }}
.out-prompt-number {{ font-weight: bold; }}
"""


AGENT_POLL_MS = 50
"""How often queued agent cells look whether the user's cell is done."""

_PROMPT = {True: "#6ea8fe", False: "#1f5fa8"}
"""Input prompt color on a dark / light background."""
_DARK_ANSI = {1: "#f07178", 2: "#8bd49c", 4: "#6ea8fe", 5: "#c792ea", 6: "#5fc9d8"}
"""Text colors of tracebacks and help readable on a dark background (qtconsole's own are
`darkred`, `darkblue`, …): red, green, blue, magenta, cyan."""


class _KernelManager(QtKernelManager):
    """Always the application's own interpreter, whatever kernels the user has installed."""

    @property
    def kernel_spec(self) -> KernelSpec:
        return KernelSpec(argv=kernel.kernel_argv(), display_name="DataCook", language="python")


class ConsoleView(RichJupyterWidget):
    table_loaded = QtCore.Signal(str)
    """The kernel took the table of `load_table()`; the error text, empty if it worked."""
    kernel_lost = QtCore.Signal()
    """The kernel and its variables are gone (restart, crash, `exit`, stop)."""

    _dark: bool | None = None
    """The color scheme the console's colors were made for."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self.setObjectName("console-view")
        self.log_cells = CellLog()
        self.hint = ""
        """Shown above the first prompt of every kernel."""
        self._dir: pathlib.Path | None = None
        self._ready = False
        self._waiting: list[tuple[pathlib.Path, str, Loaded | None]] = []
        """Tables to load once the kernel is up: (file, variable, callback)."""
        self._loading: dict[str, tuple[pathlib.Path, str, Loaded | None]] = {}
        """Request id -> table the kernel has not taken yet."""
        self._agent_queue: list[
            tuple[kernel.Execution, Callable[[], object], Callable[[], bool]]
        ] = []
        self._agent: tuple[kernel.Execution, Callable[[], object]] | None = None
        """The agent cell running and its done callback."""
        self._agent_waiting = False
        """A check for the end of the user's cell is scheduled."""
        self._held_input: str | None = None
        """What the user was typing when agent cells took over (back once they are done)."""
        self._evaluating: dict[str, Callable[[dict[str, Any]], object]] = {}
        """Request id -> callback with the execute_reply content (`evaluate`)."""
        self._keep_text = False
        self.font = style.mono_font(10)
        self.enable_calltips = True
        self.exit_requested.connect(self.restart)  # `exit` typed in the console
        self._apply_colors()

    # --- kernel ------------------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self.kernel_manager is not None

    def start(self) -> None:
        """Start the kernel (returns at once, it is up after a second or two)."""
        if self.is_running:
            return
        self.banner = self.hint
        self._dir = pathlib.Path(tempfile.mkdtemp(prefix="datacook-console-"))
        options = kernel.connection_options(self._dir)
        manager = _KernelManager(
            connection_file=str(self._dir / "kernel.json"),
            autorestart=False,  # `_handle_kernel_died`: one way to start a kernel
            **options,
        )
        try:
            manager.start_kernel()
            client = manager.client()
            client.start_channels()
        except BaseException:
            manager.shutdown_kernel(now=True)
            self._remove_dir()
            raise
        client.iopub_channel.message_received.connect(self._on_iopub)
        client.shell_channel.message_received.connect(self._on_shell)
        self.kernel_manager = manager
        self.kernel_client = client

    def stop(self) -> None:
        """End the kernel process; its variables are lost."""
        manager, client = self.kernel_manager, self.kernel_client
        if manager is None:
            return
        client.iopub_channel.message_received.disconnect(self._on_iopub)
        client.shell_channel.message_received.disconnect(self._on_shell)
        self.kernel_client = None
        self.kernel_manager = None
        client.stop_channels()
        manager.shutdown_kernel(now=True)
        self._remove_dir()
        self._on_kernel_lost()

    def _remove_dir(self) -> None:
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def restart(self, *_args: object) -> None:
        self.stop()
        self.start()

    def restart_kernel(self, message: str = "", now: bool = False) -> None:
        """Qtconsole's shortcut and menu entry: a fresh kernel and an empty console."""
        self.restart()

    def _handle_kernel_died(self, since_last_heartbeat: float) -> None:
        """No heartbeat: start a new kernel if the process is gone, below the old output.

        Not if it never came up (broken environment, startup script): the next one would not
        either. "Restart" or sending a table tries again.
        """
        if self.kernel_manager is None or self.kernel_manager.is_alive():
            return
        if not self._ready:
            self.stop()
            self.append_stream(str(_("The console process ended while starting.")) + "\n")
            return
        self._keep_text = True
        try:
            self._kernel_restarted_message(died=True)
            self.restart()
        finally:
            self._keep_text = False

    def reset(self, clear: bool = False) -> None:
        super().reset(clear=clear and not self._keep_text)

    def _on_kernel_lost(self) -> None:
        """Stopped, restarted or crashed: forget its cells and what was sent to it."""
        self.log_cells.clear()
        self._ready = False
        lost = [*self._waiting, *self._loading.values()]
        self._waiting.clear()
        self._loading.clear()
        error = str(_("the console process ended"))
        for path, _name, on_done in lost:
            frameshare.discard(path)
            if on_done is not None:
                on_done(error)
        if any(on_done is None for _path, _name, on_done in lost):
            self.table_loaded.emit(error)
        agents = [(e, d) for e, d, _allowed in self._agent_queue]
        if self._agent is not None:
            agents.append(self._agent)
        self._agent_queue.clear()
        self._agent = None
        for execution, done in agents:
            execution.reply({"status": "aborted"})
            execution.error = {"ename": "KernelLost", "evalue": error, "traceback": []}
            done()
        evaluating, self._evaluating = self._evaluating, {}
        for callback in evaluating.values():
            callback({"status": "aborted"})
        self.kernel_lost.emit()

    # --- tables ------------------------------------------------------------------------
    def load_table(
        self, path: pathlib.Path, name: str = VAR, on_done: Loaded | None = None
    ) -> None:
        """Set `name` from a `frameshare` file; then `on_done(error)` or `table_loaded`."""
        self.start()
        if not self._ready:
            self._waiting.append((path, name, on_done))
            return
        request = self.kernel_client.execute(kernel.load_code(path, name), silent=True)
        self._loading[request] = (path, name, on_done)

    @property
    def is_ready(self) -> bool:
        """The kernel answered: requests run."""
        return self._ready

    def _on_iopub(self, msg: dict[str, Any]) -> None:
        self.log_cells.feed(msg)
        if self._agent is not None:
            execution = self._agent[0]
            execution.feed(msg)
            if execution.done and execution.idle:
                self._finish_agent()

    def _on_shell(self, msg: dict[str, Any]) -> None:
        if msg["msg_type"] == "kernel_info_reply" and not self._ready:
            self._ready = True
            waiting, self._waiting = self._waiting, []
            for path, name, on_done in waiting:
                self.load_table(path, name, on_done)
            QtCore.QTimer.singleShot(0, self._next_agent)
            return
        request = msg["parent_header"].get("msg_id")
        if msg["msg_type"] == "execute_reply":
            QtCore.QTimer.singleShot(0, self._next_agent)  # a cell ended: queued agent cells
        if (callback := self._evaluating.pop(request, None)) is not None:
            callback(msg["content"])
            return
        if self._agent is not None and request == self._agent[0].msg_id:
            execution = self._agent[0]
            execution.reply(msg["content"])
            if execution.idle:
                self._finish_agent()
            else:  # its last output may still be on the way (another channel)
                QtCore.QTimer.singleShot(2000, lambda e=execution: self._finish_agent(e))
            return
        loading = self._loading.pop(request, None)
        if loading is None:
            return
        path, name, on_done = loading
        content = msg["content"]
        match content["status"]:
            case "ok":
                if name == VAR:
                    self.log_cells.table_sent(request)
                if on_done is not None:
                    on_done("")
                else:
                    self.table_loaded.emit("")
            case "aborted":  # a cell before it failed, which drops what was queued
                self.load_table(path, name, on_done)
            case _:
                frameshare.discard(path)
                error = f"{content.get('ename')}: {content.get('evalue')}"
                if on_done is not None:
                    on_done(error)
                else:
                    self.table_loaded.emit(error)

    # --- agents ------------------------------------------------------------------------
    def run_agent(
        self,
        execution: kernel.Execution,
        on_done: Callable[[], object],
        allowed: Callable[[], bool] = lambda: True,
    ) -> None:
        """Run `execution.code` visibly (under `# agent`) once no cell runs; then `on_done`.

        `allowed()` is asked again when the cell's turn comes (the user may have switched
        agents' code off meanwhile): False drops it unrun.
        """
        self.start()
        self._agent_queue.append((execution, on_done, allowed))
        self._next_agent()

    def abandon_agent(self, execution: kernel.Execution) -> str:
        """The caller stops waiting: "cancelled", "interrupted" or "done".

        Queued: taken out ("cancelled"); running: the kernel is interrupted; else it ended
        meanwhile ("done"). One step on the GUI thread, so it never hits another cell.
        """
        for i, (queued, _done, _allowed) in enumerate(self._agent_queue):
            if queued is execution:
                del self._agent_queue[i]
                return "cancelled"
        if self._agent is not None and self._agent[0] is execution and not execution.done:
            execution.timed_out = True
            self.interrupt_kernel()
            return "interrupted"
        return "done"

    def agent_queue_length(self) -> int:
        return len(self._agent_queue) + (self._agent is not None)

    def _next_agent(self) -> None:
        if self._agent is not None or not self._agent_queue or not self._ready:
            return
        if self._executing or self._reading:  # the user's cell (or its input()) runs
            if not self._agent_waiting:
                self._agent_waiting = True
                QtCore.QTimer.singleShot(AGENT_POLL_MS, self._poll_agent)
            return
        execution, on_done, allowed = self._agent_queue.pop(0)
        if not allowed():
            execution.reply({"status": "aborted"})
            execution.error = {
                "ename": "NotAllowed",
                "evalue": "agents may not run code any more (switched off in the app)",
                "traceback": [],
            }
            on_done()
            self._next_agent()
            return
        if self._held_input is None:
            self._held_input = self.input_buffer
        requests = self._request_info["execute"]
        before = set(requests)
        self.execute(f"{kernel.AGENT_MARK}\n{execution.code}")
        started = set(requests) - before
        execution.msg_id = started.pop() if started else None
        self._agent = (execution, on_done)
        if execution.msg_id is None:  # cannot happen with a ready kernel; never hang
            execution.reply({"status": "aborted"})
            self._finish_agent()

    def _poll_agent(self) -> None:
        self._agent_waiting = False
        self._next_agent()

    def _finish_agent(self, execution: kernel.Execution | None = None) -> None:
        if self._agent is None or (execution is not None and self._agent[0] is not execution):
            return
        _execution, on_done = self._agent
        self._agent = None
        on_done()
        self._next_agent()
        self._restore_input()

    def _restore_input(self) -> None:
        """Give the user back what they were typing once the agent cells are done."""
        if self._agent is not None or self._held_input is None:
            return
        if self._executing:  # the prompt after the cell is not there yet
            QtCore.QTimer.singleShot(20, self._restore_input)
            return
        held, self._held_input = self._held_input, None
        if held and not self.input_buffer:
            self.input_buffer = held

    def evaluate(self, expression: str, on_done: Callable[[dict[str, Any]], object]) -> None:
        """Evaluate `expression` silently in the kernel; `on_done(execute_reply content)`."""
        if not self._ready:
            on_done({"status": "aborted"})
            return
        request = self.kernel_client.execute("", silent=True, user_expressions={"x": expression})
        self._evaluating[request] = on_done

    # --- look --------------------------------------------------------------------------
    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        # `_dark` is None while the widget is being built
        if event.type() == QtCore.QEvent.Type.PaletteChange and self._dark is not None:
            self._apply_colors()

    def _apply_colors(self) -> None:
        palette = QtGui.QGuiApplication.palette()
        role = QtGui.QPalette.ColorRole
        dark = palette.color(role.Base).lightness() < palette.color(role.Text).lightness()
        if dark == self._dark:
            return
        self._dark = dark
        self.style_sheet = _STYLE.format(
            base=palette.color(role.Base).name(),
            text=palette.color(role.Text).name(),
            highlight=palette.color(role.Highlight).name(),
            highlighted_text=palette.color(role.HighlightedText).name(),
            accent=_PROMPT[dark],
            muted=palette.color(role.PlaceholderText).name(),
        )
        self.syntax_style = "monokai" if dark else "default"  # also resets the ANSI colors
        if dark:
            self._ansi_processor.color_map.update(_DARK_ANSI)
