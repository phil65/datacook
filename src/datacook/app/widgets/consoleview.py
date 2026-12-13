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
"""

import pathlib
import shutil
import sys
import tempfile
from typing import TYPE_CHECKING, Any

from jupyter_client.kernelspec import KernelSpec
from prettyqt.qt import QtCore, QtGui
from qtconsole.manager import QtKernelManager
from qtconsole.rich_jupyter_widget import RichJupyterWidget

from datacook import frameshare
from datacook.app import style
from datacook.app.consolelog import VAR, CellLog
from datacook.i18n import _


if TYPE_CHECKING:
    from prettyqt.qt import QtWidgets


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


_PROMPT = {True: "#6ea8fe", False: "#1f5fa8"}
"""Input prompt color on a dark / light background."""
_DARK_ANSI = {1: "#f07178", 2: "#8bd49c", 4: "#6ea8fe", 5: "#c792ea", 6: "#5fc9d8"}
"""Text colors of tracebacks and help readable on a dark background (qtconsole's own are
`darkred`, `darkblue`, …): red, green, blue, magenta, cyan."""


class _KernelManager(QtKernelManager):
    """Always the application's own interpreter, whatever kernels the user has installed."""

    @property
    def kernel_spec(self) -> KernelSpec:
        return KernelSpec(
            argv=[
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
                "--IPKernelApp.exec_lines=import numpy as np",
                "--IPKernelApp.exec_lines=import pandas as pd",
            ],
            display_name="DataCook",
            language="python",
        )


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
        self._waiting: list[pathlib.Path] = []
        """Tables to load once the kernel is up."""
        self._loading: dict[str, pathlib.Path] = {}
        """Request id -> table the kernel has not taken yet."""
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
        options: dict[str, Any] = {}
        if sys.platform != "win32":
            options = {"transport": "ipc", "ip": str(self._dir / "k")}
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
        for path in lost:
            frameshare.discard(path)
        if lost:
            self.table_loaded.emit(str(_("the console process ended")))
        self.kernel_lost.emit()

    # --- tables ------------------------------------------------------------------------
    def load_table(self, path: pathlib.Path) -> None:
        """Set `df` from a `frameshare` file; `table_loaded` follows."""
        self.start()
        if not self._ready:
            self._waiting.append(path)
            return
        code = f"{VAR} = __import__('datacook.frameshare', fromlist=['load']).load({str(path)!r})"
        self._loading[self.kernel_client.execute(code, silent=True)] = path

    def _on_iopub(self, msg: dict[str, Any]) -> None:
        self.log_cells.feed(msg)

    def _on_shell(self, msg: dict[str, Any]) -> None:
        if msg["msg_type"] == "kernel_info_reply" and not self._ready:
            self._ready = True
            waiting, self._waiting = self._waiting, []
            for path in waiting:
                self.load_table(path)
            return
        request = msg["parent_header"].get("msg_id")
        path = self._loading.pop(request, None)
        if path is None:
            return
        content = msg["content"]
        match content["status"]:
            case "ok":
                self.log_cells.table_sent(request)
                self.table_loaded.emit("")
            case "aborted":  # a cell before it failed, which drops what was queued
                self.load_table(path)
            case _:
                frameshare.discard(path)
                self.table_loaded.emit(f"{content.get('ename')}: {content.get('evalue')}")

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
