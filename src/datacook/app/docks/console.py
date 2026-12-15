"""Console dock: try code on a step's table in IPython, then add it as a step.

- "Send step" gives the console the current step's table as `df`: written once to shared
  memory on the view pool (`frameshare`), mapped by the console's process. The console works
  on its own copy; nothing it does changes the step.
- "Add as step" opens a new "Custom code" step after the sent one, filled with the console
  code that changed something since (`consolelog`), as a normal preview: the user edits and
  applies it. The step runs the code again, so replay and script export keep working; no
  table ever comes back from the console.
- The console process starts when the dock is first shown or a step is sent, and ends with
  the window (`app.closing`).
- Needs the extra `console` (qtconsole, ipykernel); without it the dock says so.
"""

from dataclasses import dataclass
import importlib.util
import logging
from typing import TYPE_CHECKING

from prettyqt.qt import QtCore, QtGui, QtWidgets
from prettyqt.widgets import activate_dock

from datacook import frameshare
from datacook.app.actions import node_label
from datacook.app.consolelog import VAR
from datacook.app.slots import SlotState
from datacook.app.uimodules import DockSpec
from datacook.i18n import _


if TYPE_CHECKING:
    import concurrent.futures
    import pathlib

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.app.widgets.consoleview import ConsoleView


logger = logging.getLogger(__name__)

CONSOLE_SLOT = "console"
"""`JobRunner` slot of the job that writes the table to shared memory."""
STEP_OP = "custom_code"


@dataclass(frozen=True, slots=True)
class SentTable:
    node_id: str
    name: str
    rows: int
    columns: int


class ConsoleDock(QtWidgets.QWidget):
    """Send step / Add as step / Restart, a status line and the console."""

    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.app = app
        self.available = all(importlib.util.find_spec(m) for m in ("qtconsole", "ipykernel"))
        self.view: ConsoleView | None = None
        """Created on first use (importing qtconsole costs ~0.3 s)."""
        self._sending: SentTable | None = None
        """The table on its way to the console."""
        self._sent: SentTable | None = None
        """The table that is `df` in the console."""
        self._share: frameshare.FrameShare | None = None
        self._closed = False

        self.send_button = QtWidgets.QPushButton()
        self.send_button.setObjectName("console-send")
        self.add_button = QtWidgets.QPushButton()
        self.add_button.setObjectName("console-add")
        self.restart_button = QtWidgets.QPushButton()
        self.restart_button.setObjectName("console-restart")
        self.status = QtWidgets.QLabel()
        self.status.setObjectName("console-status")
        self.placeholder = QtWidgets.QLabel()
        self.placeholder.setObjectName("console-placeholder")
        self.placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.placeholder.setEnabled(False)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(8, 6, 8, 2)
        row.addWidget(self.send_button)
        row.addWidget(self.add_button)
        row.addWidget(self.status, 1)
        row.addWidget(self.restart_button)
        self._box = QtWidgets.QVBoxLayout(self)
        self._box.setContentsMargins(0, 0, 0, 0)
        self._box.setSpacing(4)
        self._box.addLayout(row)
        self._box.addWidget(self.placeholder, 1)

        self.send_button.clicked.connect(self.send)
        self.add_button.clicked.connect(self.add_step)
        self.restart_button.clicked.connect(self.restart)
        app.nodes.slot.state_changed.connect(self._update)
        app.state.language_changed.connect(self.retranslate)
        app.closing.connect(self.shutdown)
        self.retranslate()

    @property
    def sent_node(self) -> str | None:
        """The step whose table is `df` in the console."""
        return None if self._sent is None else self._sent.node_id

    # --- console process ---------------------------------------------------------------
    def start(self) -> None:
        """Create the console and start its process, if that has not happened yet."""
        if self.view is not None or not self.available or self._closed:
            return
        from datacook.app.widgets.consoleview import ConsoleView

        self.view = ConsoleView(self)
        self.view.hint = self._hint()
        self.view.table_loaded.connect(self._on_loaded)
        self.view.kernel_lost.connect(self._on_lost)
        self._box.replaceWidget(self.placeholder, self.view)
        self.placeholder.hide()
        self.setFocusProxy(self.view)
        self.view.start()
        self._update()

    def set_shown(self, shown: bool) -> None:
        """The dock became the visible tab (or was hidden)."""
        if shown:
            self.start()

    def restart(self) -> None:
        """A fresh console: its variables are gone (a table being written still arrives)."""
        if self.view is not None and not self._closed:
            self.view.restart()

    def _on_lost(self) -> None:
        self._sent = None
        self._update()

    def shutdown(self) -> None:
        """End the process and delete what is left in shared memory."""
        if self._closed:
            return
        self._closed = True
        self.app.jobs.cancel(CONSOLE_SLOT)
        if self.view is not None:
            self.view.table_loaded.disconnect(self._on_loaded)
            self.view.kernel_lost.disconnect(self._on_lost)
            self.view.stop()
        if self._share is not None:
            self._share.close()

    # --- step -> console ---------------------------------------------------------------
    def can_send(self) -> bool:
        slot = self.app.nodes.slot
        return self.available and slot.state == SlotState.READY and self._sending is None

    def send(self) -> None:
        """Make the current step's table `df` in the console."""
        slot = self.app.nodes.slot
        node = None if slot.node_id is None else self.app.session.get(slot.node_id)
        frame = slot.frame
        if not self.can_send() or node is None or frame is None:
            return
        self.start()
        self._sending = SentTable(node.id, node_label(self.app, node), *frame.shape)
        self._update()
        if self._share is None:
            self._share = frameshare.FrameShare()
        self.app.jobs.submit_view(CONSOLE_SLOT, self._share.dump, frame, on_done=self._on_written)

    def _on_written(self, future: concurrent.futures.Future[pathlib.Path]) -> None:
        try:
            path = future.result()
        except Exception as e:  # noqa: BLE001 - shown to the user (no space, unpicklable values)
            self._on_loaded(f"{type(e).__name__}: {e}")
            return
        assert self.view is not None
        self.view.load_table(path)

    def _on_loaded(self, error: str) -> None:
        if self._sending is None:
            return
        table, self._sending = self._sending, None
        if error:
            message = str(_("The table could not be sent to the console: {error}"))
            self.app.notify(message.format(error=error), "error", table.node_id)
        else:
            self._sent = table
        self._update()

    def agent_sent(self, node_id: str, name: str, rows: int, columns: int) -> None:
        """An agent loaded a step's table as `name`: a line in the console says so.

        As `df` it counts like "Send step" (the status line, "Add as step").
        """
        node = self.app.session.get(node_id)
        label = node_label(self.app, node) if node is not None else node_id
        if self.view is not None:
            text = _("# agent: {name} = {step} ({rows:,} rows, {columns:,} columns)")
            line = str(text).format(name=name, step=label, rows=rows, columns=columns)
            self.view._append_plain_text(line + "\n", before_prompt=True)
        if name == VAR:
            self._sent = SentTable(node_id, label, rows, columns)
            self._update()

    # --- console -> step ---------------------------------------------------------------
    def add_step(self) -> bool:
        """Open a custom code step with the console's code; False if there is none."""
        if self.view is None or self.sent_node is None:
            return False
        if self.sent_node not in self.app.session:
            self.app.notify(_("The step sent to the console was deleted."), "warning")
            return False
        code = self.view.log_cells.step_code()
        if not code:
            self.app.notify(
                _("Nothing to add: the console has not changed the table since it was sent."),
                "warning",
            )
            return False
        self.app.state.current = self.sent_node
        self.app.preview.start_add(STEP_OP, (self.sent_node,), prefill={"code": code})
        return True

    # --- look --------------------------------------------------------------------------
    def _update(self, _state: object = None) -> None:
        """Buttons and status line."""
        self.send_button.setEnabled(self.can_send())
        self.add_button.setEnabled(self._sent is not None)
        self.restart_button.setEnabled(self.view is not None)
        text = ""
        if (table := self._sending) is not None:
            text = str(_("Sending {name}…")).format(name=table.name)
        elif (table := self._sent) is not None:
            text = str(_("df = {name} ({rows:,} rows, {columns:,} columns)")).format(
                name=table.name, rows=table.rows, columns=table.columns
            )
        self.status.setText(text)

    def _hint(self) -> str:
        return str(_('"Send step" makes the table of the current step available as df.')) + "\n\n"

    def retranslate(self, _language: object = None) -> None:
        self.send_button.setText(str(_("Send step")))
        self.send_button.setToolTip(
            str(_("Make the table of the current step available as df in the console."))
        )
        self.add_button.setText(str(_("Add as step")))
        self.add_button.setToolTip(
            str(_("New step with the console code that changed df (you can edit it first)."))
        )
        self.restart_button.setText(str(_("Restart")))
        self.restart_button.setToolTip(str(_("Start a fresh console; its variables are lost.")))
        self.placeholder.setText(
            ""
            if self.available
            else str(
                _('Install the "console" extra (pip install "datacook-app[console]") to use it.')
            )
        )
        if self.view is not None:
            self.view.hint = self._hint()
        self._update()


def create(app: AppController, window: MainWindow) -> QtWidgets.QWidget:
    return ConsoleDock(app)


DOCKS = (DockSpec("console", _("Console"), "bottom", create, tabify_with="code"),)


class SendAction(QtGui.QAction):
    """Steps menu and step context menu: send the current step, show the console."""

    def __init__(self, console: ConsoleDock, dock: QtWidgets.QDockWidget) -> None:
        super().__init__(dock)
        self.setObjectName("console-send-action")
        self.console = console
        self.dock = dock
        self.triggered.connect(self._run)
        console.app.nodes.slot.state_changed.connect(self._update)
        console.app.state.language_changed.connect(self._update)
        self._update()

    def _run(self) -> None:
        activate_dock(self.dock)
        self.console.send()

    def _update(self, _value: object = None) -> None:
        self.setText(str(_("Send to console")))
        self.setEnabled(self.console.can_send())


def install(app: AppController, window: MainWindow) -> None:
    console, dock = window.widgets["console"], window.docks["console"]
    assert isinstance(console, ConsoleDock)
    dock.visibilityChanged.connect(console.set_shown)
    action = SendAction(console, dock)
    window.menu("steps").addAction(action)
    extra = getattr(window.widgets.get("nodetree"), "extra_actions", None)
    if extra is not None:
        extra.append(action)
