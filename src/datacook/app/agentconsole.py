"""The Console dock for agents (`mcp.console.Console` on the app; Qt).

Tool calls run on the agent server's threads; everything that touches the console runs on
the GUI thread (`AppBackend.call`), the waiting happens on the tool's thread:

- the first use starts the console and raises its dock; later calls leave the dock alone;
- `run()` puts the code in the console's agent queue (`ConsoleView.run_agent`): it runs
  visibly under `# agent` once no other cell runs, the user's included; after the timeout
  a queued cell is taken out again (nothing ran), a running one is interrupted;
- `send()` computes the step's table on the tool's thread, writes it to shared memory and
  loads it like "Send step" (the console shows a `# agent: df = …` line; as `df` it is the
  table "Add as step" starts from).
"""

import copy
import threading
from typing import TYPE_CHECKING, Any

from prettyqt.widgets import activate_dock

from datacook import frameshare, kernel
from datacook.mcp.console import GRACE


if TYPE_CHECKING:
    from datacook.app.agentserver import AppBackend
    from datacook.app.docks.console import ConsoleDock
    from datacook.app.widgets.consoleview import ConsoleView
    from datacook.kernel import Execution


START_TIMEOUT = 60.0
"""Seconds the console may take to start (a loaded machine)."""
POLL = 0.05


class AgentConsole:
    def __init__(self, backend: AppBackend, dock: ConsoleDock) -> None:
        self.backend = backend
        self.dock = dock
        self.share = frameshare.FrameShare()
        self._raised = False
        self._closed = False
        self._lock = threading.Lock()

    # --- GUI thread ----------------------------------------------------------------------
    def _start(self) -> ConsoleView | None:
        dock = self.dock
        if not self._raised:
            self._raised = True
            qdock = self.backend.window.docks.get("console")
            if qdock is not None:
                activate_dock(qdock, focus=False)
        dock.start()
        return dock.view

    # --- tool threads --------------------------------------------------------------------
    def _view(self) -> ConsoleView:
        """The console, started and answering (waits on the calling thread)."""
        if self._closed:
            raise RuntimeError("the agent server stopped")
        view = self.backend.call(self._start)
        if view is None:
            msg = "the console cannot start here (the 'console' extra is missing)"
            raise RuntimeError(msg)
        waited = 0.0
        while not self.backend.call(lambda: view.is_ready):
            if not self.backend.call(lambda: view.is_running):
                msg = "the console process ended while starting (see the Console dock)"
                raise RuntimeError(msg)
            if waited > START_TIMEOUT or self._closed:
                msg = "the console did not start in time"
                raise TimeoutError(msg)
            threading.Event().wait(POLL)
            waited += POLL
        return view

    def run(self, code: str, timeout: float) -> Execution:
        view = self._view()
        execution = kernel.Execution(code)
        done = threading.Event()
        backend = self.backend
        backend.call(lambda: view.run_agent(execution, done.set, lambda: backend.allow_code))
        if not done.wait(timeout) and (
            self.backend.call(lambda: view.abandon_agent(execution)) == "interrupted"
        ):
            done.wait(GRACE)
        # a copy made on the GUI thread: a cell that ignores the interrupt keeps writing
        return self.backend.call(lambda: copy.deepcopy(execution))

    def send(self, node_id: str, name: str) -> Execution:
        frame = self.backend.session.materialize(node_id)
        view = self._view()
        execution = kernel.Execution(kernel.load_code("…", name))
        done = threading.Event()
        errors: list[str] = []

        def loaded(error: str) -> None:
            errors.append(error)
            done.set()

        with self._lock:  # one shared file at a time
            path = self.share.dump(frame)
            self.backend.call(lambda: view.load_table(path, name, loaded))
            if not done.wait(kernel_timeout()):
                frameshare.discard(path)
                execution.timed_out = True
                return execution
        execution.started = True
        if errors and errors[0]:
            execution.reply({"status": "error"})
            execution.error = {"ename": "SendError", "evalue": errors[0], "traceback": []}
            return execution
        execution.reply({"status": "ok"})
        rows, columns = frame.shape
        self.backend.call(lambda: self.dock.agent_sent(node_id, name, rows, columns))
        return execution

    def variables(self) -> list[dict[str, Any]]:
        view = self._view()
        replies: list[dict[str, Any]] = []
        done = threading.Event()

        def answered(content: dict[str, Any]) -> None:
            replies.append(content)
            done.set()

        self.backend.call(lambda: view.evaluate(kernel.VARIABLES_EXPRESSION, answered))
        if not done.wait(kernel_timeout()):
            msg = "the console did not answer in time (busy? console_interrupt)"
            raise TimeoutError(msg)
        return kernel.parse_variables(replies[0])

    def interrupt(self) -> None:
        def interrupt() -> None:
            view = self.dock.view
            if view is not None and view.is_running:
                view.interrupt_kernel()

        self.backend.call(interrupt)

    def restart(self) -> None:
        """A fresh kernel, also for one that hangs or never came up."""

        def restart() -> None:
            if self.dock.view is None:
                self._start()
            else:
                self.dock.restart()

        self.backend.call(restart)
        self._view()  # answering again

    def step_code(self) -> tuple[str | None, str]:
        def read() -> tuple[str | None, str]:
            view = self.dock.view
            return self.dock.sent_node, view.log_cells.step_code() if view is not None else ""

        return self.backend.call(read)

    def close(self) -> None:
        """The server stopped: no new requests; waiting ones end with their timeouts."""
        self._closed = True
        self.share.close()


def kernel_timeout() -> float:
    """Seconds to wait for a silent request (a table load, the variables)."""
    return 120.0
