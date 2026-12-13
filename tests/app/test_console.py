"""Console dock: a step's table in a real IPython process, its code back as a step."""

import os
import pathlib
import signal
import sys

import pandas as pd
import psutil
import pytest

from datacook.app.docks import console as console_dock
from datacook.app.mainwindow import MainWindow
from datacook.engine.ops import sources
from tests.app.conftest import check_invariant, drain


pytest.importorskip("qtconsole")
pytest.importorskip("ipykernel")

START_TIMEOUT = 60_000
"""ms; a kernel needs 1-2 s, a loaded CI runner much longer."""


def _wait(qtbot, app, condition) -> None:
    def check() -> bool:
        drain(app)
        return bool(condition())

    qtbot.waitUntil(check, timeout=START_TIMEOUT)


def _root(app, fake, n: int = 5) -> str:
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}), name="raw")
    fake.put(root, pd.DataFrame({"a": range(n)}).convert_dtypes(dtype_backend="pyarrow"))
    drain(app)
    app.state.current = root
    drain(app)
    return root


@pytest.fixture
def dock(qtbot, app):
    widget = console_dock.ConsoleDock(app)
    qtbot.addWidget(widget)
    widget.resize(900, 400)
    widget.show()
    yield widget
    widget.shutdown()


def _run(qtbot, app, dock, code: str, *, error: bool = False) -> None:
    """Run a cell like the user does and wait until the log has seen its end."""
    cells = dock.view.log_cells._cells
    count = len(cells)
    _wait(qtbot, app, lambda: not dock.view._executing)
    dock.view.execute(code)
    _wait(qtbot, app, lambda: len(cells) > count and cells[-1].done)
    assert cells[-1].failed is error, dock.view._control.toPlainText()


def _pid(dock) -> int:
    return dock.view.kernel_manager.provisioner.pid


def test_send_a_step_and_add_the_code_as_a_step(qtbot, app, fake, dock) -> None:
    assert not dock.send_button.isEnabled()  # nothing selected
    root = _root(app, fake)
    assert dock.send_button.isEnabled()
    assert not dock.add_button.isEnabled()
    assert dock.view is None
    dock.send()
    assert not dock.send_button.isEnabled()  # one at a time
    _wait(qtbot, app, lambda: dock.sent_node == root)
    assert "raw" in dock.status.text()
    assert "5" in dock.status.text()
    check_invariant(app)
    assert not any(p for d in dock._share._dirs.values() for p in d.iterdir()) or (
        sys.platform == "win32"
    )

    assert not dock.add_step()  # nothing ran yet
    _run(qtbot, app, dock, "df.head(2)")
    _run(qtbot, app, dock, "assert str(df.dtypes['a']) == 'int64[pyarrow]' and len(df) == 5")
    _run(qtbot, app, dock, "df = df[df.a > limit]", error=True)
    _run(qtbot, app, dock, "df.loc[0, 'a'] = 10; df = df[df.a > 2]")
    assert app.nodes.slot.frame["a"].tolist() == [0, 1, 2, 3, 4]  # a copy of its own
    assert dock.add_step()
    spec = app.state.preview
    assert (spec.op_id, spec.inputs) == ("custom_code", (root,))
    assert dict(spec.prefill)["code"].endswith("df.loc[0, 'a'] = 10; df = df[df.a > 2]")
    assert "limit" not in dict(spec.prefill)["code"]
    app.preview.cancel()

    app.commands.remove_subtree(root)
    drain(app)
    messages: list = []
    app.message_posted.connect(messages.append)
    assert not dock.add_step()
    assert [m.level for m in messages] == ["warning"]


def test_a_failing_cell_does_not_lose_the_queued_table(qtbot, app, fake, dock) -> None:
    root = _root(app, fake)
    dock.start()
    _wait(qtbot, app, lambda: dock.view._ready)
    _wait(qtbot, app, lambda: not dock.view._executing)
    dock.view.execute("import time; time.sleep(1); 1 / 0")
    dock.send()
    _wait(qtbot, app, lambda: dock.sent_node == root)
    _run(qtbot, app, dock, "assert len(df) == 5")


def test_restart_and_crash_forget_the_table(qtbot, app, fake, dock) -> None:
    root = _root(app, fake)
    dock.send()
    _wait(qtbot, app, lambda: dock.sent_node == root)
    first = _pid(dock)
    dock.restart()
    assert dock.sent_node is None
    assert not dock.add_button.isEnabled()
    _wait(qtbot, app, lambda: not psutil.pid_exists(first))
    dock.send()
    _wait(qtbot, app, lambda: dock.sent_node == root)

    os.kill(_pid(dock), signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)
    _wait(qtbot, app, lambda: dock.sent_node is None)  # restarts by itself
    assert "Kernel died" in dock.view._control.toPlainText()
    _wait(qtbot, app, lambda: dock.view._ready)
    dock.send()
    _wait(qtbot, app, lambda: dock.sent_node == root)
    _run(qtbot, app, dock, "assert len(df) == 5")


def test_exit_gives_a_fresh_console(qtbot, app, dock) -> None:
    dock.start()
    _wait(qtbot, app, lambda: dock.view._ready and not dock.view._executing)
    first = _pid(dock)
    dock.view.execute("exit")
    _wait(qtbot, app, lambda: _pid(dock) != first and dock.view._ready)
    assert not psutil.pid_exists(first)


def test_a_kernel_that_cannot_start_is_not_restarted(qtbot, app, fake, dock, monkeypatch) -> None:
    from datacook.app.widgets import consoleview

    _root(app, fake)
    spec = consoleview.KernelSpec(argv=[sys.executable, "-c", "raise SystemExit(1)"])
    monkeypatch.setattr(consoleview._KernelManager, "kernel_spec", spec)
    messages: list = []
    app.message_posted.connect(messages.append)
    dock.send()
    _wait(qtbot, app, lambda: messages)
    assert not dock.view.is_running
    assert "ended while starting" in dock.view._control.toPlainText()
    assert dock.send_button.isEnabled()

    monkeypatch.undo()
    dock.send()  # starts it again
    _wait(qtbot, app, lambda: dock.sent_node is not None)


def test_errors_while_sending_are_shown(qtbot, app, fake, dock, monkeypatch) -> None:
    _root(app, fake)
    messages: list = []
    app.message_posted.connect(messages.append)

    def full(_self, _frame):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(console_dock.frameshare.FrameShare, "dump", full)
    dock.send()
    _wait(qtbot, app, lambda: messages)
    assert "No space" in messages[0].text
    assert dock.send_button.isEnabled()
    monkeypatch.setattr(
        console_dock.frameshare.FrameShare, "dump", lambda *_: pathlib.Path("missing.frame")
    )
    dock.send()
    _wait(qtbot, app, lambda: len(messages) > 1)
    assert "FileNotFoundError" in messages[1].text
    assert dock.sent_node is None


def test_without_the_extra_the_dock_says_so(qtbot, app, fake, monkeypatch) -> None:
    monkeypatch.setattr(console_dock.importlib.util, "find_spec", lambda _name: None)
    widget = console_dock.ConsoleDock(app)
    qtbot.addWidget(widget)
    _root(app, fake)
    widget.set_shown(True)
    widget.send()
    assert widget.view is None
    assert "datacook-app[console]" in widget.placeholder.text()
    assert not widget.send_button.isEnabled()


def test_in_the_window_the_console_starts_when_shown_and_ends_with_it(qtbot, app, fake) -> None:
    window = MainWindow(app)
    qtbot.addWidget(window)
    window.show()
    widget = window.widgets["console"]
    assert isinstance(widget, console_dock.ConsoleDock)
    qtbot.wait(50)
    assert widget.view is None  # a hidden tab starts no process
    root = _root(app, fake)
    action = window.docks["console"].findChild(console_dock.SendAction)
    assert action in window.widgets["nodetree"].extra_actions
    action.trigger()
    _wait(qtbot, app, lambda: widget.sent_node == root)
    pid = _pid(widget)
    directory = widget.view._dir
    window.close()
    _wait(qtbot, app, lambda: not psutil.pid_exists(pid))
    assert not directory.exists()
