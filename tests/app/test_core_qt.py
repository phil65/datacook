"""Bridge across threads, commands, the real engine behind the controllers, MainWindow shell."""

import sys
import threading
import time
import types
from typing import TYPE_CHECKING
import weakref

import pandas as pd
from prettyqt.qt import QtWidgets
import pytest

from datacook.app.bridge import SessionBridge
from datacook.app.controllers import AppController
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings
from datacook.app.slots import SlotState
from datacook.app.uimodules import DockSpec, load_modules
from datacook.engine.events import Event, EventKind
from datacook.engine.ops import missing, rows, sources
from datacook.engine.restructure import StepError
from tests.app.conftest import check_invariant, drain


if TYPE_CHECKING:
    from collections.abc import Iterator

    from datacook.app.testing import FakeSession


# --- bridge ------------------------------------------------------------------------------


def test_bridge_marshals_worker_events_to_gui_thread(qtbot, fake: FakeSession) -> None:
    bridge = SessionBridge(fake)
    root = fake.add(sources.InlineData.record(data={"a": [1]})).id
    req = fake.request(root)
    seen: list[tuple[str, bool]] = []
    gui = threading.get_ident()
    bridge.nodes_materialized.connect(
        lambda _ids: seen.append(("materialized", threading.get_ident() == gui))
    )
    req.add_done_callback(
        lambda _r: bridge.post(lambda: seen.append(("done", threading.get_ident() == gui)))
    )
    worker = threading.Thread(target=fake.complete, args=(req, pd.DataFrame({"a": [1]})))
    worker.start()
    worker.join()
    assert seen == []  # nothing ran on the worker
    qtbot.waitUntil(lambda: len(seen) == 2, timeout=2000)
    assert seen == [("materialized", True), ("done", True)]
    bridge.close()


def test_bridge_coalesces_one_drain(qtbot, fake: FakeSession) -> None:
    bridge = SessionBridge(fake)
    added: list[tuple[str, ...]] = []
    memory: list[bool] = []
    bridge.nodes_added.connect(added.append)
    bridge.memory_changed.connect(lambda: memory.append(True))
    ids = [fake.add(sources.InlineData.record(data={"a": [i]})).id for i in range(5)]
    with qtbot.waitSignal(bridge.drained, timeout=2000):
        pass
    assert added == [tuple(ids)]
    assert memory == [True]
    resets: list[bool] = []
    bridge.structure_reset.connect(lambda: resets.append(True))
    for i in range(250):
        fake.add(sources.InlineData.record(data={"a": [i]}))
    bridge.flush()
    assert resets == [True]
    bridge.close()


# --- commands ----------------------------------------------------------------------------


def test_failed_command_is_not_on_stack(app: AppController) -> None:
    with pytest.raises(KeyError, match="unknown parent"):
        app.commands.add_node(rows.Head.record(), ["missing"])
    assert not app.commands.can_undo()
    assert app.commands.undo_stack.count() == 0


def test_refused_command_keeps_redo_history(app: AppController, fake: FakeSession) -> None:
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    app.commands.add_node(rows.Head.record(n=5), [root])
    app.commands.undo()
    assert app.commands.can_redo()
    with pytest.raises(StepError):
        app.commands.remove_step(root)  # a source: refused
    assert app.commands.can_redo()
    assert app.commands.undo_stack.count() == 2
    app.commands.redo()
    assert len(fake) == 2


def test_command_runs_once_when_pushed(app: AppController, fake: FakeSession) -> None:
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    events: list[Event] = []
    fake.subscribe(events.append)
    app.commands.rename(root, "x")
    app.commands.rename(root, "xy")  # merged into the previous step
    assert [e.kind for e in events] == [EventKind.CHANGED, EventKind.CHANGED]
    assert app.commands.undo_stack.count() == 2
    app.commands.undo()
    node = fake.get(root)
    assert node is not None
    assert node.name is None
    app.commands.redo()
    node = fake.get(root)
    assert node is not None
    assert node.name == "xy"


def test_rename_merges_consecutive_edits(app: AppController, fake: FakeSession) -> None:
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    app.commands.rename(root, "x")
    app.commands.rename(root, "xy")
    app.commands.set_comment(root, "note")
    assert app.commands.undo_stack.count() == 3  # add, rename (merged), comment
    app.commands.undo()
    app.commands.undo()
    node = fake.get(root)
    assert node is not None
    assert node.name is None
    assert node.comment is None


def test_macro_is_one_undo_step(app: AppController, fake: FakeSession) -> None:
    with app.commands.macro("import"):
        root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
        app.commands.add_node(rows.Head.record(n=1), [root])
    assert len(fake) == 2
    app.commands.undo()
    assert len(fake) == 0


def test_comment_edits_merge_but_not_into_a_rename(app: AppController, fake: FakeSession) -> None:
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    app.commands.set_comment(root, "n")
    app.commands.set_comment(root, "note")
    app.commands.rename(root, "x")
    app.commands.set_comment(root, "other")
    assert app.commands.undo_stack.count() == 4  # add, comment (merged), rename, comment
    app.commands.undo()
    app.commands.undo()
    node = fake.get(root)
    assert node is not None
    assert (node.name, node.comment) == (None, "note")


def test_undo_and_redo_mixed_steps_in_order(app: AppController, fake: FakeSession) -> None:
    """Each undo restores the tree before its step (records, names, ids); redo repeats it."""
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1, 2]}), name="data")
    head = app.commands.add_node(rows.Head.record(n=2), [root])
    tail = app.commands.add_node(rows.Tail.record(n=1), [head])
    app.commands.edit_params(head, rows.Head.record(n=1))
    app.commands.rename(head, "first")
    app.commands.remove_step(head)
    app.commands.remove_subtree(tail)
    states = []
    for _ in range(7):
        states.append([(n.id, n.parents, n.record, n.name) for n in fake.nodes()])
        app.commands.undo()
    assert len(fake) == 0
    for state in reversed(states):
        app.commands.redo()
        assert [(n.id, n.parents, n.record, n.name) for n in fake.nodes()] == state


def test_a_user_rename_does_not_merge_into_an_agent_batch(
    app: AppController, fake: FakeSession
) -> None:
    from datacook.engine import edits

    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    batch = [edits.EditStep(root, name="agent")]
    edits.apply_all(fake, batch)
    command = app.commands.push_applied(batch, "Agent changes")
    app.commands.rename(root, "mine")
    assert app.commands.undo_stack.count() == 3
    app.commands.undo()
    assert app.commands.undo_stack.command(1) is command
    node = fake.get(root)
    assert node is not None
    assert node.name == "agent"
    app.commands.undo()
    node = fake.get(root)
    assert node is not None
    assert node.name is None


# --- real engine -------------------------------------------------------------------------


@pytest.fixture
def real_app(qapp) -> Iterator[AppController]:
    controller = AppController(settings=AppSettings(selection_debounce_ms=0, preview_rows=2))
    yield controller
    session = controller.session
    controller.close()
    assert session.memory().pinned_nodes == 0


def test_real_engine_select_preview_commit(qtbot, real_app: AppController) -> None:
    app = real_app
    data = {"k": [3, 1, 2, 5, 4], "s": list("abcde")}
    root = app.commands.add_node(sources.InlineData.record(data=data))
    sort = app.commands.add_node(rows.SortRows.record(by=["k"]), [root])
    app.state.current = sort
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    shown = app.nodes.slot.frame
    assert shown is not None
    assert list(shown["k"]) == [1, 2, 3, 4, 5]
    assert shown is app.session.materialize(sort)  # the cached frame itself
    check_invariant(app)

    app.preview.start_add("head", [sort], rows.Head.Params(n=3))
    qtbot.waitUntil(lambda: app.state.display == "preview", timeout=5000)
    head = app.preview.slot.frame
    assert head is not None
    assert len(head) == 2  # preview_rows
    new = app.preview.commit()
    assert new is not None
    qtbot.waitUntil(lambda: app.state.display == "node", timeout=5000)
    frame = app.nodes.slot.frame
    assert frame is not None
    assert len(frame) == 3
    assert app.pins.owned("current") == (new, sort)
    check_invariant(app)


@pytest.mark.parametrize("typed", [False, 0.0])
def test_editing_a_value_to_an_equal_one_of_another_type(
    qtbot, real_app: AppController, typed: object
) -> None:
    """`0 == False == 0.0` in Python, but the step is another one."""
    app = real_app
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1, None]}))
    step = app.commands.add_node(missing.FillMissing.record(value={"a": 0}), [root])
    app.preview.start_edit(step)
    app.preview.set_params(missing.FillMissing.Params(value={"a": typed}))
    app.preview.commit()
    value = app.session[step].record.params.model_dump()["value"]["a"]
    assert type(value) is type(typed)
    app.commands.undo_stack.undo()
    assert type(app.session[step].record.params.model_dump()["value"]["a"]) is int


def test_frames_are_freed_off_the_gui_thread(qtbot, real_app: AppController) -> None:
    """A removed step's frame dies on the release thread, not on the GUI thread.

    Its last references are the session's cache and the view slot showing it: both hand
    them over (`Session(release=...)`, `ViewSlot.release`) without keeping one.
    """
    app = real_app
    root = app.commands.add_node(sources.InlineData.record(data={"k": [3, 1, 2]}))
    sort = app.commands.add_node(rows.SortRows.record(by=["k"]), [root])
    app.state.current = sort
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    freed_on: list[str] = []
    weakref.finalize(app.nodes.slot.frame, lambda: freed_on.append(threading.current_thread().name))
    app.commands.remove_subtree(sort)
    qtbot.waitUntil(lambda: app.nodes.slot.node_id == root, timeout=5000)  # the fallback
    app.flush_released()
    qtbot.waitUntil(lambda: bool(freed_on), timeout=5000)
    assert freed_on == ["datacook-release_0"]


def test_flush_released_after_close_waits_for_the_queue(real_app: AppController) -> None:
    app = real_app
    done: list[bool] = []
    app._releaser.submit(lambda: (time.sleep(0.2), done.append(True)))
    app.close()
    app.flush_released()  # the executor is shut down: joins it
    assert done == [True]


def test_real_engine_error_and_undo(qtbot, real_app: AppController) -> None:
    app = real_app
    root = app.commands.add_node(sources.InlineData.record(data={"k": [1, 2]}))
    bad = app.commands.add_node(rows.SortRows.record(by=["missing"]), [root])
    child = app.commands.add_node(rows.Head.record(n=1), [bad])
    app.state.current = child
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.ERROR, timeout=5000)
    assert app.nodes.slot.error_node == bad
    app.commands.edit_params(bad, rows.SortRows.record(by=["k"]))
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    app.commands.undo()
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.ERROR, timeout=5000)


# --- main window -------------------------------------------------------------------------


def _install_fake_module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)

    def tree(_app: AppController, _window: MainWindow) -> QtWidgets.QWidget:
        return QtWidgets.QLabel("tree")

    def schema(_app: AppController, _window: MainWindow) -> QtWidgets.QWidget:
        return QtWidgets.QLabel("schema")

    def params(_app: AppController, _window: MainWindow) -> QtWidgets.QWidget:
        return QtWidgets.QLabel("params")

    def central(_app: AppController, _window: MainWindow) -> QtWidgets.QWidget:
        return QtWidgets.QLabel("data")

    def install(_app: AppController, window: MainWindow) -> None:
        window.menu("file").addAction("Open")

    module.DOCKS = (  # ty: ignore[unresolved-attribute]
        DockSpec("tree", "Steps", "left", tree),
        DockSpec("params", "Parameters", "right", params),
        DockSpec("schema", "Schema", "right", schema, tabify_with="params"),
        DockSpec("data", "Data", "central", central),
    )
    module.install = install  # ty: ignore[unresolved-attribute]
    sys.modules[name] = module
    return module


def test_mainwindow_builds_registered_docks(qtbot, app: AppController) -> None:
    name = "datacook_test_fake_dock_module"
    _install_fake_module(name)
    try:
        window = MainWindow(app, modules=(name, "datacook.app.docks.not_written_yet"))
        qtbot.addWidget(window)
    finally:
        del sys.modules[name]
    assert set(window.docks) == {"tree", "params", "schema"}
    assert window.tabifiedDockWidgets(window.docks["params"]) == [window.docks["schema"]]
    assert isinstance(window.centralWidget(), QtWidgets.QLabel)
    assert window.widgets["data"] is window.centralWidget()
    assert [a.text() for a in window.menu("file").actions()] == ["Open"]
    assert window.windowTitle() == "Untitled - DataCook"
    app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    assert window.windowTitle() == "Untitled* - DataCook"
    window.close()


def test_mainwindow_default_modules(qtbot, app: AppController) -> None:
    window = MainWindow(app)
    qtbot.addWidget(window)
    assert window.centralWidget() is not None
    assert window.undo_action.isEnabled() is False
    # the first dock of a tab group is the visible tab: Code (bottom), Parameters (right)
    window.show()
    qtbot.waitExposed(window)
    assert not window.docks["code"].visibleRegion().isEmpty()
    assert window.docks["messages"].visibleRegion().isEmpty()
    assert not window.docks["params"].visibleRegion().isEmpty()
    assert window.docks["schema"].visibleRegion().isEmpty()


def test_load_modules_skips_missing_raises_broken(tmp_path, monkeypatch) -> None:
    assert load_modules(("datacook.app.docks.does_not_exist",)) == []
    (tmp_path / "datacook_test_broken_ui.py").write_text("import datacook_no_such_dep\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="datacook_no_such_dep"):
        load_modules(("datacook_test_broken_ui",))


def test_drain_helper_settles(app: AppController) -> None:
    app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    drain(app)
    assert app.bridge.pending() == 0


def test_language_switch_retranslates_shell(qtbot, app: AppController) -> None:
    from datacook.app.application import set_language

    window = MainWindow(app, modules=())
    qtbot.addWidget(window)
    try:
        set_language(app, "de")
        assert window.menu("view").title() == "&Ansicht"
    finally:
        set_language(app, None)
    assert window.menu("view").title() == "&View"
