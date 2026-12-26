"""Data view: slot states, display-only sort (permutation), "Add as sort step", display switch."""

import threading
from typing import TYPE_CHECKING, Any

import pandas as pd
from prettyqt.dataframes.pandasmodels import DataFrameModel
from prettyqt.qt import QtCore, QtWidgets
import pytest

from datacook.app.docks.dataview import DataView
from datacook.app.slots import SlotState
from datacook.app.state import SortSpec
from datacook.engine import OpError
from datacook.engine.ops import rows, sources
from tests.app.conftest import check_invariant, drain, frame


if TYPE_CHECKING:
    from datacook.app.controllers import AppController
    from datacook.app.testing import FakeSession


@pytest.fixture
def view(qtbot, app: AppController) -> DataView:
    widget = DataView(app)
    widget.resize(800, 600)
    qtbot.addWidget(widget)
    return widget


def _chain(app: AppController) -> tuple[str, str]:
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}), name="data")
    a = app.commands.add_node(rows.Head.record(n=2), [root], name="a")
    drain(app)
    return root, a


def _overlay(view: DataView) -> str | None:
    overlay = view.page.overlay
    return overlay.title_label.text() if overlay.isVisibleTo(view) else None


def test_slot_states_drive_the_overlay(
    view: DataView, app: AppController, fake: FakeSession
) -> None:
    view.show()
    assert view.is_start_shown()  # empty project: the start screen, no overlay
    root, a = _chain(app)
    assert not view.is_start_shown()
    assert _overlay(view) == "No step selected"
    app.state.current = a
    assert _overlay(view) == "Computing…"
    fake.complete(fake.pending(a)[0], frame(2))
    drain(app)
    assert app.nodes.slot.state == SlotState.READY
    assert _overlay(view) is None
    assert view.viewer.holder is app.nodes.slot.holder  # bound once, never replaced
    # invalidated -> recomputing, frame dropped
    app.commands.edit_params(a, rows.Head.record(n=1))
    drain(app)
    assert _overlay(view) == "Recomputing…"
    assert view.viewer.df is None
    fake.complete(fake.pending(a)[0], frame(1))
    drain(app)
    assert _overlay(view) is None
    # explicit drop -> "Not in memory" + Recompute
    fake.drop(a)
    drain(app)
    assert _overlay(view) == "Not in memory"
    recompute = view.page.overlay.get_button("Recompute")
    assert recompute is not None
    recompute.click()
    assert app.nodes.slot.state == SlotState.LOADING
    fake.fail(fake.pending(a)[0], OpError("boom"), failing=root)
    drain(app)
    assert _overlay(view) == "Step data failed"
    assert "boom" in view.page.overlay.detail_label.text()
    go = view.page.overlay.get_button("Go to step")
    assert go is not None
    go.click()
    assert app.state.current == root
    check_invariant(app)


def test_display_switches_to_preview_page(view: DataView, app: AppController) -> None:
    assert view.stack.currentWidget() is view.start  # empty project
    app.state.display = "preview"  # e.g. a reader op started from the Operations dock
    assert view.stack.currentWidget() is view.pages["preview"]
    app.state.display = "node"
    assert view.stack.currentWidget() is view.start
    _chain(app)
    assert view.stack.currentWidget() is view.pages["node"]
    app.state.display = "preview"
    assert view.stack.currentWidget() is view.pages["preview"]
    assert view.viewer.holder is app.preview.slot.holder
    app.state.display = "node"
    assert view.page.key == "node"


def _sorted_view(qtbot, view: DataView, app: AppController, fake: FakeSession) -> tuple[str, str]:
    root, a = _chain(app)
    fake.put(a, pd.DataFrame({"x": [3, 1, 2], "y": ["c", "a", "b"]}))
    fake.put(root, frame())
    drain(app)
    app.state.current = a
    assert app.nodes.slot.state == SlotState.READY
    return root, a


def test_header_sort_is_a_permutation_not_a_copy(
    qtbot, view: DataView, app: AppController, fake: FakeSession
) -> None:
    root, a = _sorted_view(qtbot, view, app, fake)
    cached = fake.materialize(a)
    view.viewer.sort_requested.emit(0, QtCore.Qt.SortOrder.DescendingOrder)  # header click
    assert app.state.sort == SortSpec("x", descending=True)
    qtbot.waitUntil(lambda: view.page.model.row_order is not None, timeout=2000)
    assert not view.is_sorting()
    assert view.viewer.df is cached  # the cached frame itself: no sorted copy
    assert list(view.page.model.row_order) == [0, 2, 1]
    model = view.page.model
    assert [model.data(model.index(r, 0)) for r in range(3)] == ["3", "2", "1"]
    assert "Sorted by x" in view.sort_bar.get_text()
    check_invariant(app)
    # selecting another node resets the display sort
    app.state.current = root
    assert app.state.sort is None
    assert view.page.model.row_order is None
    app.state.current = a
    assert view.page.model.row_order is None
    assert [model.data(model.index(r, 0)) for r in range(3)] == ["3", "1", "2"]
    check_invariant(app)


def test_sort_reapplied_after_recompute_of_same_node(
    qtbot, view: DataView, app: AppController, fake: FakeSession
) -> None:
    _root, a = _sorted_view(qtbot, view, app, fake)
    app.state.sort = SortSpec("x")
    qtbot.waitUntil(lambda: view.page.model.row_order is not None, timeout=2000)
    fake.drop(a)
    drain(app)
    app.nodes.recompute()
    fake.complete(fake.pending(a)[0], pd.DataFrame({"x": [2, 1]}))
    drain(app)
    qtbot.waitUntil(lambda: view.page.model.row_order is not None, timeout=2000)
    assert list(view.page.model.row_order) == [1, 0]


def test_add_as_sort_step_creates_a_node(
    qtbot, view: DataView, app: AppController, fake: FakeSession
) -> None:
    _root, a = _sorted_view(qtbot, view, app, fake)
    app.state.sort = SortSpec("x", descending=True)
    menu = view.header_menu("x", "node")
    action = next(act for act in menu.actions() if act.objectName() == "add-sort-step")
    assert action.isEnabled()
    action.trigger()
    drain(app)
    new = app.state.current
    assert new is not None
    assert new != a
    node = app.session.get(new)
    assert node.parents == (a,)
    assert node.record == rows.SortRows.record(by=["x"], ascending=False)
    assert app.state.sort is None
    app.commands.undo()
    drain(app)
    assert new not in app.session
    assert app.state.current == a
    check_invariant(app)


def test_prefetch_runs_on_view_pool(
    qtbot, view: DataView, app: AppController, fake: FakeSession
) -> None:
    _root, a = _chain(app)
    fake.put(a, pd.DataFrame({"x": range(2000)}))
    drain(app)
    app.state.current = a
    view.show()
    model = view.page.model
    model.cache.clear()
    view.page.prefetch()
    qtbot.waitUntil(lambda: len(model.cache) > 0, timeout=2000)


def test_failing_sort_is_reported_once_and_cleared(
    qtbot, monkeypatch: pytest.MonkeyPatch, view: DataView, app: AppController, fake: FakeSession
) -> None:
    _root, _a = _sorted_view(qtbot, view, app, fake)
    errors: list[str] = []
    app.message_posted.connect(lambda m: errors.append(m.text) if m.level == "error" else None)

    def fail(*_args: object) -> None:
        msg = "unorderable"
        raise TypeError(msg)

    monkeypatch.setattr(DataFrameModel, "compute_sort_permutation", fail)
    app.state.sort = SortSpec("x")
    qtbot.waitUntil(lambda: not view.is_sorting(), timeout=2000)
    app.nodes.slot.set_message("hello")
    app.nodes.slot.set_message("again")
    qtbot.wait(50)
    drain(app)
    assert not view.is_sorting()
    assert len(errors) == 1
    assert "Sorting failed" in errors[0]
    assert app.state.sort is None
    assert view.page.model.row_order is None


def test_sort_superseded_by_new_frame_is_redone(
    qtbot, monkeypatch: pytest.MonkeyPatch, view: DataView, app: AppController, fake: FakeSession
) -> None:
    _root, a = _sorted_view(qtbot, view, app, fake)
    gate = threading.Event()
    original = DataFrameModel.compute_sort_permutation

    def slow(self: DataFrameModel, *args: Any) -> Any:
        result = original(self, *args)  # reads the generation of the old frame
        gate.wait(5)
        return result

    monkeypatch.setattr(DataFrameModel, "compute_sort_permutation", slow)
    app.state.sort = SortSpec("x")
    assert view.is_sorting()
    fake.drop(a)
    drain(app)
    app.nodes.recompute()
    fake.complete(fake.pending(a)[0], pd.DataFrame({"x": [2, 1]}))
    drain(app)
    assert app.nodes.slot.state == SlotState.READY
    gate.set()
    qtbot.waitUntil(lambda: view.page.model.row_order is not None, timeout=2000)
    assert list(view.page.model.row_order) == [1, 0]
    assert app.state.sort == SortSpec("x")
    assert "Sorted by x" in view.sort_bar.get_text()


def test_copy_selection_copies_only_selected_cells_and_quotes_tsv(
    qtbot, view: DataView, app: AppController, fake: FakeSession
) -> None:
    """#142: non-contiguous selection excludes unselected rows/cols and quotes tabs/newlines."""
    import csv
    import io

    from prettyqt.qt import QtCore, QtTest, QtWidgets

    root = app.commands.add_node(sources.InlineData.record(data={"a": [10]}))
    fake.put(
        root,
        pd.DataFrame({"a": [10, 20, 30, 40], "b": ["B1", "B2", "B3", "B4"], "c": [1, 2, 3, 4]}),
    )
    app.state.current = root
    drain(app)
    view.resize(600, 400)
    view.show()
    table = view.page.viewer.table_data
    model = table.model()
    sel = table.selectionModel()
    select = QtCore.QItemSelectionModel.SelectionFlag.Select
    clear_select = QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect

    # Non-contiguous rows: a1 + a4
    sel.select(model.index(0, 0), clear_select)
    sel.select(model.index(3, 0), select)
    QtTest.QTest.keyClick(table, QtCore.Qt.Key.Key_C, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert QtWidgets.QApplication.clipboard().text() == "10\n40"

    # Non-contiguous columns: a1 + c1
    sel.select(model.index(0, 0), clear_select)
    sel.select(model.index(0, 2), select)
    table.copy()
    assert QtWidgets.QApplication.clipboard().text() == "10\t1"

    # Diagonal selection leaves unselected cells in the grid empty
    sel.select(model.index(0, 0), clear_select)
    sel.select(model.index(2, 2), select)
    table.copy()
    assert QtWidgets.QApplication.clipboard().text() == "10\t\n\t3"

    # Tabs and newlines inside cells are properly CSV-quoted for spreadsheets
    second = app.commands.add_node(sources.InlineData.record(data={"a": [10]}))
    fake.put(second, pd.DataFrame({"a": [10, 20], "t": ["x\ty", "l1\nl2"], "c": [1, 2]}))
    app.state.current = second
    drain(app)
    table.selectAll()
    table.copy()
    text = QtWidgets.QApplication.clipboard().text()
    parsed = list(csv.reader(io.StringIO(text), dialect="excel-tab"))
    assert parsed == [["10", "x\ty", "1"], ["20", "l1\nl2", "2"]]


def test_copy_of_one_cell_and_of_missing_values(
    qtbot, view: DataView, app: AppController, fake: FakeSession
) -> None:
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    fake.put(root, pd.DataFrame({"a": ['{"k": "v"}', None, "x"]}))
    app.state.current = root
    drain(app)
    table = view.page.viewer.table_data
    clipboard = QtWidgets.QApplication.clipboard()
    table.setCurrentIndex(table.model().index(0, 0))
    table.copy()
    assert clipboard.text() == '{"k": "v"}'
    table.selectionModel().select(
        QtCore.QItemSelection(table.model().index(1, 0), table.model().index(2, 0)),
        QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect,
    )
    table.copy()
    assert clipboard.text() == "\nx"
