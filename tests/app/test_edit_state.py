"""The edit state of a preview: dock raised / focused / flashed, header, preview bar, tree, keys.

The owner's design (2026-12-12): starting an op or an edit raises the params dock and
focuses it, the header, the data view's preview bar and the step tree say that a step is
not applied yet, and Enter / Esc apply / discard while the dock or the preview has focus.
"""

from typing import TYPE_CHECKING

import pandas as pd
from prettyqt.qt import QtCore, QtWidgets
import pytest

from datacook.app.docks.dataview import DataView
from datacook.app.docks.nodetree import PENDING_ROLE, NodeTreeWidget
from datacook.app.docks.params import ParamsPanel
from datacook.app.mainwindow import MainWindow
from datacook.app.state import SortSpec
from datacook.engine.ops import code, rows, sources
from tests.app.conftest import drain


if TYPE_CHECKING:
    from collections.abc import Iterator

    from datacook.app.controllers import AppController
    from datacook.app.testing import FakeSession


Key = QtCore.Qt.Key
DATA = pd.DataFrame({"x": [3, 1, 2], "s": ["c", "a", "b"]})


@pytest.fixture
def window(app: AppController, qtbot) -> Iterator[MainWindow]:
    app.state.update_settings(preview_debounce_ms=0)
    modules = (
        "datacook.app.docks.dataview",
        "datacook.app.docks.nodetree",
        "datacook.app.docks.params",
        "datacook.app.docks.schema",
        "datacook.app.actions",
    )
    win = MainWindow(app, modules=modules)
    qtbot.addWidget(win)
    win.show()
    yield win
    win.close()
    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def _root(app: AppController, fake: FakeSession) -> str:
    root = app.commands.add_node(sources.InlineData.record(data={"x": [1]}), name="data")
    fake.put(root, DATA)
    drain(app)
    app.state.current = root
    drain(app)
    return root


def _panel(window: MainWindow) -> ParamsPanel:
    panel = window.widgets["params"]
    assert isinstance(panel, ParamsPanel)
    return panel


def _view(window: MainWindow) -> DataView:
    view = window.widgets["dataview"]
    assert isinstance(view, DataView)
    return view


def _tab_selected(dock: QtWidgets.QDockWidget) -> bool:
    """A dock in a tab group that is not the selected tab has an empty visible region."""
    return not dock.widget().visibleRegion().isEmpty()


def _press(widget: QtWidgets.QWidget, key: Key) -> None:
    from prettyqt.qt import QtTest

    QtTest.QTest.keyClick(widget, key)


# --- raise, focus, flash -----------------------------------------------------------------


def test_start_raises_focuses_and_flashes_the_dock(
    qtbot, app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    params, schema = window.docks["params"], window.docks["schema"]
    schema.raise_()  # the Columns tab in front of Parameters
    qtbot.waitUntil(lambda: not _tab_selected(params))
    panel = _panel(window)
    # a required field: the first invalid field gets the focus
    app.preview.start_add("select_columns", [root])
    qtbot.waitUntil(lambda: _tab_selected(params))
    assert panel.form is not None
    editor = panel.form.get_editor("columns")
    qtbot.waitUntil(
        lambda: editor.isAncestorOf(window.focusWidget()) or window.focusWidget() is editor
    )
    assert panel.flash is not None
    assert panel.flash.state() == QtCore.QAbstractAnimation.State.Running
    app.preview.cancel()
    # usable defaults: Apply is the next step
    schema.raise_()
    app.preview.start_add(rows.Head.id, [root])
    qtbot.waitUntil(lambda: window.focusWidget() is panel.apply_button)
    assert _tab_selected(params)
    app.preview.cancel()
    # a closed dock opens again
    params.close()
    app.preview.start_add(rows.Head.id, [root])
    assert params.isVisible()


def test_edit_focuses_the_first_field(
    qtbot, app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    step = app.commands.add_node(rows.Head.record(n=2), [root])
    drain(app)
    panel = _panel(window)
    app.preview.start_edit(step)
    assert panel.form is not None
    editor = panel.form.get_editor("n")
    qtbot.waitUntil(lambda: window.focusWidget() is editor)
    assert panel.header_text() == "Editing step 2: First rows — change the options, then Apply"


def test_header_texts(app: AppController, fake: FakeSession, window: MainWindow) -> None:
    root = _root(app, fake)
    panel = _panel(window)
    app.preview.start_add("select_columns", [root])
    assert panel.header_text() == "New step: Select columns — set the options, then Apply"
    assert panel.header.isVisible()
    assert panel.apply_button.text() == "Apply"
    assert panel.cancel_button.text() == "Discard"
    app.preview.start_add("isna", [root])
    assert panel.header_text() == "New step: Missing value mask — nothing to set: Apply"
    app.preview.cancel()
    assert not panel.header.isVisible()


# --- Enter / Esc -------------------------------------------------------------------------


def test_enter_applies_and_esc_discards_in_the_dock(
    qtbot, app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    panel = _panel(window)
    app.preview.start_add(rows.Head.id, [root])
    assert panel.form is not None
    spin = panel.form.get_editor("n")
    spin.setValue(2)  # ty: ignore[unresolved-attribute]
    _press(spin, Key.Key_Return)
    drain(app)
    (child,) = app.session.children(root)
    assert child.record == rows.Head.record(n=2)
    app.state.current = root
    app.preview.start_add(rows.Head.id, [root])
    assert panel.form is not None
    _press(panel.form.get_editor("n"), Key.Key_Escape)
    assert app.state.preview is None
    assert len(app.session.children(root)) == 1


def test_enter_stays_in_a_code_editor(
    app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    """Keys a field uses itself are not shortcuts: Enter in the code field is a new line."""
    root = _root(app, fake)
    panel = _panel(window)
    app.preview.start_add(code.CustomCode.id, [root])
    assert panel.form is not None
    editor = panel.form.get_editor("code")
    text = editor.findChild(QtWidgets.QPlainTextEdit) or editor
    assert isinstance(text, QtWidgets.QPlainTextEdit)
    text.setPlainText("df = df")
    _press(text, Key.Key_Return)
    assert app.state.preview is not None
    assert app.session.children(root) == ()
    assert text.toPlainText().count("\n") == 1


def test_esc_elsewhere_keeps_the_preview(
    app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    app.preview.start_add(rows.Head.id, [root])
    tree = window.widgets["nodetree"]
    assert isinstance(tree, NodeTreeWidget)
    _press(tree.view, Key.Key_Escape)
    assert app.state.preview is not None
    ops = window.findChild(QtCore.QObject, "op-actions")
    assert ops is not None
    assert ops.cancel_action.shortcut().isEmpty()  # ty: ignore[unresolved-attribute]


def test_enter_and_esc_in_the_preview_table(
    qtbot, app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    view = _view(window)
    app.preview.start_add(rows.Head.id, [root])
    (req,) = fake.pending_previews()
    fake.complete(req, DATA.head(2))
    drain(app)
    assert view.page.key == "preview"
    _press(view.viewer.table_data, Key.Key_Escape)
    assert app.state.preview is None
    app.preview.start_add(rows.Head.id, [root])
    (req,) = fake.pending_previews()
    fake.complete(req, DATA.head(2))
    drain(app)
    _press(view.viewer.table_data, Key.Key_Return)
    drain(app)
    assert len(app.session.children(root)) == 1


# --- the preview bar ---------------------------------------------------------------------


def test_preview_bar_apply_and_discard(
    app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    view = _view(window)
    assert not view.preview_bar.isVisible()
    app.preview.start_add("select_columns", [root])
    assert view.preview_bar.isVisible()
    assert view.preview_bar.get_text().startswith("Preview — not applied yet")
    assert not view.apply_button.isEnabled()  # invalid input
    view.discard_button.click()
    assert app.state.preview is None
    assert not view.preview_bar.isVisible()
    app.preview.start_add(rows.Head.id, [root])
    (req,) = fake.pending_previews()
    fake.complete(req, DATA.head(2))
    drain(app)
    assert "first 2 rows" in view.preview_bar.get_text()
    assert view.apply_button.isEnabled()
    view.apply_button.click()
    drain(app)
    (child,) = app.session.children(root)
    assert child.record == rows.Head.record()


def test_apply_commits_what_was_typed(app: AppController, fake: FakeSession, qtbot) -> None:
    """Inside the form's debounce the preview has old params: Apply takes the form's input."""
    app.state.update_settings(preview_debounce_ms=10_000)
    root = _root(app, fake)
    panel = ParamsPanel(app)
    qtbot.addWidget(panel)
    app.preview.start_add(rows.Head.id, [root])
    assert panel.form is not None
    panel.form.get_editor("n").setValue(7)  # ty: ignore[unresolved-attribute]
    node_id = app.preview.commit()
    assert node_id is not None
    node = app.session.get(node_id)
    assert node is not None
    assert node.record == rows.Head.record(n=7)


# --- the sort bar ------------------------------------------------------------------------


def test_sort_bar_buttons(qtbot, app: AppController, fake: FakeSession, window: MainWindow) -> None:
    root = _root(app, fake)
    view = _view(window)
    app.state.sort = SortSpec("x", descending=True)
    qtbot.waitUntil(lambda: view.page.model.row_order is not None, timeout=2000)
    assert view.sort_bar.isVisible()
    assert view.sort_bar.get_text() == "Sorted by x ↓ (display only)"
    assert view.sort_step_button.isEnabled()
    view.clear_sort_button.click()
    assert app.state.sort is None
    assert not view.sort_bar.isVisible()
    app.state.sort = SortSpec("x", descending=True)
    qtbot.waitUntil(lambda: view.page.model.row_order is not None, timeout=2000)
    view.sort_step_button.click()
    (child,) = app.session.children(root)
    assert child.record == rows.SortRows.record(by=["x"], ascending=False)
    assert app.state.current == child.id


# --- the step tree -----------------------------------------------------------------------


def test_tree_marks_the_pending_step(app: AppController, fake: FakeSession, qtbot) -> None:
    root = _root(app, fake)
    tree = NodeTreeWidget(app)
    qtbot.addWidget(tree)
    model = tree.model
    app.preview.start_add(rows.Head.id, [root])
    pending = model.pending_row()
    assert pending.isValid()
    assert model.parent(pending) == model.index_of(root)
    assert model.data(pending) == "New: First rows"
    assert model.data(pending, PENDING_ROLE) is True
    assert model.node_id(pending) is None
    assert not model.flags(pending) & QtCore.Qt.ItemFlag.ItemIsSelectable
    assert model.ids() == [root]  # not a node
    app.preview.cancel()
    assert not model.pending_row().isValid()
    assert model.rowCount(model.index_of(root)) == 0
    # edit: the step itself is marked
    step = app.commands.add_node(rows.Head.record(n=2), [root])
    drain(app)
    app.preview.start_edit(step)
    assert model.pending_row() == model.index_of(step)
    assert model.data(model.index_of(step)) == "First rows (editing)"
    assert model.data(model.index_of(step), PENDING_ROLE) is True
    app.preview.cancel()
    assert model.data(model.index_of(step)) == "First rows"
    assert model.data(model.index_of(step), PENDING_ROLE) is None
    # a removed input closes the preview and the placeholder goes with it
    app.preview.start_add(rows.Head.id, [step])
    app.commands.remove_subtree(step)
    drain(app)
    assert app.state.preview is None
    assert not model.pending_row().isValid()
    assert model.ids() == [root]
