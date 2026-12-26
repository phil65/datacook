"""Tables dock and the table chooser of merge / concat."""

from typing import TYPE_CHECKING

from prettyqt.qt import QtCore, QtWidgets
import pytest

from datacook.app.docks.nodetree import NodeStatus, NodeTreeWidget, node_status
from datacook.app.docks.tables import TablesWidget
from datacook.app.mainwindow import MainWindow
from datacook.app.widgets.tablechooser import TableChooser
from datacook.engine.ops import combine, rows, sources
from datacook.i18n import set_language
from tests.app.conftest import check_invariant, drain, frame


if TYPE_CHECKING:
    from datacook.app.controllers import AppController
    from datacook.app.testing import FakeSession


Role = QtCore.Qt.ItemDataRole


@pytest.fixture
def tables(qtbot, app: AppController) -> TablesWidget:
    widget = TablesWidget(app)
    qtbot.addWidget(widget)
    widget.show()
    return widget


def _source(app: AppController, name: str | None = None) -> str:
    return app.commands.add_node(sources.InlineData.record(data={"a": [1, 2]}), name=name)


def _head(app: AppController, parent: str, name: str | None = None) -> str:
    return app.commands.add_node(rows.Head.record(n=1), [parent], name=name)


def _rows(widget: TablesWidget) -> list[list[str]]:
    model = widget.model
    return [
        [model.data(model.index(row, col)) for col in range(model.columnCount())]
        for row in range(model.rowCount())
    ]


def _selected(widget: TablesWidget) -> str | None:
    indexes = widget.view.selectionModel().selectedRows()
    return widget.model.node_id(indexes[0]) if indexes else None


def _editor(view: QtWidgets.QTreeView) -> QtWidgets.QLineEdit:
    editor = view.findChild(QtWidgets.QLineEdit)
    assert editor is not None
    return editor


# --- rows -----------------------------------------------------------------------------------
def test_rows_follow_the_tree(app: AppController, tables: TablesWidget) -> None:
    orders, stores = _source(app, "orders"), _source(app, "stores")
    drain(app)
    title = str(sources.InlineData.title)
    assert _rows(tables) == [["orders", title, ""], ["stores", title, ""]]
    head = _head(app, orders)
    drain(app)
    assert tables.model.ids() == [head, stores]
    assert _rows(tables)[0] == ["orders", str(rows.Head.title), ""]
    last = _head(app, head)
    branch = _head(app, orders, "branch")
    drain(app)
    assert tables.model.ids() == [last, branch, stores]
    app.commands.remove_step(head)
    drain(app)
    assert tables.model.ids() == [branch, last, stores]
    app.commands.undo()
    app.commands.undo()
    drain(app)
    assert tables.model.ids() == [last, stores]
    app.commands.remove_subtree(orders)
    drain(app)
    assert tables.model.ids() == [stores]


def test_order_matches_the_steps_tree(qtbot, app: AppController, tables: TablesWidget) -> None:
    tree = NodeTreeWidget(app)
    qtbot.addWidget(tree)
    a1 = _source(app)
    a2 = _head(app, a1)
    _head(app, a2)
    _head(app, a1)
    drain(app)
    app.commands.remove_step(a2)
    drain(app)
    ends = [n for n in tree.model.ids() if not tree.model.rowCount(tree.model.index_of(n))]
    assert tables.model.ids() == ends


def test_adding_a_step_keeps_the_other_rows(app: AppController, tables: TablesWidget) -> None:
    first = _source(app, "first")
    _source(app, "second")
    drain(app)
    events: list[str] = []
    tables.model.modelReset.connect(lambda: events.append("reset"))
    tables.model.rowsRemoved.connect(lambda *_: events.append("removed"))
    tables.model.rowsInserted.connect(lambda *_: events.append("inserted"))
    _head(app, first)
    drain(app)
    assert events == []
    _head(app, first)
    drain(app)
    assert events == ["inserted"]


def test_project_load_resets(app: AppController, fake: FakeSession, tables: TablesWidget) -> None:
    for i in range(250):  # > 200 events in one drain -> structure_reset
        fake.add(sources.InlineData.record(data={"a": [i]}))
    drain(app)
    assert len(tables.model.ids()) == 250


def test_shape_status_and_tooltip(
    app: AppController, fake: FakeSession, tables: TablesWidget
) -> None:
    left, right = _source(app, "left"), _source(app, "right")
    drain(app)
    assert fake.pending() == []  # the list computes nothing
    fake.put(left, frame(1200))
    fake.put(right, frame(2))
    drain(app)
    assert [row[2] for row in _rows(tables)] == ["1,200 × 1", "2 × 1"]  # noqa: RUF001
    assert "1,200 × 1, " in tables.model.data(  # noqa: RUF001
        tables.model.index_of(left), Role.ToolTipRole
    )
    # a merge preview pins its inputs: the second table's dot changes with it
    app.state.current = left
    drain(app)
    painted: list[NodeStatus] = []
    tables.model.dataChanged.connect(lambda *_: painted.append(node_status(app, right)))
    app.preview.start_add("merge", (left, right))
    assert painted[-1] == NodeStatus.PINNED
    app.preview.cancel()
    assert painted[-1] == NodeStatus.IN_MEMORY
    check_invariant(app)


def test_language_switch(app: AppController, tables: TablesWidget) -> None:
    _source(app)
    drain(app)
    try:
        set_language("de")
        app.state.language = "de"
        header = tables.model.headerData(1, QtCore.Qt.Orientation.Horizontal)
        assert header == "Letzter Schritt"
        assert tables.rename_action.text() == "Umbenennen"
    finally:
        set_language("en")


# --- selection ------------------------------------------------------------------------------
def test_selection_syncs_both_ways(app: AppController, tables: TablesWidget) -> None:
    a, b = _source(app, "a"), _source(app, "b")
    drain(app)
    tables.view.setCurrentIndex(tables.model.index_of(b))
    assert app.state.current == b
    app.state.current = a
    assert _selected(tables) == a
    # the state changes before the bridge delivers the new step
    app.state.current = new = _head(app, a)
    drain(app)
    assert app.state.current == new
    assert _selected(tables) == new
    app.state.current = a  # now a middle step
    assert _selected(tables) is None
    assert app.state.current == a


def test_deleting_the_current_table(app: AppController, tables: TablesWidget) -> None:
    a, b, c = _source(app, "a"), _source(app, "b"), _source(app, "c")
    head = _head(app, b)
    drain(app)
    app.state.current = head
    app.commands.remove_subtree(head)
    drain(app)
    assert (app.state.current, _selected(tables)) == (b, b)
    app.commands.remove_subtree(b)
    drain(app)
    assert tables.model.ids() == [a, c]
    # removing a row moves Qt's current row: that must not pick another step
    assert app.state.current is None
    assert _selected(tables) is None


# --- rename ---------------------------------------------------------------------------------
def test_rename_is_undoable_and_follows_the_line(app: AppController, tables: TablesWidget) -> None:
    src = _source(app, "data")
    head = _head(app, src)
    drain(app)
    count = app.commands.undo_stack.count()
    index = tables.model.index_of(head)
    assert not tables.model.setData(index, "data", Role.EditRole)  # inherited, unchanged
    assert not tables.model.setData(index, " ", Role.EditRole)
    assert app.commands.undo_stack.count() == count
    assert tables.model.setData(index, "sales", Role.EditRole)
    _head(app, head)
    drain(app)
    assert _rows(tables)[0][0] == "sales"
    app.commands.undo()
    app.commands.undo()
    drain(app)
    assert _rows(tables)[0][0] == "data"


def test_f2_edits_the_name_from_any_column(app: AppController, tables: TablesWidget) -> None:
    src = _source(app, "data")
    drain(app)
    tables.view.setCurrentIndex(tables.model.index(0, 2))
    tables.rename_action.trigger()
    assert _editor(tables.view).text() == "data"
    tables.view.closePersistentEditor(tables.model.index(0, 0))
    _head(app, src)
    drain(app)
    assert app.state.current == src  # a middle step: nothing selected, nothing to rename
    tables.view.reset()
    tables.rename_action.trigger()
    assert tables.view.state() != QtWidgets.QAbstractItemView.State.EditingState


@pytest.mark.parametrize("dock", [TablesWidget, NodeTreeWidget])
def test_background_result_keeps_the_typed_name(
    qtbot, app: AppController, fake: FakeSession, dock: type[TablesWidget | NodeTreeWidget]
) -> None:
    widget = dock(app)
    qtbot.addWidget(widget)
    widget.show()
    src = _source(app, "data")
    drain(app)
    widget.view.edit(widget.model.index_of(src))
    editor = _editor(widget.view)
    assert editor.text() == "data"
    editor.setText("Revenue")
    fake.put(src, frame(3))
    drain(app)
    assert editor.text() == "Revenue"


def test_open_rename_never_lands_on_another_table(app: AppController, tables: TablesWidget) -> None:
    root = _source(app, "root")
    x = _head(app, root, "x")
    a = _head(app, x, "a")
    b = _head(app, root, "b")
    drain(app)
    app.state.current = a
    tables.edit_name()
    _editor(tables.view).setText("typed")
    app.commands.remove_step(x)  # e.g. from the menu: the rows swap, the editor stays open
    drain(app)
    assert tables.model.ids() == [b, a]
    assert [row[0] for row in _rows(tables)] == ["b", "a"]
    assert _selected(tables) == a


def test_rows_are_consistent_during_removal(app: AppController, tables: TablesWidget) -> None:
    a, b, c = _source(app), _source(app), _source(app)
    drain(app)
    seen: list[list[str]] = []
    tables.model.rowsAboutToBeRemoved.connect(lambda *_: seen.append(tables.model.ids()))
    app.commands.remove_subtree(a)
    app.commands.remove_subtree(b)
    d = _source(app)
    drain(app)
    assert tables.model.ids() == [c, d]
    assert all(len(set(ids)) == len(ids) for ids in seen)


# --- main window ----------------------------------------------------------------------------
def test_dock_sits_above_the_steps(qtbot, app: AppController) -> None:
    modules = (
        "datacook.app.docks.dataview",
        "datacook.app.docks.tables",
        "datacook.app.docks.nodetree",
    )
    window = MainWindow(app, modules=modules)
    qtbot.addWidget(window)
    window.show()
    QtCore.QCoreApplication.processEvents()
    upper, lower = window.docks["tables"], window.docks["nodetree"]
    assert upper.y() < lower.y()
    assert upper.height() * 2 < lower.height()
    window.close()


# --- chooser --------------------------------------------------------------------------------
def _chooser(qtbot, app: AppController, current: str, *, multiple: bool) -> TableChooser:
    candidates = [n.id for n in app.session.nodes() if n.id != current]
    dialog = TableChooser(app.session, "Merge", "Second:", candidates, multiple=multiple)
    qtbot.addWidget(dialog)
    return dialog


def _ok(dialog: TableChooser) -> bool:
    return dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).isEnabled()


def test_chooser_offers_tables_first(qtbot, app: AppController) -> None:
    a1, b1 = _source(app, "a"), _source(app, "b")
    a2 = _head(app, a1)
    current = _source(app)
    dialog = _chooser(qtbot, app, current, multiple=False)
    assert dialog.visible_ids() == [a2, b1]
    assert dialog.chosen() == [a2]
    dialog.show_all.setChecked(True)
    assert dialog.visible_ids() == [a1, a2, b1]
    dialog.items.setCurrentRow(0)
    assert dialog.chosen() == [a1]
    dialog.show_all.setChecked(False)  # the choice is hidden now: back to a table
    assert dialog.chosen() == [a2]
    assert _ok(dialog)


def test_chooser_without_another_table(qtbot, app: AppController) -> None:
    src = _source(app)
    middle = _head(app, src)
    current = _head(app, middle)
    dialog = _chooser(qtbot, app, current, multiple=False)
    assert dialog.show_all.isChecked()
    assert not dialog.show_all.isEnabled()
    assert dialog.visible_ids() == [src, middle]
    assert _ok(dialog)


def test_chooser_takes_several_in_the_order_shown(qtbot, app: AppController) -> None:
    a1, b1 = _source(app, "a"), _source(app, "b")
    a2 = _head(app, a1)  # newer than b1, but above it
    current = _source(app)
    dialog = _chooser(qtbot, app, current, multiple=True)
    assert not _ok(dialog)
    dialog.show_all.setChecked(True)
    for row in reversed(range(dialog.items.count())):
        dialog.items.item(row).setCheckState(QtCore.Qt.CheckState.Checked)
    assert dialog.chosen() == [a1, a2, b1]
    dialog.show_all.setChecked(False)
    assert dialog.visible_ids() == [a1, a2, b1]  # checked: stays visible
    assert _ok(dialog)


def test_chooser_tells_equal_branches_apart(qtbot, app: AppController, fake: FakeSession) -> None:
    src = _source(app, "data")
    one, two = _head(app, src), _head(app, src)
    current = _source(app, "other")
    fake.put(current, frame(2))
    dialog = _chooser(qtbot, app, current, multiple=False)
    texts = [dialog.items.item(i).text() for i in range(dialog.items.count())]
    assert len(set(texts)) == len(texts) == 3
    assert one[:6] in texts[1]
    assert two[:6] in texts[2]


def test_merge_uses_the_chooser(qtbot, app: AppController, monkeypatch: pytest.MonkeyPatch) -> None:
    from datacook.app.actions import OpActions

    window = QtWidgets.QMainWindow()
    qtbot.addWidget(window)
    actions = OpActions(app, window)
    left, right = _source(app), _source(app)
    app.state.current = left
    monkeypatch.setattr(TableChooser, "exec", lambda _self: QtWidgets.QDialog.DialogCode.Accepted)
    assert actions.start(combine.Merge.id)
    assert app.state.preview is not None
    assert app.state.preview.inputs == (left, right)
    app.preview.cancel()
    monkeypatch.setattr(TableChooser, "exec", lambda _self: QtWidgets.QDialog.DialogCode.Rejected)
    assert not actions.start(combine.Merge.id)
    assert not actions.start(combine.Concat.id)


def test_undoing_first_step_with_dataview_focus_clears_current_and_redo_works(qtbot) -> None:
    """#143: undoing the only step never leaves a deleted node id in state.current."""
    from datacook.app.controllers import AppController
    from datacook.app.settings import AppSettings
    from datacook.app.slots import SlotState

    app = AppController(settings=AppSettings(selection_debounce_ms=0))
    modules = (
        "datacook.app.docks.dataview",
        "datacook.app.docks.tables",
        "datacook.app.docks.nodetree",
    )
    window = MainWindow(app, modules=modules)
    qtbot.addWidget(window)
    window.show()
    try:
        nid = app.commands.add_node(sources.InlineData.record(data={"a": [1, 2, 3]}), name="data")
        app.state.current = nid
        qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
        table = window.widgets["dataview"].page.viewer.table_data  # ty: ignore[unresolved-attribute]
        table.setFocus()
        QtCore.QCoreApplication.processEvents()

        app.commands.undo()
        QtCore.QCoreApplication.processEvents()
        assert app.state.current is None

        app.commands.redo()
        QtCore.QCoreApplication.processEvents()
        assert app.state.current is None
        # Clicking / selecting the restored step loads its table cleanly
        app.state.current = nid
        qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
        assert app.nodes.slot.holder.df is not None
        assert len(app.nodes.slot.holder.df) == 3
    finally:
        window.close()
