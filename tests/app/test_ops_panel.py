"""The operations panel: browsing, search, keys, recently used, back link, column menu.

Also the column header's "Transform" menu and required values in the form.

The owner's design (2026-12-12): the params dock is one panel with a browse state (a
category tree of every op, a search field, "Recently used") and the edit state of #72.
"""

from typing import TYPE_CHECKING

import pandas as pd
from prettyqt.custom_widgets.filtertree import RECENT_ID
from prettyqt.qt import QtCore, QtTest, QtWidgets
import pytest

from datacook import i18n
from datacook.app.actions import CATEGORY_ORDER, RECENT_LIMIT
from datacook.app.controllers.project import ProjectController
from datacook.app.docks.dataview import DataView
from datacook.app.docks.params import ParamsPanel
from datacook.app.docks.schema import SchemaWidget
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings
from datacook.app.widgets.columnchooser import ColumnChooser
from datacook.engine.ops import missing, rows, sources
from tests.app.conftest import drain


if TYPE_CHECKING:
    from collections.abc import Iterator
    import pathlib

    from prettyqt.custom_widgets import FilterTree

    from datacook.app.controllers import AppController
    from datacook.app.testing import FakeSession


Key = QtCore.Qt.Key
DATA = pd.DataFrame({
    "x": [3, 1, 2],
    "s": pd.Series(["c", "a", "b"], dtype="string[pyarrow]"),
    "t": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
})


@pytest.fixture
def window(app: AppController, qtbot) -> Iterator[MainWindow]:
    app.state.update_settings(preview_debounce_ms=0)
    modules = (
        "datacook.app.docks.dataview",
        "datacook.app.docks.nodetree",
        "datacook.app.docks.params",
        "datacook.app.actions",
    )
    win = MainWindow(app, modules=modules)
    qtbot.addWidget(win)
    win.show()
    yield win
    win.close()
    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    i18n.set_language(None)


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


def _group(browser: FilterTree, group_id: str) -> QtWidgets.QTreeWidgetItem:
    row = browser.group_row(group_id)
    assert row is not None
    return row


def _blocked(browser: FilterTree, op_id: str) -> str | None:
    """Why the browser shows `op_id` disabled (None: enabled)."""
    item = browser.get_item(op_id)
    assert item is not None
    return None if item.enabled else item.disabled_reason


def _click(tree: QtWidgets.QTreeWidget, item: QtWidgets.QTreeWidgetItem) -> None:
    tree.scrollToItem(item)
    center = tree.visualItemRect(item).center()
    QtTest.QTest.mouseClick(tree.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=center)


# --- the tree ----------------------------------------------------------------------------


def test_tree_lists_every_op_by_category_in_menu_order(
    app: AppController, window: MainWindow
) -> None:
    browser = _panel(window).browser
    assert _panel(window).is_browsing()
    registry = app.session.registry
    used = {op.category.id for op in registry}
    expected_groups = [c.id for c in CATEGORY_ORDER if c.id in used]
    assert browser.visible_groups() == expected_groups  # no recent ops yet: no such group
    assert sorted(browser.visible_ids()) == sorted(registry.ids())
    for category in expected_groups:
        in_registry = [op.id for op in registry if op.category.id == category]
        assert browser.visible_ids(category) == in_registry
    # the category rows carry the translated titles, op rows the op titles
    assert _group(browser, "text").text(0) == "Text"
    item = browser.item_row("fill_missing")
    assert item is not None
    assert item.text(0) == "Fill missing values"
    assert "Replace missing values" in item.toolTip(0)


def test_ops_that_cannot_start_look_disabled_with_a_reason(
    app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    browser = _panel(window).browser
    assert "Select a step first" in (_blocked(browser, "head") or "")
    row = browser.item_row("head")
    assert row is not None
    assert "Select a step first" in row.toolTip(0)
    assert _blocked(browser, "read_csv") is None  # imports start a new table
    _root(app, fake)
    assert _blocked(browser, "head") is None
    assert "second table" in (_blocked(browser, "merge") or "")  # only one table so far
    other = app.commands.add_node(sources.InlineData.record(data={"y": [1]}))
    drain(app)
    assert _blocked(browser, "merge") is None
    app.commands.remove_subtree(other)
    drain(app)
    assert _blocked(browser, "merge") is not None


# --- search ------------------------------------------------------------------------------


def test_search_filters_highlights_and_restores(app: AppController, window: MainWindow) -> None:
    browser = _panel(window).browser
    _group(browser, "text").setExpanded(True)
    browser.set_filter("missing")
    shown = browser.visible_ids()
    assert "fill_missing" in shown
    assert "sort_rows" not in shown
    registry = app.session.registry
    for op_id in shown:
        op = registry.get(op_id)
        text = f"{op.title} {op.description} {op.category.title} {op.id}".lower()
        assert "missing" in text
    assert "nan" in browser.visible_groups()
    assert _group(browser, "nan").isExpanded()
    assert browser.delegate.query == "missing"
    # the best match (title starts with the term) is selected: Enter starts it
    current = browser.get_current_id()
    assert current is not None
    assert str(registry.get(current).title).lower().startswith("missing")
    # every term must match; pandas names and ids count
    browser.set_filter("fillna")
    assert browser.visible_ids() == ["fill_missing"]
    browser.set_filter("sort_values")
    assert browser.visible_ids() == ["sort_rows"]
    browser.set_filter("no such operation")
    assert browser.visible_ids() == []
    assert browser.empty_label.isVisibleTo(browser)
    # cleared: everything back, the groups as the user left them
    browser.clear_filter()
    assert sorted(browser.visible_ids()) == sorted(registry.ids())
    assert _group(browser, "text").isExpanded()
    assert not _group(browser, "nan").isExpanded()
    assert not browser.empty_label.isVisibleTo(browser)


def test_search_follows_the_language(app: AppController, window: MainWindow) -> None:
    from datacook.app.application import set_language

    browser = _panel(window).browser
    set_language(app, "de")
    assert window.docks["params"].windowTitle() == "Operationen"
    item = browser.item_row("fill_missing")
    assert item is not None
    assert item.text(0) == str(missing.FillMissing.title) != "Fill missing values"
    browser.set_filter(str(missing.FillMissing.title).split()[0].lower())
    assert "fill_missing" in browser.visible_ids()
    browser.set_filter("fill missing")  # the English title still finds it
    assert "fill_missing" in browser.visible_ids()
    assert _panel(window).back_button.text().endswith("Operationen")


# --- starting ops ------------------------------------------------------------------------


def test_click_starts_the_op_and_switches_to_the_form(
    qtbot, app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    panel = _panel(window)
    browser = panel.browser
    group = _group(browser, "rows")
    _click(browser.tree, group)  # a category row opens / closes
    assert group.isExpanded()
    _click(browser.tree, group)
    assert not group.isExpanded()
    group.setExpanded(True)
    item = browser.item_row(rows.Head.id)
    assert item is not None
    _click(browser.tree, item)
    spec = app.state.preview
    assert spec is not None
    assert (spec.mode, spec.op_id, spec.inputs) == ("add", rows.Head.id, (root,))
    assert not panel.is_browsing()
    assert panel.stack.currentWidget() is panel.edit_page
    qtbot.waitUntil(lambda: window.focusWidget() is panel.apply_button)  # #72: focus
    assert panel.flash is not None
    # Discard: back to browsing, the search field has the focus
    panel.cancel_button.click()
    assert panel.is_browsing()


def test_keyboard_search_down_enter(
    qtbot, app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    panel = _panel(window)
    browser = panel.browser
    browser.focus_search()
    qtbot.waitUntil(lambda: window.focusWidget() is browser.search)
    QtTest.QTest.keyClicks(browser.search, "sort")
    assert browser.visible_ids() == ["sort_columns", "sort_rows"] or "sort_rows" in (
        browser.visible_ids()
    )
    QtTest.QTest.keyClick(browser.search, Key.Key_Down)
    assert window.focusWidget() is browser.tree
    current = browser.tree.currentItem()
    assert current is not None
    while browser.get_current_id() != "sort_rows":
        QtTest.QTest.keyClick(browser.tree, Key.Key_Down)
    QtTest.QTest.keyClick(browser.tree, Key.Key_Return)
    spec = app.state.preview
    assert spec is not None
    assert (spec.op_id, spec.inputs) == ("sort_rows", (root,))
    app.preview.cancel()
    # Enter in the search field starts the best match; Esc clears the search
    assert panel.is_browsing()
    browser.focus_search()
    QtTest.QTest.keyClicks(browser.search, "fillna")
    QtTest.QTest.keyClick(browser.search, Key.Key_Return)
    assert app.state.preview is not None
    assert app.state.preview.op_id == "fill_missing"
    app.preview.cancel()
    browser.focus_search()
    browser.search.setText("sort")
    QtTest.QTest.keyClick(browser.search, Key.Key_Escape)
    assert browser.search.text() == ""
    # Up on the first row goes back to the search field, typing in the tree searches
    QtTest.QTest.keyClick(browser.search, Key.Key_Down)
    assert window.focusWidget() is browser.tree
    QtTest.QTest.keyClick(browser.tree, Key.Key_Up)
    assert window.focusWidget() is browser.search
    QtTest.QTest.keyClick(browser.search, Key.Key_Down)
    QtTest.QTest.keyClicks(browser.tree, "piv")
    assert window.focusWidget() is browser.search
    assert browser.search.text() == "piv"
    QtTest.QTest.keyClick(browser.search, Key.Key_Down)
    QtTest.QTest.keyClick(browser.tree, Key.Key_Escape)
    assert browser.search.text() == ""
    assert window.focusWidget() is browser.search


def test_a_blocked_op_says_why(app: AppController, window: MainWindow) -> None:
    messages = []
    app.message_posted.connect(messages.append)
    browser = _panel(window).browser
    _group(browser, "rows").setExpanded(True)
    item = browser.item_row(rows.Head.id)
    assert item is not None
    _click(browser.tree, item)
    assert app.state.preview is None
    assert "Select a step first" in messages[-1].text


def test_palette_and_edit_step_switch_to_the_form(
    app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    panel = _panel(window)
    assert window.op_actions is not None
    window.op_actions.actions["sort_rows"].trigger()
    assert not panel.is_browsing()
    app.preview.cancel()
    assert panel.is_browsing()
    window.op_actions.edit_current()
    assert not panel.is_browsing()
    assert app.state.preview is not None
    assert app.state.preview.target == root


# --- back link ---------------------------------------------------------------------------


def test_back_link_discards_and_asks_only_if_changed(
    app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    panel = _panel(window)
    asked: list[bool] = []
    answer = [False]

    def confirm() -> bool:
        asked.append(True)
        return answer[0]

    panel.confirm_back = confirm
    # unchanged form: back without a question
    app.preview.start_add(rows.Head.id, [root])
    assert not panel.form_changed()
    panel.back_button.click()
    assert app.state.preview is None
    assert asked == []
    assert panel.is_browsing()
    # changed: asked; "keep editing" keeps the preview
    app.preview.start_add(rows.Head.id, [root])
    assert panel.form is not None
    panel.form.get_editor("n").setValue(3)  # ty: ignore[unresolved-attribute]
    assert panel.form_changed()
    panel.back_button.click()
    assert asked == [True]
    assert app.state.preview is not None
    assert not panel.is_browsing()
    answer[0] = True
    panel.back_button.click()
    assert app.state.preview is None
    assert panel.is_browsing()
    assert app.session.children(root) == ()
    # editing a step: unchanged params go back without asking, the step stays as it was
    app.preview.start_edit(root)
    asked.clear()
    assert panel.back()
    assert asked == []


def test_a_changed_form_is_not_dropped_without_asking(
    app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    """Another operation, an edit, New, Open and closing the window ask like the back link."""
    root = _root(app, fake)
    other = app.commands.add_node(rows.Head.record(n=1), [root])
    drain(app)
    app.commands.set_clean()  # nothing but the form is unsaved
    panel = _panel(window)
    project = ProjectController(app, window)
    project.ask_save_changes = lambda: pytest.fail("nothing to save")
    asked: list[bool] = []
    answer = [False]

    def confirm() -> bool:
        asked.append(True)
        return answer[0]

    panel.confirm_back = confirm
    leave = {
        "operation": lambda: app.preview.start_add(rows.Tail.id, [root]).op_id == rows.Tail.id,
        "edit": lambda: app.preview.start_edit(other).target == other,
        "new": project.new,
        "close": project.close_requested,
    }
    for name in ("operation", "edit", "close", "new"):  # the last one empties the session
        app.preview.start_add(rows.Head.id, [root])
        asked.clear()
        answer[0] = False
        assert panel.form is not None
        panel.form.get_editor("n").setValue(3)  # ty: ignore[unresolved-attribute]
        assert not leave[name]()
        assert app.preview.spec is not None
        assert app.preview.spec.op_id == rows.Head.id
        assert panel.form.get_raw_value()["n"] == 3
        answer[0] = True
        assert leave[name]()
        assert asked == [True, True]
        app.preview.cancel()
    # an unchanged form, and one that was just applied, are no question
    root = _root(app, fake)
    asked.clear()
    app.preview.start_add(rows.Head.id, [root])
    app.preview.start_add(rows.Head.id, [root])
    assert panel.form is not None
    panel.form.get_editor("n").setValue(3)  # ty: ignore[unresolved-attribute]
    assert panel.apply() is not None
    assert app.preview.committing
    app.preview.start_add(rows.Head.id, [root])
    assert asked == []
    app.preview.cancel()


# --- recently used -----------------------------------------------------------------------


def test_recently_used_is_recorded_and_persisted(
    app: AppController, fake: FakeSession, window: MainWindow, tmp_path: pathlib.Path
) -> None:
    root = _root(app, fake)
    browser = _panel(window).browser
    assert RECENT_ID not in browser.visible_groups()
    app.preview.start_add(rows.Head.id, [root])
    app.preview.commit()
    drain(app)
    app.state.current = root
    app.preview.start_add(rows.Tail.id, [root])
    app.preview.commit()
    drain(app)
    assert app.state.settings.recent_ops == (rows.Tail.id, rows.Head.id)
    assert browser.visible_groups()[0] == RECENT_ID
    assert browser.visible_ids(RECENT_ID) == [rows.Tail.id, rows.Head.id]
    assert _group(browser, RECENT_ID).isExpanded()
    # discarded previews and edits do not count; the list is bounded
    app.state.current = root
    app.preview.start_add(rows.SortRows.id, [root])
    app.preview.cancel()
    app.preview.start_edit(root)
    app.preview.commit()
    drain(app)
    assert app.state.settings.recent_ops == (rows.Tail.id, rows.Head.id)
    assert window.op_actions is not None
    for op_id in list(app.session.registry.ids())[: RECENT_LIMIT + 2]:
        window.op_actions.record_recent(op_id)
    assert len(app.state.settings.recent_ops) == RECENT_LIMIT
    # a recent row starts the op like its category row
    recent = app.state.settings.recent_ops
    item = browser.item_row(recent[0], RECENT_ID)
    assert item is not None
    assert browser.item_row(recent[0]) is not item
    # hidden while searching (no duplicates)
    browser.set_filter("a")
    assert RECENT_ID not in browser.visible_groups()
    browser.clear_filter()
    # persisted with the settings file
    path = tmp_path / "settings.json"
    app.state.settings.save(path)
    assert AppSettings.load(path).recent_ops == recent


# --- column header: Transform '<column>' ------------------------------------------------


def _transform_actions(menu: QtWidgets.QMenu) -> dict[str, QtWidgets.QWidget]:
    found = {}
    for action in menu.actions():
        if (sub := action.menu()) is not None:
            for inner in sub.actions():
                found[inner.data()] = inner
    return found


def test_header_menu_transform_prefills_the_column(
    app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    view = window.widgets["dataview"]
    assert isinstance(view, DataView)
    menu = view.header_menu("x", "node")
    transform = menu.findChild(QtWidgets.QMenu, "menu-transform-column")
    assert transform is not None
    assert transform.title() == "Transform 'x'"
    numeric = _transform_actions(transform)
    assert "abs" in numeric
    assert "sort_rows" in numeric  # any column kind
    assert "str_case" not in numeric  # text only
    assert "dt_parts" not in numeric
    assert "pivot" not in numeric  # several column params: ambiguous
    assert "merge" not in numeric  # two inputs
    assert "corr" not in numeric  # pointless for one column
    text = _transform_actions(view.header_menu("s", "node").findChild(QtWidgets.QMenu))
    assert "str_case" in text
    assert "abs" not in text
    dates = _transform_actions(view.header_menu("t", "node").findChild(QtWidgets.QMenu))
    assert "dt_parts" in dates
    assert "set_time_column" in dates
    # the op starts with the column filled in (a list or one name)
    text["str_case"].trigger()  # ty: ignore[unresolved-attribute]
    panel = _panel(window)
    spec = app.state.preview
    assert spec is not None
    assert (spec.op_id, spec.inputs) == ("str_case", (root,))
    assert panel.form is not None
    assert panel.form.get_editor("columns").get_value() == ["s"]  # ty: ignore[unresolved-attribute]
    assert spec.params is not None  # the rest has defaults: the preview runs
    assert not panel.is_browsing()
    app.preview.cancel()
    dates["dt_parts"].trigger()  # ty: ignore[unresolved-attribute]
    assert panel.form is not None
    assert panel.form.get_editor("column").get_value() == "t"  # ty: ignore[unresolved-attribute]
    app.preview.cancel()
    # the preview table's header has no Transform menu (that table is not a step)
    assert view.header_menu("x", "preview").findChild(QtWidgets.QMenu) is None


def test_column_list_has_the_transform_menu(qtbot, app: AppController, fake: FakeSession) -> None:
    modules = ("datacook.app.docks.schema", "datacook.app.docks.params", "datacook.app.actions")
    win = MainWindow(app, modules=modules)
    qtbot.addWidget(win)
    win.show()
    root = _root(app, fake)
    columns = win.widgets["schema"]
    assert isinstance(columns, SchemaWidget)
    menu = columns.column_menu("s")
    assert menu is not None
    transform = menu.findChild(QtWidgets.QMenu, "menu-transform-column")
    assert transform is not None
    assert transform.title() == "Transform 's'"
    found = _transform_actions(transform)  # the data view header's menu (by column kind)
    assert "str_case" in found
    assert "abs" not in found
    found["str_case"].trigger()  # ty: ignore[unresolved-attribute]
    spec = app.state.preview
    assert spec is not None
    assert (spec.op_id, spec.inputs) == ("str_case", (root,))
    panel = _panel(win)
    assert panel.form is not None
    assert panel.form.get_editor("columns").get_value() == ["s"]  # ty: ignore[unresolved-attribute]
    # while the preview is displayed the list shows the preview's columns: no menu
    app.state.display = "preview"
    assert columns.column_menu("s") is None
    app.preview.cancel()
    win.close()


# --- required values ---------------------------------------------------------------------


def test_empty_fill_value_is_invalid_and_gets_the_focus(
    qtbot, app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    panel = _panel(window)
    app.preview.start_add(missing.FillMissing.id, [root])
    assert panel.form is not None
    editor = panel.form.get_editor("value")
    assert panel.form.get_errors() == {"value": "Enter a value."}
    assert not panel.apply_button.isEnabled()
    qtbot.waitUntil(lambda: window.focusWidget() is editor)
    editor.setText("0")  # ty: ignore[unresolved-attribute]
    assert panel.form.get_value() == missing.FillMissing.Params(value=0)
    editor.setText('""')  # ty: ignore[unresolved-attribute]  # an empty string, typed as JSON
    assert panel.form.get_value() == missing.FillMissing.Params(value="")
    app.preview.cancel()
    # editing a step that fills with "" shows it as JSON, so it reads back the same
    node = app.commands.add_node(missing.FillMissing.record(value=""), [root])
    app.preview.start_edit(node)
    assert panel.form is not None
    assert panel.form.get_editor("value").text() == '""'  # ty: ignore[unresolved-attribute]
    assert panel.form.get_value() == missing.FillMissing.Params(value="")
    app.preview.cancel()


def test_required_column_is_invalid_when_empty(
    qtbot, app: AppController, fake: FakeSession, window: MainWindow
) -> None:
    root = _root(app, fake)
    panel = _panel(window)
    app.preview.start_add("cat_as_ordered", [root])
    assert panel.form is not None
    assert panel.form.get_errors() == {"column": "Choose a column."}
    editor = panel.form.get_editor("column")
    qtbot.waitUntil(
        lambda: editor.isAncestorOf(window.focusWidget()) or window.focusWidget() is editor
    )
    app.preview.cancel()
    chooser = ColumnChooser(["a"])
    assert chooser.get_value() is None
    chooser.set_value("a")
    assert chooser.get_value() == "a"


def test_selecting_the_tab_focuses_the_search(qtbot, app: AppController) -> None:
    modules = ("datacook.app.docks.params", "datacook.app.docks.schema", "datacook.app.actions")
    win = MainWindow(app, modules=modules)
    qtbot.addWidget(win)
    win.show()
    win.activateWindow()
    qtbot.waitUntil(win.isActiveWindow)
    panel = _panel(win)
    win.docks["schema"].raise_()
    qtbot.waitUntil(lambda: panel.visibleRegion().isEmpty())
    win.docks["params"].raise_()
    qtbot.waitUntil(lambda: win.focusWidget() is panel.browser.search)
    win.close()
