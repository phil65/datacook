"""The first minutes: start screen, recent files, drag & drop, window layout, colour scale."""

from typing import TYPE_CHECKING

import pandas as pd
from prettyqt.qt import QtCore, QtGui
import pytest

from datacook.app import application
from datacook.app.controllers import AppController
from datacook.app.controllers.project import ProjectController
from datacook.app.docks.dataview import DataView
from datacook.app.mainwindow import MainWindow, dropped_paths
from datacook.app.settings import AppSettings
from datacook.app.testing import FakeSession
from datacook.app.widgets import startscreen
from datacook.engine.ops import sources
from tests.app.conftest import drain


if TYPE_CHECKING:
    from collections.abc import Iterator
    import pathlib


@pytest.fixture
def window(qtbot, app: AppController) -> Iterator[MainWindow]:
    win = MainWindow(app)
    qtbot.addWidget(win)
    yield win
    win.close()


def _view(window: MainWindow) -> DataView:
    view = window.centralWidget()
    assert isinstance(view, DataView)
    return view


def _project(window: MainWindow) -> ProjectController:
    assert isinstance(window.project, ProjectController)
    return window.project


def _add_root(app: AppController) -> str:
    nid = app.commands.add_node(sources.InlineData.record(data={"a": [1]}), name="data")
    drain(app)
    return nid


# --- start screen ------------------------------------------------------------------------
def test_start_screen_until_a_table_exists(window: MainWindow, app: AppController) -> None:
    view = _view(window)
    assert view.is_start_shown()
    assert view.start.open_data_button.text() == "Open data file…"
    _add_root(app)
    assert not view.is_start_shown()  # "No step selected" stays for a non-empty project
    _project(window).new()
    drain(app)
    assert view.is_start_shown()


def test_start_screen_actions_go_to_the_project_controller(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    ctl = _project(window)
    monkeypatch.setattr(ctl, "open_data", lambda path=None: calls.append(("data", path)))
    monkeypatch.setattr(ctl, "open", lambda path=None: calls.append(("project", path)))
    monkeypatch.setattr(ctl, "open_sample_dataset", lambda: calls.append(("sample", None)))
    start = _view(window).start
    start.open_data_button.click()
    start.open_project_button.click()
    if start.sample_button.isEnabled():
        start.sample_button.click()
        assert calls[-1] == ("sample", None)
    assert calls[:2] == [("data", None), ("project", None)]


def test_sample_button_without_the_extra(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(startscreen.ReadVegaDataset, "available", classmethod(lambda _c: False))
    start = _view(window).start
    start.retranslate()
    assert not start.sample_button.isEnabled()
    assert not start.sample_hint.isHidden()
    assert "datacook-app[samples]" in start.sample_hint.text()


def test_start_screen_recent_files(
    window: MainWindow, app: AppController, tmp_path: pathlib.Path, monkeypatch
) -> None:
    project = tmp_path / "p.datacook"
    project.write_text("{}")
    data = tmp_path / "d.csv"
    data.write_text("a\n1\n")
    gone = tmp_path / "gone.csv"
    window.show()
    app.state.update_settings(
        recent_files=(str(project),), recent_data_files=(str(gone), str(data))
    )
    start = _view(window).start
    assert start.recent_entries("data") == [(str(gone), False), (str(data), True)]
    buttons = start.recent_buttons["data"]
    assert [b.isEnabled() for b in buttons] == [False, True]
    assert buttons[1].text().startswith("d.csv")
    calls: list[tuple[str, object]] = []
    ctl = _project(window)
    monkeypatch.setattr(ctl, "open_data", lambda path=None: calls.append(("data", path)))
    monkeypatch.setattr(ctl, "open", lambda path=None: calls.append(("project", path)))
    buttons[1].click()
    start.recent_buttons["project"][0].click()
    assert calls == [("data", str(data)), ("project", str(project))]
    # the File menu lists both kinds
    recent_menu = next(
        a.menu() for a in window.menu("file").actions() if a.menu() and "recent" in a.text()
    )
    texts = [a.text() for a in recent_menu.actions() if not a.isSeparator()]
    assert texts == [str(project), str(gone), str(data)]


def test_recent_entries_long_paths_and_ampersands(
    window: MainWindow, app: AppController, tmp_path: pathlib.Path
) -> None:
    """Recent entries: long paths elided, `&` shown as itself, refreshed when shown.

    The hidden start screen must not keep the data view wide.
    """
    folder = tmp_path / ("very_long_folder_name_" * 6) / "R&D"
    folder.mkdir(parents=True)
    data = folder / "Q1&Q2.csv"
    window.show()
    app.state.update_settings(recent_data_files=(str(data),))
    view = _view(window)
    [button] = view.start.recent_buttons["data"]
    assert not button.isEnabled()  # not there yet
    assert button.text().startswith("Q1&&Q2.csv")
    assert "…" in button.text()
    assert view.minimumSizeHint().width() < 400
    _add_root(app)
    data.write_text("a\n1\n")
    _project(window).new()
    drain(app)
    assert view.is_start_shown()
    [button] = view.start.recent_buttons["data"]
    assert button.isEnabled()  # refreshed when shown again


def test_open_data_records_a_recent_data_file(qapp, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(path, index=False)
    app = AppController(settings=AppSettings(selection_debounce_ms=0))
    try:
        ctl = ProjectController(app)
        ctl.exec_dialog = lambda _dialog: True
        assert ctl.open_data(path) is not None
        assert app.state.settings.recent_data_files == (str(path.absolute()),)
    finally:
        app.close()


# --- drag & drop -------------------------------------------------------------------------
def _mime(*paths: pathlib.Path) -> QtCore.QMimeData:
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(p)) for p in paths])
    return mime


def test_drop_files_opens_them_after_the_event(
    window: MainWindow, qtbot, tmp_path: pathlib.Path, monkeypatch
) -> None:
    data = tmp_path / "a.csv"
    data.write_text("a\n1\n")
    opened: list[list[str]] = []
    monkeypatch.setattr(window, "open_files", opened.append)
    mime = _mime(data)
    assert dropped_paths(mime) == [str(data)]
    point = QtCore.QPointF(window.rect().center())
    drop = QtGui.QDropEvent(
        point,
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    window.dropEvent(drop)
    assert drop.isAccepted()
    assert opened == []  # not inside the drop event (dialogs would block the drag source)
    qtbot.waitUntil(lambda: opened == [[str(data)]], timeout=2000)
    # always a copy: a move would let the file manager delete the file
    actions = QtCore.Qt.DropAction
    move_or_copy = QtGui.QDropEvent(
        point,
        actions.MoveAction | actions.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.ShiftModifier,
    )
    assert window._accept_copy(move_or_copy)  # what drag enter / move / drop do
    assert move_or_copy.isAccepted()
    assert move_or_copy.dropAction() == actions.CopyAction
    move_only = QtGui.QDropEvent(
        point,
        actions.MoveAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    window.dropEvent(move_only)
    assert not move_only.isAccepted()
    text = QtCore.QMimeData()
    text.setText("hello")
    assert dropped_paths(text) == []


def test_open_paths_project_first_then_data(
    window: MainWindow, app: AppController, tmp_path: pathlib.Path, monkeypatch
) -> None:
    ctl = _project(window)
    calls: list[tuple[str, object]] = []

    def open_project(path: str) -> bool:
        calls.append(("project", path))
        return path.endswith("1.datacook")  # x.datacook: cancelled

    monkeypatch.setattr(ctl, "open", open_project)
    monkeypatch.setattr(ctl, "open_data", lambda path=None: calls.append(("data", path)))
    messages: list[str] = []
    app.message_posted.connect(lambda m: messages.append(m.text))
    folder = tmp_path / "folder"
    folder.mkdir()
    paths = ["a.csv", "p1.datacook", "b.parquet", "p2.datacook", str(folder)]
    application.open_paths(window, paths)
    assert calls == [("project", "p1.datacook"), ("data", "a.csv"), ("data", "b.parquet")]
    assert any("folder" in m for m in messages)
    assert any("Only one project" in m for m in messages)
    # a project that does not open (cancelled at the unsaved-changes prompt): nothing else
    calls.clear()
    application.open_paths(window, ["x.datacook", "a.csv"])
    assert calls == [("project", "x.datacook")]


# --- window layout -----------------------------------------------------------------------
def test_layout_is_saved_on_close_and_restored(qtbot, app: AppController) -> None:
    first = MainWindow(app)
    qtbot.addWidget(first)
    first.show()
    first.docks["code"].hide()
    first.close()
    settings = app.state.settings
    assert settings.window_state
    assert settings.window_geometry
    second_app = AppController(FakeSession(), settings)
    try:
        second = MainWindow(second_app)
        qtbot.addWidget(second)
        second.show()
        assert second.docks["code"].isHidden()
        assert not second.docks["nodetree"].isHidden()
        second.close()
    finally:
        second_app.close()


def test_invalid_saved_layout_is_ignored(qtbot, qapp) -> None:
    settings = AppSettings(window_state="not base64!", window_geometry="AAAA")
    app = AppController(FakeSession(), settings)
    try:
        win = MainWindow(app)
        qtbot.addWidget(win)
        assert not win.restore_layout()
        win.show()
        win.save_layout()
        good = app.state.settings
        assert win.restore_layout()
        # one valid, one broken value: the valid one applies, the result says "not all"
        app.state.update_settings(window_state="not base64!")
        assert not win.restore_layout()
        app.state.update_settings(window_geometry=None, window_state=good.window_state)
        assert win.restore_layout()
        win.close()
    finally:
        app.close()


def test_reset_layout(window: MainWindow) -> None:
    window.show()
    left = QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
    bottom = QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
    code = window.docks["code"]
    window.addDockWidget(left, code)
    window.docks["tables"].hide()
    window.docks["schema"].setFloating(True)
    assert window.dockWidgetArea(code) == left
    reset = window.findChild(QtGui.QAction, "action-reset-layout")
    assert reset is not None
    reset.trigger()
    assert window.dockWidgetArea(code) == bottom
    assert not code.isHidden()
    assert not window.docks["tables"].isHidden()
    assert not window.docks["schema"].isFloating()
    assert code in window.tabifiedDockWidgets(window.docks["messages"])


def test_fullscreen_toggle(window: MainWindow) -> None:
    action = window.fullscreen_action
    assert QtGui.QKeySequence("F11") in action.shortcuts()
    full = QtCore.Qt.WindowState.WindowFullScreen
    action.trigger()
    assert window.windowState() & full
    action.trigger()
    assert not window.windowState() & full
    assert not action.isChecked()


# --- colour scale ------------------------------------------------------------------------
def test_colour_scale_is_off_by_default_and_toggled_in_the_view_menu(
    window: MainWindow, app: AppController
) -> None:
    assert AppSettings().color_scale is False
    view = _view(window)
    assert not view.pages["node"].model.get_color_values()
    action = window.findChild(QtGui.QAction, "action-color-scale")
    assert action is not None
    assert action in window.menu("view").actions()
    action.trigger()
    assert app.state.settings.color_scale
    assert all(page.model.get_color_values() for page in view.pages.values())
    # the column header menu has the same switch, in sync
    _add_root(app)
    menu = view.header_menu("a", "node")
    entry = next(a for a in menu.actions() if a.objectName() == "color-scale")
    assert entry.isChecked()
    entry.trigger()
    assert not app.state.settings.color_scale
    assert not action.isChecked()


def test_old_color_values_setting_is_ignored() -> None:
    assert AppSettings.model_validate({"color_values": True}).color_scale is False
