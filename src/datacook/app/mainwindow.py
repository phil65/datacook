"""MainWindow shell: dock areas, menus, status bar; filled by the UI modules.

Docks are built from `DockSpec`s of the modules in `uimodules.UI_MODULES`; the window owns
no data and no behaviour beyond layout, menus, the window title (project file name + dirty
marker) and the unsaved-changes check on close (delegated to `window.project`, the
`ProjectController`, when installed).

Window layout: geometry and dock state are saved in the settings on close
(`AppSettings.window_geometry` / `window_state`, base64) and restored when the window is
built; View > Reset layout puts every dock back where the specs say, F11 toggles full
screen. Files dropped from the OS go to `application.open_paths` (projects, recipes, data
files), after the drop event has returned.
"""

import base64
import contextlib
import pathlib
from typing import TYPE_CHECKING, Protocol

from prettyqt.qt import QtCore, QtGui, QtWidgets
from prettyqt.widgets import activate_dock

from datacook.app import style, uimodules
from datacook.i18n import _
lazy from datacook.app.application import open_paths


if TYPE_CHECKING:
    from types import ModuleType

    from datacook.app.actions import OpActions
    from datacook.app.controllers import AppController
    from datacook.app.uimodules import DockSpec


_AREAS = {
    "left": QtCore.Qt.DockWidgetArea.LeftDockWidgetArea,
    "right": QtCore.Qt.DockWidgetArea.RightDockWidgetArea,
    "bottom": QtCore.Qt.DockWidgetArea.BottomDockWidgetArea,
}

MENUS = {
    "file": _("&File"),
    "edit": _("&Edit"),
    "view": _("&View"),
    "steps": _("&Steps"),
    "help": _("&Help"),
}
"""Menu keys for `MainWindow.menu()`, in menu bar order."""

DOCK_SIZES = {"left": 340, "right": 340, "bottom": 210}
"""Initial width (left / right) or height (bottom) of the dock areas in pixels."""

LAYOUT_VERSION = 1
"""Version of the saved dock state: raise it when the docks change so much that an old
layout should not be restored."""


def _encode(data: QtCore.QByteArray) -> str:
    return base64.b64encode(bytes(data.data())).decode("ascii")


def _decode(text: str) -> QtCore.QByteArray | None:
    try:
        return QtCore.QByteArray(base64.b64decode(text, validate=True))
    except ValueError:
        return None


def dropped_paths(mime: QtCore.QMimeData) -> list[str]:
    """Local files of a drag from the OS (file manager), with the OS path separators."""
    if not mime.hasUrls():
        return []
    # QUrl gives "/" on Windows too; the reader step and recent files keep the native form
    return [str(pathlib.Path(url.toLocalFile())) for url in mime.urls() if url.isLocalFile()]


class CloseGuard(Protocol):
    """What the window asks before closing (the `ProjectController`)."""

    def close_requested(self) -> bool:
        """False: keep the window open (unsaved changes, user cancelled)."""
        ...


class MainWindow(QtWidgets.QMainWindow):
    def __init__(
        self,
        app: AppController,
        modules: tuple[str, ...] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.app = app
        self.setObjectName("datacook-main")
        self.docks: dict[str, QtWidgets.QDockWidget] = {}
        """Dock id -> QDockWidget (its `widget()` is what the spec created)."""
        self.widgets: dict[str, QtWidgets.QWidget] = {}
        """Dock id -> created widget (also central / status widgets)."""
        self.specs: dict[str, DockSpec] = {}
        self._menus: dict[str, QtWidgets.QMenu] = {}
        self._closed = False
        self.project: CloseGuard | None = None
        """Set by `controllers.project.install()`: asked on close (unsaved changes)."""
        self.recipes: QtCore.QObject | None = None
        """Set by `docks.recipes`: the `RecipeController` (recipe library, apply)."""
        self.op_actions: OpActions | None = None
        """Set by `actions.install()`: starts ops (Steps menu, palette, panel, column menu)."""
        self.project_path: pathlib.Path | None = None
        """The project file shown in the title (None: not saved yet)."""
        for key in MENUS:
            self.menu(key)
        self._add_edit_actions()
        self.setDockNestingEnabled(True)
        self.statusBar()
        self.resize(1400, 900)
        names = uimodules.UI_MODULES if modules is None else modules
        self.modules: list[ModuleType] = uimodules.load_modules(names)
        for module in self.modules:
            for spec in getattr(module, "DOCKS", ()):
                self.add_dock(spec)
        if self.centralWidget() is None:
            placeholder = QtWidgets.QLabel(str(_("No data view installed")))
            placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.setCentralWidget(placeholder)
        for module in self.modules:
            install = getattr(module, "install", None)
            if install is not None:
                install(app, self)
        # whatever order the modules added them in
        self._activate_first_tabs()
        self._initial_dock_sizes()
        self._add_window_actions()
        self.restore_layout()
        self.setAcceptDrops(True)
        style.apply(self)
        app.commands.undo_stack.cleanChanged.connect(self._update_title)
        app.state.language_changed.connect(self.retranslate)
        self._update_title()

    # --- building ----------------------------------------------------------------------
    def add_dock(self, spec: DockSpec) -> QtWidgets.QWidget:
        if spec.id in self.specs:
            msg = f"dock {spec.id!r} registered twice"
            raise ValueError(msg)
        widget = spec.create(self.app, self)
        self.specs[spec.id] = spec
        self.widgets[spec.id] = widget
        if spec.area == "central":
            self.setCentralWidget(widget)
            return widget
        if spec.area == "status":
            self.statusBar().addPermanentWidget(widget)
            return widget
        dock = QtWidgets.QDockWidget(str(spec.title), self)
        dock.setObjectName(spec.id)
        dock.setWidget(widget)
        self._place_dock(spec, dock)
        self.docks[spec.id] = dock
        self.menu("view").addAction(dock.toggleViewAction())
        return widget

    def _place_dock(self, spec: DockSpec, dock: QtWidgets.QDockWidget) -> None:
        self.addDockWidget(_AREAS[spec.area], dock)
        if spec.tabify_with and spec.tabify_with in self.docks:
            self.tabifyDockWidget(self.docks[spec.tabify_with], dock)
        dock.setVisible(spec.visible)

    def _activate_first_tabs(self) -> None:
        """The first dock of a tab group is the visible tab (Code before Messages, ...)."""
        for spec in self.specs.values():
            if spec.tabify_with in self.docks and not self.docks[spec.tabify_with].isHidden():
                activate_dock(self.docks[spec.tabify_with], focus=False)

    def _initial_dock_sizes(self) -> None:
        """Room for the step names in a deep tree, the params form and the code pane."""
        horizontal, vertical = QtCore.Qt.Orientation.Horizontal, QtCore.Qt.Orientation.Vertical
        for area, size, orientation in (
            ("left", DOCK_SIZES["left"], horizontal),
            ("right", DOCK_SIZES["right"], horizontal),
            ("bottom", DOCK_SIZES["bottom"], vertical),
        ):
            specs = [
                spec
                for spec in self.specs.values()
                if spec.area == area and spec.id in self.docks and not spec.tabify_with
            ]
            docks = [self.docks[spec.id] for spec in specs]
            if docks:
                self.resizeDocks(docks, [size] * len(docks), orientation)
            if len(docks) > 1 and area != "bottom":  # stacked
                total = sum(spec.stretch for spec in specs)
                heights = [self.height() * spec.stretch // total for spec in specs]
                self.resizeDocks(docks, heights, vertical)

    def _add_window_actions(self) -> None:
        """View > Full screen (F11), Reset layout."""
        view = self.menu("view")
        view.addSeparator()
        self.fullscreen_action = QtGui.QAction(self)
        self.fullscreen_action.setObjectName("action-fullscreen")
        self.fullscreen_action.setCheckable(True)
        keys = [QtGui.QKeySequence("F11")]
        for key in QtGui.QKeySequence.keyBindings(QtGui.QKeySequence.StandardKey.FullScreen):
            if key not in keys:
                keys.append(key)
        self.fullscreen_action.setShortcuts(keys)
        self.fullscreen_action.toggled.connect(self.set_fullscreen)
        view.addAction(self.fullscreen_action)
        self.reset_layout_action = QtGui.QAction(self)
        self.reset_layout_action.setObjectName("action-reset-layout")
        self.reset_layout_action.triggered.connect(lambda _checked=False: self.reset_layout())
        view.addAction(self.reset_layout_action)
        self._retranslate_window_actions()

    def _retranslate_window_actions(self) -> None:
        self.fullscreen_action.setText(str(_("Full screen")))
        self.reset_layout_action.setText(str(_("Reset layout")))

    def menu(self, key: str, title: object = None) -> QtWidgets.QMenu:
        """The menu `key` ("file", "edit", "view", "steps", "help" or a new one)."""
        if key not in self._menus:
            text = str(title if title is not None else MENUS.get(key, key))
            menu = self.menuBar().addMenu(text)
            menu.setObjectName(f"menu-{key}")
            self._menus[key] = menu
        return self._menus[key]

    def _add_edit_actions(self) -> None:
        stack = self.app.commands.undo_stack
        edit = self.menu("edit")
        self.undo_action = QtGui.QAction(self)
        self.undo_action.setShortcut("Ctrl+Z")
        self.undo_action.triggered.connect(stack.undo)
        self.redo_action = QtGui.QAction(self)
        self.redo_action.setShortcut("Ctrl+Shift+Z")
        self.redo_action.triggered.connect(stack.redo)
        self._undo_text = stack.undoText()
        self._redo_text = stack.redoText()
        stack.canUndoChanged.connect(self.undo_action.setEnabled)
        stack.canRedoChanged.connect(self.redo_action.setEnabled)
        stack.undoTextChanged.connect(self._on_undo_text_changed)
        stack.redoTextChanged.connect(self._on_redo_text_changed)
        self.undo_action.setEnabled(stack.canUndo())
        self.redo_action.setEnabled(stack.canRedo())
        self._update_undo_actions()
        edit.addAction(self.undo_action)
        edit.addAction(self.redo_action)

    def _on_undo_text_changed(self, text: str) -> None:
        self._undo_text = text
        self._update_undo_actions()

    def _on_redo_text_changed(self, text: str) -> None:
        self._redo_text = text
        self._update_undo_actions()

    def _update_undo_actions(self) -> None:
        self.undo_action.setText(f"{_('Undo')} {self._undo_text}".strip())
        self.redo_action.setText(f"{_('Redo')} {self._redo_text}".strip())

    # --- layout ------------------------------------------------------------------------
    def set_fullscreen(self, on: bool) -> None:
        """Full screen on / off (keeps a maximized window maximized afterwards)."""
        state = self.windowState()
        full = QtCore.Qt.WindowState.WindowFullScreen
        self.setWindowState(state | full if on else state & ~full)
        if self.fullscreen_action.isChecked() != on:
            self.fullscreen_action.setChecked(on)

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        action = getattr(self, "fullscreen_action", None)
        if action is not None and event.type() == QtCore.QEvent.Type.WindowStateChange:
            full = self.isFullScreen()
            if action.isChecked() != full:  # e.g. changed by the window manager
                action.setChecked(full)
        super().changeEvent(event)

    def reset_layout(self) -> None:
        """Every dock back to its spec's area, tab group, visibility and initial size."""
        specs = [spec for spec in self.specs.values() if spec.id in self.docks]
        for spec in specs:
            dock = self.docks[spec.id]
            dock.setFloating(False)
            self.removeDockWidget(dock)
        for spec in specs:
            self._place_dock(spec, self.docks[spec.id])
        self._activate_first_tabs()
        self._initial_dock_sizes()

    def save_layout(self) -> None:
        """Window geometry and dock state into the settings (saved with them)."""
        self.app.state.update_settings(
            window_geometry=_encode(self.saveGeometry()),
            window_state=_encode(self.saveState(LAYOUT_VERSION)),
        )

    def restore_layout(self) -> bool:
        """Geometry and dock state from the settings.

        True if something was stored and everything stored was restored (an invalid
        value is skipped, the other one still applies).
        """
        settings = self.app.state.settings
        results: list[bool] = []
        if settings.window_geometry:
            data = _decode(settings.window_geometry)
            results.append(data is not None and self.restoreGeometry(data))
        if settings.window_state:
            data = _decode(settings.window_state)
            results.append(data is not None and self.restoreState(data, LAYOUT_VERSION))
        return bool(results) and all(results)

    # --- drag & drop -------------------------------------------------------------------
    @staticmethod
    def _accept_copy(event: QtGui.QDropEvent) -> bool:
        """Accept a file drag as a copy: never a move (the source would delete the file)."""
        copy = QtCore.Qt.DropAction.CopyAction
        if not dropped_paths(event.mimeData()) or not event.possibleActions() & copy:
            event.ignore()
            return False
        event.setDropAction(copy)
        event.accept()
        return True

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:  # noqa: N802
        self._accept_copy(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:  # noqa: N802
        self._accept_copy(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:  # noqa: N802
        if not self._accept_copy(event):
            return
        paths = dropped_paths(event.mimeData())
        # after the drop returns: dialogs (reader, unsaved changes) must not block the
        # drag source (the file manager) while they are open
        QtCore.QTimer.singleShot(0, self, lambda: self.open_files(paths))

    def open_files(self, paths: list[str]) -> None:
        """Open dropped files: a project, recipes, data files (reader dialog each)."""
        open_paths(self, paths)

    # --- state -------------------------------------------------------------------------
    def retranslate(self, _language: object = None) -> None:
        for key, menu in self._menus.items():
            if key in MENUS:
                menu.setTitle(str(MENUS[key]))
        for dock_id, dock in self.docks.items():
            dock.setWindowTitle(str(self.specs[dock_id].title))
        self._retranslate_window_actions()
        self._update_undo_actions()
        self._update_title()

    def set_project_path(self, path: pathlib.Path | None) -> None:
        self.project_path = path
        self._update_title()

    def _update_title(self, clean: bool | None = None) -> None:
        # `clean` comes from `cleanChanged`, which QUndoStack also emits from its
        # destructor (clear()): do not touch the stack then.
        if clean is None:
            clean = self.app.commands.is_clean()
        name = self.project_path.name if self.project_path else str(_("Untitled"))
        self.setWindowTitle(f"{name}{'' if clean else '*'} - DataCook")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        if self._closed:
            super().closeEvent(event)
            return
        if self.project is not None and not self.project.close_requested():
            event.ignore()
            return
        self._closed = True
        self.save_layout()
        with contextlib.suppress(RuntimeError):  # stack already deleted
            stack = self.app.commands.undo_stack
            stack.cleanChanged.disconnect(self._update_title)
            stack.undoTextChanged.disconnect(self._on_undo_text_changed)
            stack.redoTextChanged.disconnect(self._on_redo_text_changed)
        self.app.close()
        super().closeEvent(event)
