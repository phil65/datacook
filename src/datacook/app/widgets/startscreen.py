"""Start screen: what the data view shows while the project has no steps.

Three actions (Open data file, Open project, Try a sample dataset), the recent projects
and data files (`AppSettings.recent_files` / `recent_data_files`; a file that is gone is
shown greyed out) and the hint that files can be dropped on the window. The actions go to
the window's `ProjectController` (`window.project`), looked up when clicked: the start
screen is built with the data view, before the File menu module is installed.

The content sits in a scroll area and long paths are elided: the start screen is a page
of the data view's stack, whose minimum size is that of its largest page, so it must not
keep the data view wide or tall once a table is shown. The recent lists are rebuilt when
they change or when the screen is shown again (a file may have gone or come back).
"""

import pathlib
from typing import TYPE_CHECKING, Any, Literal

from prettyqt import iconprovider
from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.i18n import _
lazy from datacook.engine.ops.sources import ReadVegaDataset


if TYPE_CHECKING:
    from datacook.app.controllers import AppController


MAX_SHOWN = 5
"""Recent entries per list."""
RECENT_TEXT_WIDTH = 240
"""Pixels for the text of a recent entry (name + folder, elided in the middle)."""

type RecentKind = Literal["project", "data"]


def short_dir(path: pathlib.Path) -> str:
    """The folder of `path`, the home folder shortened to `~`."""
    folder = path.parent
    try:
        return str(pathlib.Path("~") / folder.relative_to(pathlib.Path.home()))
    except ValueError:
        return str(folder)


def escape_mnemonic(text: str) -> str:
    """`&` shows as itself in a button / menu text (not as a shortcut marker)."""
    return text.replace("&", "&&")


class StartScreen(QtWidgets.QWidget):
    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.setObjectName("start-screen")
        self.title = QtWidgets.QLabel()
        self.title.setObjectName("start-title")
        self.subtitle = QtWidgets.QLabel()
        self.subtitle.setObjectName("start-subtitle")
        self.subtitle.setWordWrap(True)
        self.open_data_button = self._button("start-open-data", "mdi.file-table-outline")
        self.open_data_button.setProperty("primary", True)
        self.open_data_button.clicked.connect(self.open_data)
        self.open_project_button = self._button("start-open-project", "mdi.folder-open-outline")
        self.open_project_button.clicked.connect(self.open_project)
        self.sample_button = self._button("start-sample", "mdi.flask-outline")
        self.sample_button.clicked.connect(self.open_sample)
        self.sample_hint = QtWidgets.QLabel()
        self.sample_hint.setObjectName("start-sample-hint")
        self.sample_hint.setWordWrap(True)
        self.sample_hint.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.drop_hint = QtWidgets.QLabel()
        self.drop_hint.setObjectName("start-drop-hint")
        self.drop_hint.setWordWrap(True)
        self.recent_titles = {"project": QtWidgets.QLabel(), "data": QtWidgets.QLabel()}
        self.recent_boxes = {"project": QtWidgets.QVBoxLayout(), "data": QtWidgets.QVBoxLayout()}
        self.recent_buttons: dict[RecentKind, list[QtWidgets.QToolButton]] = {
            "project": [],
            "data": [],
        }

        column = QtWidgets.QVBoxLayout()
        column.setSpacing(8)
        column.addWidget(self.title)
        column.addWidget(self.subtitle)
        column.addSpacing(14)
        for button in (self.open_data_button, self.open_project_button, self.sample_button):
            column.addWidget(button)
        column.addWidget(self.sample_hint)
        column.addSpacing(6)
        column.addWidget(self.drop_hint)
        column.addSpacing(18)
        recent = QtWidgets.QHBoxLayout()
        recent.setSpacing(24)
        for kind in ("project", "data"):
            box = QtWidgets.QVBoxLayout()
            box.setSpacing(2)
            title = self.recent_titles[kind]
            title.setObjectName(f"start-recent-{kind}-title")
            box.addWidget(title)
            box.addLayout(self.recent_boxes[kind])
            box.addStretch(1)
            recent.addLayout(box, 1)
        column.addLayout(recent)

        content = QtWidgets.QWidget()
        content.setObjectName("start-content")
        content.setLayout(column)
        content.setMaximumWidth(620)
        page = QtWidgets.QWidget()
        inner = QtWidgets.QVBoxLayout(page)
        inner.setContentsMargins(24, 24, 24, 24)
        inner.addStretch(2)
        inner.addWidget(content, 0, QtCore.Qt.AlignmentFlag.AlignHCenter)
        inner.addStretch(3)
        self.scroll_area = QtWidgets.QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setWidget(page)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.scroll_area)
        self._shown_recent: tuple[tuple[str, ...], tuple[str, ...]] | None = None

        app.state.settings_changed.connect(self.refresh)
        app.state.language_changed.connect(self.retranslate)
        self.retranslate()

    def _button(self, name: str, icon: str) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton()
        button.setObjectName(name)
        button.setIcon(iconprovider.get_icon(icon))
        button.setIconSize(QtCore.QSize(20, 20))
        button.setMinimumHeight(40)
        return button

    # --- actions -----------------------------------------------------------------------
    def _project(self) -> Any:
        """The window's `ProjectController` (None outside a main window)."""
        return getattr(self.window(), "project", None)

    def open_data(self) -> None:
        if (project := self._project()) is not None:
            project.open_data()

    def open_project(self) -> None:
        if (project := self._project()) is not None:
            project.open()

    def open_sample(self) -> None:
        if (project := self._project()) is not None:
            project.open_sample_dataset()

    def open_recent(self, kind: RecentKind, path: str) -> None:
        if (project := self._project()) is None:
            return
        if kind == "project":
            project.open(path)
        else:
            project.open_data(path)

    # --- state -------------------------------------------------------------------------
    def recent_entries(self, kind: RecentKind) -> list[tuple[str, bool]]:
        """(path, exists) of the shown recent files of one kind."""
        settings = self.app.state.settings
        paths = settings.recent_files if kind == "project" else settings.recent_data_files
        return [(p, pathlib.Path(p).exists()) for p in paths[:MAX_SHOWN]]

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802
        self.refresh(force=True)  # files may have gone (or come back) meanwhile
        super().showEvent(event)

    def refresh(self, _settings: object = None, *, force: bool = False) -> None:
        """Rebuild the recent lists if they changed (or `force`); skipped while hidden."""
        settings = self.app.state.settings
        recent = (settings.recent_files, settings.recent_data_files)
        if not force and (recent == self._shown_recent or not self.isVisible()):
            return
        self._shown_recent = recent
        for kind in ("project", "data"):
            box = self.recent_boxes[kind]
            for button in self.recent_buttons[kind]:
                box.removeWidget(button)
                button.deleteLater()
            self.recent_buttons[kind] = []
            entries = self.recent_entries(kind)
            for path, exists in entries:
                button = self._recent_button(kind, path, exists)
                box.addWidget(button)
                self.recent_buttons[kind].append(button)
            self.recent_titles[kind].setVisible(bool(entries))

    def _recent_button(self, kind: RecentKind, path: str, exists: bool) -> QtWidgets.QToolButton:
        file = pathlib.Path(path)
        button = QtWidgets.QToolButton()
        button.setObjectName(f"start-recent-{kind}")
        button.setAutoRaise(True)
        button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        icon = "mdi.folder-outline" if kind == "project" else "mdi.file-outline"
        button.setIcon(iconprovider.get_icon(icon))
        text = button.fontMetrics().elidedText(
            f"{file.name}   {short_dir(file)}",
            QtCore.Qt.TextElideMode.ElideMiddle,
            RECENT_TEXT_WIDTH,
        )
        button.setText(escape_mnemonic(text))
        button.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )
        if exists:
            button.setToolTip(path)
            button.clicked.connect(lambda _checked=False: self.open_recent(kind, path))
        else:
            button.setEnabled(False)
            button.setToolTip(str(_("Not found: {path}")).format(path=path))
        return button

    def retranslate(self, _language: object = None) -> None:
        self.title.setText(str(_("Welcome to DataCook")))
        self.subtitle.setText(
            str(_("Open a table to start. Every step you take is recorded as Python code."))
        )
        self.open_data_button.setText(str(_("Open data file…")))
        self.open_data_button.setToolTip("Ctrl+Shift+O")
        self.open_project_button.setText(str(_("Open project…")))
        self.open_project_button.setToolTip("Ctrl+O")
        self.sample_button.setText(str(_("Try a sample dataset…")))
        available = ReadVegaDataset.available()
        self.sample_button.setEnabled(available)
        self.sample_hint.setVisible(not available)
        self.sample_hint.setText(
            str(_("Sample datasets need the extra 'samples': {command}")).format(
                command='uv tool install "datacook-app[samples]"'
            )
        )
        self.drop_hint.setText(
            str(_("You can also drop data files or a .datacook project onto this window."))
        )
        self.recent_titles["project"].setText(str(_("Recent projects")))
        self.recent_titles["data"].setText(str(_("Recent data files")))
        self.refresh(force=True)
