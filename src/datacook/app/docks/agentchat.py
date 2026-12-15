"""The "Agent" dock (right, a tab next to Operations): chat with an ACP agent.

The dock itself is `app/agentchat.py` (extra `agents`: aclientp + prettyqt's chat widget);
without the extra the dock says how to get it. Ctrl+Shift+A shows it and puts the focus into
the message field (View > Agent toggles it like every dock).
"""

import importlib.util
from typing import TYPE_CHECKING

from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.app.uimodules import DockSpec
from datacook.i18n import _


if TYPE_CHECKING:
    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow


DOCK_ID = "agentchat"


def available() -> bool:
    """Aclientp and prettyqt's chat widget (prettyqt >= 1.74) are installed."""
    try:
        return (
            importlib.util.find_spec("aclientp") is not None
            and importlib.util.find_spec("prettyqt.custom_widgets.chat") is not None
        )
    except ModuleNotFoundError, ValueError:
        return False


class MissingExtra(QtWidgets.QWidget):
    """What the dock shows without the extra `agents`."""

    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("agent-chat-missing")
        self.label = QtWidgets.QLabel(self)
        self.label.setObjectName("agent-chat-missing-text")
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self.label)
        layout.addStretch(1)
        app.state.language_changed.connect(self.retranslate)
        self.retranslate()

    def retranslate(self, *_args: object) -> None:
        self.label.setText(
            str(
                _(
                    "Chatting with an AI agent needs the extra 'agents':\n\n"
                    "pip install 'datacook-app[agents]'\n\n"
                    "(or uv tool install 'datacook-app[agents]'). The standalone app "
                    "includes it."
                )
            )
        )


def create(app: AppController, window: MainWindow) -> QtWidgets.QWidget:
    if not available():
        return MissingExtra(app, window)
    from datacook.app.agentchat import AgentChat

    return AgentChat(app, window)


def install(app: AppController, window: MainWindow) -> None:
    dock = window.docks.get(DOCK_ID)
    if dock is None:
        return
    action = QtGui.QAction(window)
    action.setObjectName("action-agent-chat")
    action.setShortcut(QtGui.QKeySequence("Ctrl+Shift+A"))

    def retranslate(*_args: object) -> None:
        action.setText(str(_("Agent chat")))
        action.setToolTip(str(_("Chat with an AI agent that works on this project")))

    def trigger() -> None:
        dock.show()
        dock.raise_()
        widget = window.widgets.get(DOCK_ID)
        if widget is not None:
            chat = getattr(widget, "chat", None)
            (chat or widget).setFocus()

    retranslate()
    action.triggered.connect(trigger)
    app.state.language_changed.connect(retranslate)
    window.addAction(action)  # the shortcut; View > Agent is the dock's toggle
    widget = window.widgets.get(DOCK_ID)
    project = getattr(window, "project", None)
    controller = getattr(widget, "controller", None)
    if project is not None and controller is not None:
        # saved under a name: the open conversation's history moves to the project file
        project.path_changed.connect(controller.project_path_changed)


DOCKS = (DockSpec(DOCK_ID, _("Agent"), "right", create, tabify_with="params"),)
