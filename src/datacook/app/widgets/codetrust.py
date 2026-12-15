"""Dialog before code from a project or recipe file runs: shows the code, asks what to do.

`CodeTrustDialog(steps, source, allow_hold)`: the steps (`engine.trust.CodeStep`) in one
read-only code view, a step header comment above each one's code; buttons "Run code",
"Open without running" (`allow_hold`: a project opens with those steps blocked) and
"Cancel". `ask_code_trust()` runs it modally and returns the choice.
"""

from typing import TYPE_CHECKING, Literal

from prettyqt import custom_widgets
from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.app import style
from datacook.engine import trust
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.trust import CodeStep


type TrustChoice = Literal["run", "hold", "cancel"]


def code_text(steps: Sequence[CodeStep]) -> str:
    """The steps' code, each under a `# ── <label> ──` line, blank lines between."""
    blocks = [
        f"# ── {trust.printable(step.label, keep_newlines=False)} ──\n"
        f"{trust.printable(step.code.strip(chr(10)))}"
        for step in steps
    ]
    return "\n\n".join(blocks) + "\n"


class CodeTrustDialog(QtWidgets.QDialog):
    def __init__(
        self,
        steps: Sequence[CodeStep],
        source: str,
        *,
        allow_hold: bool = True,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("code-trust-dialog")
        self.setWindowTitle(str(_("Code from a file")))
        self.choice: TrustChoice = "cancel"
        heading = QtWidgets.QLabel(str(_("Run the code in {name}?")).format(name=source), self)
        heading.setObjectName("code-trust-heading")
        font = heading.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.15)
        heading.setFont(font)
        heading.setTextFormat(QtCore.Qt.TextFormat.PlainText)  # names come from the file
        heading.setWordWrap(True)
        text = _(
            "{n} steps contain Python code. Code can read, change or delete your files. "
            "Run it only if you trust where the file comes from."
        )
        if len(steps) == 1:
            text = _(
                "One step contains Python code. Code can read, change or delete your files. "
                "Run it only if you trust where the file comes from."
            )
        info = QtWidgets.QLabel(str(text).format(n=len(steps)), self)
        info.setObjectName("code-trust-info")
        info.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        info.setWordWrap(True)
        self.view = custom_widgets.CodeEditor(parent=self)
        self.view.setObjectName("code-trust-code")
        self.view.set_font(style.mono_font(10))
        self.view.setReadOnly(True)
        # wrapped: nothing may hide right of the visible part (code after many spaces)
        self.view.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.view.setWordWrapMode(QtGui.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.view.document().setDocumentMargin(6)
        self.view.setPlainText(code_text(steps))
        self.view.moveCursor(QtGui.QTextCursor.MoveOperation.Start)
        buttons = QtWidgets.QDialogButtonBox(self)
        self.run_button = buttons.addButton(
            str(_("Run code")), QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.run_button.setObjectName("code-trust-run")
        self.hold_button: QtWidgets.QPushButton | None = None
        if allow_hold:
            self.hold_button = buttons.addButton(
                str(_("Open without running")), QtWidgets.QDialogButtonBox.ButtonRole.ActionRole
            )
            self.hold_button.setObjectName("code-trust-hold")
            self.hold_button.clicked.connect(lambda: self._done("hold"))
        cancel = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.run_button.clicked.connect(lambda: self._done("run"))
        cancel.clicked.connect(self.reject)
        # the safe choice is the default (Enter); running needs a click on "Run code"
        safe = self.hold_button or cancel
        safe.setDefault(True)
        safe.setFocus()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 12)
        layout.setSpacing(8)
        layout.addWidget(heading)
        layout.addWidget(info)
        layout.addWidget(self.view, 1)
        layout.addSpacing(4)
        layout.addWidget(buttons)
        self.resize(640, 420)

    def _done(self, choice: TrustChoice) -> None:
        self.choice = choice
        self.accept()

    def reject(self) -> None:
        self.choice = "cancel"
        super().reject()

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        return QtCore.QSize(640, 420)


def ask_code_trust(
    parent: QtWidgets.QWidget | None,
    steps: Sequence[CodeStep],
    source: str,
    *,
    allow_hold: bool = True,
) -> TrustChoice:
    dialog = CodeTrustDialog(steps, source, allow_hold=allow_hold, parent=parent)
    try:
        dialog.exec()
        return dialog.choice
    finally:
        dialog.deleteLater()
