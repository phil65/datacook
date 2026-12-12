"""Params dock: a `PydanticForm` for the op of the open preview, live preview, Apply / Cancel.

Follows `AppState.preview` (design §3 "Edit params with live preview, then commit"):

- a new `PreviewSpec` (other op, mode, target or inputs) rebuilds the form from the op's
  `Params` (edit mode: loaded with the step's params; add mode: defaults, and if they are
  valid the preview starts at once);
- the form's debounced `value_changed` goes to `app.preview.set_params()`, invalid input
  (`errors_changed`) to `set_params(None)`;
- params changed from outside (undo of the edited step, code edits) are loaded into the form;
- column fields (`"widget": "column" | "columns" | "column_map"`, `"input": n`) offer the
  columns of input `n` from `session.summary()` and refresh when that input is computed;
- required time-column fields (`"role": "time"`) of a new step start with the input's time
  column (`engine.timecol.time_column()`).

Apply = `app.preview.commit()`, Discard = `app.preview.cancel()`.

The edit state (the owner's design, 2026-12-12): a user start (`app.preview.started`: an op
from the palette, a menu or a context action, or "Edit step") raises the dock (selects its
tab, activates it if floating), focuses its first field (the first invalid one; Apply when
there is nothing to set or the defaults are valid) and flashes it. The header says what is
being edited ("New step: …" / "Editing step n: …"). Enter applies and Esc discards while
the dock has the focus (its `keyPressEvent`: keys a field uses, like Enter in a code
editor, stay with the field).
"""

import html
from typing import TYPE_CHECKING

from prettyqt.animations import flash_attention
from prettyqt.custom_widgets import InfoBar
from prettyqt.qt import QtCore, QtGui, QtWidgets
from prettyqt.widgets import activate_dock
from prettyqt.widgets.dockwidget import find_dock, first_tab_focus_widget

from datacook import i18n
from datacook.app import style
from datacook.app.docks.nodetree import node_label
from datacook.app.uimodules import DockSpec
from datacook.app.widgets.columnchooser import form_factories
from datacook.app.widgets.paramsform import ParamsForm
from datacook.engine import timecol
from datacook.i18n import _


if TYPE_CHECKING:
    from prettyqt.qt.QtCore import QAbstractAnimation

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.app.state import PreviewSpec
    from datacook.engine import Op, Params


def _spec_key(spec: PreviewSpec) -> tuple[object, ...]:
    return (spec.mode, spec.op_id, spec.target, spec.inputs)


FLASH_MS = 450
"""Duration of one pulse of the dock's attention flash (two pulses)."""
ENTER_KEYS = (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter)
PLAIN = (QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.KeyboardModifier.KeypadModifier)


def edit_key(event: QtGui.QKeyEvent) -> str | None:
    """The key of an open preview: "apply" (Enter), "discard" (Esc) or None."""
    if event.modifiers() not in PLAIN:
        return None
    if event.key() in ENTER_KEYS:
        return "apply"
    if event.key() == QtCore.Qt.Key.Key_Escape:
        return "discard"
    return None


class ParamsPanel(QtWidgets.QWidget):
    """The params dock widget (one form at a time; rebuilt per preview)."""

    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.form: ParamsForm | None = None
        self.op: type[Op] | None = None
        self._key: tuple[object, ...] | None = None
        self._column_editors: list[QtWidgets.QWidget] = []
        self._emitted: Params | None = None
        """The params last sent to the preview controller (or loaded from it)."""
        self.flash: QAbstractAnimation | None = None
        """The last attention flash (tests, screenshots)."""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        self.header = InfoBar(kind="info", icon=True)
        self.header.setObjectName("params-header")
        self.description_label = QtWidgets.QLabel()
        self.description_label.setObjectName("params-description")
        self.description_label.setWordWrap(True)
        self._top_divider = QtWidgets.QFrame()
        self._top_divider.setObjectName("params-divider")
        self._top_divider.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        self.placeholder = QtWidgets.QLabel()
        self.placeholder.setObjectName("params-placeholder")
        self.placeholder.setWordWrap(True)
        self.placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setContentsMargins(16, 16, 16, 16)
        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._bottom_divider = QtWidgets.QFrame()
        self._bottom_divider.setObjectName("params-divider")
        self._bottom_divider.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setObjectName("params-status")
        self.status_label.setWordWrap(True)
        self.apply_button = QtWidgets.QPushButton()
        self.apply_button.setObjectName("params-apply")
        self.apply_button.setProperty("primary", True)
        self.apply_button.setDefault(True)
        self.cancel_button = QtWidgets.QPushButton()
        self.cancel_button.setObjectName("params-cancel")
        self._footer = QtWidgets.QWidget()
        buttons = QtWidgets.QHBoxLayout(self._footer)
        buttons.setContentsMargins(0, 2, 0, 0)
        buttons.setSpacing(8)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.apply_button)
        layout.addWidget(self.header)
        layout.addWidget(self.description_label)
        layout.addWidget(self._top_divider)
        layout.addWidget(self.placeholder, 1)
        layout.addWidget(self.scroll_area, 1)
        layout.addWidget(self._bottom_divider)
        layout.addWidget(self.status_label)
        layout.addWidget(self._footer)

        self.apply_button.clicked.connect(self.apply)
        self.cancel_button.clicked.connect(self.cancel)
        app.state.preview_changed.connect(self._on_preview_changed)
        app.state.language_changed.connect(self.retranslate)
        app.preview.slot.state_changed.connect(self._update_status)
        app.bridge.nodes_materialized.connect(self._on_materialized)
        app.bridge.structure_reset.connect(self._refresh_columns)
        app.preview.started.connect(self._on_started)
        reader = self.read_params
        app.preview.params_reader = reader

        def forget_reader() -> None:
            if app.preview.params_reader is reader:
                app.preview.params_reader = None

        self.destroyed.connect(forget_reader)
        self.retranslate()
        self._on_preview_changed(app.state.preview)

    # --- public ------------------------------------------------------------------------
    def apply(self) -> str | None:
        """Commit the preview (Add / Apply); the form's current input counts."""
        if self.form is None or self.app.preview.spec is None:
            return None
        params = self.form.get_value()
        if params is None:
            return None
        self._emitted = params
        return self.app.preview.commit(params)

    def cancel(self) -> None:
        self.app.preview.cancel()

    def read_params(self) -> Params | None:
        """The form's current input (None: no form or invalid input)."""
        return self.form.get_value() if self.form is not None else None

    def focus_target(self) -> QtWidgets.QWidget | None:
        """What a started preview focuses: Apply, the first invalid field or the first field.

        A new step with nothing to set or with valid defaults: Apply is the next step.
        """
        spec = self.app.state.preview
        form, op = self.form, self.op
        if spec is None or form is None or op is None:
            return None
        errors = form.get_errors()
        if spec.mode == "add" and (not op.Params.model_fields or not errors):
            return self.apply_button
        for name in errors:
            try:
                editor = form.get_editor(name)
            except KeyError:
                continue
            if editor is not None and editor.isEnabled() and editor.isVisibleTo(form):
                return first_tab_focus_widget(editor) or editor
        return first_tab_focus_widget(form) or self.apply_button

    def activate(self) -> bool:
        """Raise the dock, focus `focus_target()` and flash the dock; False if not in a dock."""
        target = self.focus_target()
        dock = find_dock(self)
        if dock is None:
            if target is not None:
                target.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
            return False
        activate_dock(dock, focus=target if target is not None else True)
        self.flash = flash_attention(dock, duration=FLASH_MS, pulses=2)
        return True

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        """Enter applies, Esc discards (keys the focused field does not use itself)."""
        match edit_key(event) if self.app.state.preview is not None else None:
            case "apply":
                if self.apply() is None and (target := self.focus_target()) is not None:
                    target.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)  # an invalid field
                event.accept()
            case "discard":
                self.cancel()
                event.accept()
            case _:
                super().keyPressEvent(event)

    def columns(self, index: int) -> list[str]:
        """Column names of input `index` of the open preview (empty if not computed)."""
        spec = self.app.state.preview
        if spec is None or index >= len(spec.inputs):
            return []
        summary = self.app.session.summary(spec.inputs[index])
        return [c.name for c in summary.columns] if summary is not None else []

    def retranslate(self, _language: object = None) -> None:
        self.apply_button.setText(str(_("Apply")))
        self.apply_button.setToolTip(str(_("Apply the step (Enter)")))
        self.cancel_button.setText(str(_("Discard")))
        self.cancel_button.setToolTip(str(_("Discard the changes (Esc)")))
        self.placeholder.setText(
            str(_("Choose an operation from the Steps menu or the palette (Ctrl+Shift+P)."))
        )
        if self.form is not None:
            self.form.retranslate()
        self._update_header()
        self._update_status()

    # --- preview spec ------------------------------------------------------------------
    def _on_started(self, _spec: PreviewSpec) -> None:
        if self.form is not None:
            self.activate()

    def _on_preview_changed(self, spec: PreviewSpec | None) -> None:
        if spec is None:
            self._clear()
            return
        if _spec_key(spec) != self._key:
            self._build(spec)
            return
        if spec.params is not None and spec.params != self._emitted and self.form is not None:
            # changed from outside (undo, code): load into the form without re-emitting
            self._emitted = spec.params
            self.form.set_raw_value(spec.params)
            self.form.get_value()  # refresh error labels
        self._update_buttons()

    def _clear(self) -> None:
        self._key = None
        self.op = None
        self._emitted = None
        self._column_editors = []
        if self.form is not None:
            self.form.deleteLater()
            self.form = None
        if (old := self.scroll_area.takeWidget()) is not None:
            old.deleteLater()
        self.scroll_area.hide()
        self.header.hide()
        self.description_label.hide()
        self._top_divider.hide()
        self._bottom_divider.hide()
        self.status_label.hide()
        self._footer.hide()
        self.placeholder.show()
        self._update_header()
        self._update_status()
        self._update_buttons()

    def _build(self, spec: PreviewSpec) -> None:
        self._clear()
        self._key = _spec_key(spec)
        op = self.app.session.registry.get(spec.op_id)
        self.op = op
        params = spec.params
        if params is None and spec.mode == "edit" and spec.target is not None:
            node = self.app.session.get(spec.target)
            params = node.record.params if node is not None else None
        editors: list[QtWidgets.QWidget] = []
        factories = form_factories(self.columns, getattr(op, "extensions", ()), editors)
        form = ParamsForm(
            op.Params,
            debounce_ms=self.app.state.settings.preview_debounce_ms,
            widget_factories=factories,
            translate=i18n.translate,
        )
        form.setObjectName("params-form")
        form.configure_layout(
            margins=(0, 4, 2, 4),
            vertical_spacing=8,
            horizontal_spacing=10,
            wrap_long_rows=True,
        )
        self._column_editors = editors
        if params is not None:
            form.set_raw_value(params)
        elif spec.mode == "add" and spec.inputs:
            self._prefill_time_column(form, op, spec.inputs[0])
        self.form = form
        container = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(form)
        box.addStretch(1)
        self.scroll_area.setWidget(container)
        self.placeholder.hide()
        self.header.show()
        self.description_label.setVisible(bool(str(op.description)))
        self._top_divider.show()
        self.scroll_area.show()
        self._bottom_divider.show()
        self.status_label.show()
        self._footer.show()
        form.value_changed.connect(self._send)
        form.errors_changed.connect(self._on_errors)
        self._update_header()
        self._update_status()
        if params is not None:
            self._emitted = params
            form.get_value()
        elif spec.mode == "add":
            # defaults: preview at once if they are valid
            value = form.get_value()
            if value is not None:
                self._send(value)
        self._update_buttons()

    def _prefill_time_column(self, form: ParamsForm, op: type[Op], input_id: str) -> None:
        """Required time-role fields of a new step start with the input's time column."""
        required = op.Params.model_fields
        fields = [f for f in timecol.time_fields(op.Params) if required[f].is_required()]
        if fields and (column := timecol.time_column(self.app.session, input_id)) is not None:
            form.set_raw_value(dict.fromkeys(fields, column))

    # --- form -> controller -------------------------------------------------------------
    def _send(self, params: Params | None) -> None:
        """To the controller (it skips params it already previews)."""
        self._emitted = params
        self.app.preview.set_params(params)
        self._update_buttons()

    def _on_errors(self, errors: dict[str, str]) -> None:
        if errors:
            self._send(None)
        self._update_buttons()

    # --- columns -----------------------------------------------------------------------
    def _on_materialized(self, ids: tuple[str, ...]) -> None:
        spec = self.app.state.preview
        if spec is not None and set(spec.inputs) & set(ids):
            self._refresh_columns()

    def _refresh_columns(self) -> None:
        for editor in self._column_editors:
            index = editor.property("column_input") or 0
            editor.set_columns(self.columns(int(index)))  # ty: ignore[missing-attribute]

    # --- texts / state -----------------------------------------------------------------
    def header_text(self) -> str:
        """The header's text without markup (tests, screenshots)."""
        doc = QtGui.QTextDocument()
        doc.setHtml(self.header.get_text())
        return doc.toPlainText()

    def _update_header(self) -> None:
        spec = self.app.state.preview
        op = self.op
        if spec is None or op is None:
            self.header.set_text("")
            self.description_label.clear()
            return
        if spec.mode == "edit" and spec.target is not None:
            title = str(_("Editing step {number}: {name}")).format(
                number=self._step_number(spec.target),
                name=node_label(self.app.session, spec.target),
            )
            hint = _("change the options, then Apply")
        else:
            title = str(_("New step: {title}")).format(title=op.title)
            fields = op.Params.model_fields
            hint = _("set the options, then Apply") if fields else _("nothing to set: Apply")
        self.header.set_text(f"<b>{html.escape(title)}</b> — {html.escape(str(hint))}")
        self.description_label.setText(str(op.description))

    def _step_number(self, node_id: str) -> int:
        """Position of the step on its path from the source (first parents), from 1."""
        number = 0
        node = self.app.session.get(node_id)
        while node is not None:
            number += 1
            node = self.app.session.get(node.parents[0]) if node.parents else None
        return number

    def _update_buttons(self) -> None:
        spec = self.app.state.preview
        valid = self.form is not None and not self.form.get_errors()
        self.apply_button.setEnabled(spec is not None and valid)
        self.cancel_button.setEnabled(spec is not None)

    def _update_status(self, _state: object = None) -> None:
        slot = self.app.preview.slot
        is_error = False
        if self.app.state.preview is None:
            self.status_label.clear()
        elif slot.error is not None:
            is_error = True
            self.status_label.setText(str(_("Preview failed: {error}")).format(error=slot.error))
        elif slot.message:
            self.status_label.setText(slot.message)
        elif (head := slot.frame) is not None:
            text = str(_("Preview: first {rows} rows, {cols} columns"))
            self.status_label.setText(text.format(rows=len(head), cols=len(head.columns)))
        else:
            self.status_label.clear()
        self.status_label.setProperty("error", is_error)
        style.repolish(self.status_label)


def create(app: AppController, window: MainWindow) -> QtWidgets.QWidget:
    return ParamsPanel(app, window)


DOCKS = (DockSpec("params", _("Parameters"), "right", create),)
