"""Operations dock: browse the ops, or the params form of the open preview.

Two states (the owner's design, 2026-12-12):

- **browse** (no preview open): prettyqt's `FilterTree` (groups from
  `widgets/opbrowser.py`), a search field over a tree of the ops grouped by category,
  "Recently used" on top (`AppSettings.recent_ops`). One click or Enter starts an op
  through `window.op_actions.start` (the same path as the Steps menu and the palette); ops
  that cannot start now look disabled, with the reason (`actions.blocker`) in the tooltip,
  and starting one shows the reason. Selecting the dock's tab focuses the search field.
- **edit** (a preview is open): the params form below. "← Operations" goes back: it
  discards the preview, after asking (`confirm_back`) if the form was changed since it
  opened (as another operation or edit, New, Open and Close do:
  `PreviewController.may_discard`); Apply and Discard also return to browsing.

The form follows `AppState.preview` (design §3 "Edit params with live preview, then commit"):

- a new `PreviewSpec` (other op, mode, target or inputs) rebuilds the form from the op's
  `Params` (edit mode: loaded with the step's params; add mode: defaults, and if they are
  valid the preview starts at once);
- the form's debounced `value_changed` goes to `app.preview.set_params()`, invalid input
  (`errors_changed`) to `set_params(None)`;
- params changed from outside (undo of the edited step, code edits) are loaded into the form;
- column fields (`"widget": "column" | "columns" | "column_map"`, `"input": n`) offer the
  columns of input `n` from `session.summary()` and refresh when that input is computed;
  columns of a kind the field cannot take (`engine.ops.base.field_kinds`: the op's
  `column_kinds`, a time column) are listed disabled, with the reason as tooltip;
- a new step holds back the errors of fields the user did not touch yet (Apply stays
  disabled, the status line says what is still needed); Apply / Enter on an invalid form
  shows them all. Editing a step shows them at once.
- required time-column fields (`"role": "time"`) of a new step start with the input's time
  column (`engine.timecol.time_column()`); `PreviewSpec.prefill` (e.g. the column a
  column menu started the op from) is set after that.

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
from prettyqt.custom_widgets import FilterTree, InfoBar
from prettyqt.qt import QtCore, QtGui, QtWidgets
from prettyqt.widgets import activate_dock
from prettyqt.widgets.dockwidget import find_dock, first_tab_focus_widget

from datacook import i18n
from datacook.app import style
from datacook.app.actions import blocker, ops_by_category
from datacook.app.docks.nodetree import node_label
from datacook.app.uimodules import DockSpec
from datacook.app.widgets.columnchooser import form_factories
from datacook.app.widgets.opbrowser import op_groups
from datacook.app.widgets.paramsform import ParamsForm
from datacook.engine import frames, timecol
from datacook.engine.ops.base import field_kinds
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from prettyqt.qt.QtCore import QAbstractAnimation

    from datacook.app.actions import OpActions
    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.app.state import PreviewSpec
    from datacook.engine import Op, Params


def _spec_key(spec: PreviewSpec) -> tuple[object, ...]:
    return (spec.mode, spec.op_id, spec.target, spec.inputs, spec.prefill)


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
    """The operations dock widget: the ops browser, or one form at a time (per preview)."""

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
        self._initial: dict[str, object] | None = None
        """The form's raw value when it opened (or was loaded from outside): "changed"."""
        self.confirm_back: Callable[[], bool] = self._confirm_back
        """Asked before a changed form is dropped: "← Operations", another operation or edit,
        New, Open and Close (tests replace it)."""

        self.browser = FilterTree()  # the groups come with `retranslate()`
        self.browser.setObjectName("ops-browser")
        self.browser.item_activated.connect(self.start_op)
        self.browser.blocked_item_activated.connect(self._start_blocked_op)
        self.edit_page = QtWidgets.QWidget()
        self.edit_page.setObjectName("params-edit")
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.browser)
        self.stack.addWidget(self.edit_page)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.addWidget(self.stack)

        layout = QtWidgets.QVBoxLayout(self.edit_page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.back_button = QtWidgets.QToolButton()
        self.back_button.setObjectName("params-back")
        self.back_button.setAutoRaise(True)
        self.back_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.back_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.back_button.clicked.connect(self.back)
        self.header = InfoBar(kind="info", icon=True)
        self.header.setObjectName("params-header")
        self.description_label = QtWidgets.QLabel()
        self.description_label.setObjectName("params-description")
        self.description_label.setWordWrap(True)
        self._top_divider = QtWidgets.QFrame()
        self._top_divider.setObjectName("params-divider")
        self._top_divider.setFrameShape(QtWidgets.QFrame.Shape.HLine)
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
        layout.addWidget(self.back_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.header)
        layout.addWidget(self.description_label)
        layout.addWidget(self._top_divider)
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
        app.state.settings_changed.connect(self._update_recent)
        app.state.current_changed.connect(self._update_blockers)
        app.bridge.nodes_added.connect(self._update_blockers)
        app.bridge.nodes_removed.connect(self._update_blockers)
        app.bridge.structure_reset.connect(self._update_blockers)
        reader, may_discard = self.read_params, self.may_discard
        app.preview.params_reader = reader
        app.preview.confirm_discard = may_discard

        def forget() -> None:
            if app.preview.params_reader is reader:
                app.preview.params_reader = None
            if app.preview.confirm_discard is may_discard:
                app.preview.confirm_discard = None

        self.destroyed.connect(forget)
        self.retranslate()
        self._update_recent()
        self._on_preview_changed(app.state.preview)

    # --- public ------------------------------------------------------------------------
    def apply(self) -> str | None:
        """Commit the preview (Add / Apply); the form's current input counts."""
        if self.form is None or self.app.preview.spec is None:
            return None
        params = self.form.get_value()
        if params is None:
            self.form.reveal_errors()
            self._update_status()
            return None
        self._emitted = params
        return self.app.preview.commit(params)

    def cancel(self) -> None:
        self.app.preview.cancel()

    def is_browsing(self) -> bool:
        return self.stack.currentWidget() is self.browser

    def op_actions(self) -> OpActions | None:
        """The window's `OpActions` (None outside a main window with the actions module)."""
        return getattr(self.window(), "op_actions", None)

    def start_op(self, op_id: str) -> bool:
        """Start a new step of `op_id` like the Steps menu does; False if it cannot start."""
        if (actions := self.op_actions()) is not None:
            return actions.start(op_id)
        op = self.app.session.registry.get(op_id)  # no actions module (tests): 0 / 1 input
        if (reason := blocker(self.app, op)) is not None or op.n_inputs > 1:
            self.app.notify(reason or str(_("Use the Steps menu for this operation.")), "warning")
            return False
        current = self.app.state.current
        self.app.preview.start_add(op_id, [current] if op.n_inputs and current else [])
        return True

    def _start_blocked_op(self, op_id: str, _reason: str) -> None:
        self.start_op(op_id)  # shows why it cannot start

    def form_changed(self) -> bool:
        """Whether the form differs from what it showed when it opened."""
        return self.form is not None and self.form.get_raw_value() != self._initial

    def may_discard(self) -> bool:
        """Whether the form may be dropped: asks if it was changed."""
        return not self.form_changed() or self.confirm_back()

    def back(self) -> bool:
        """Back to browsing ("← Operations"): discard, asking first if the form changed."""
        if self.app.state.preview is None:
            return True
        if not self.may_discard():
            return False
        self.cancel()
        self.browser.focus_search()
        return True

    def _confirm_back(self) -> bool:
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        box.setWindowTitle(str(_("Discard changes?")))
        box.setText(str(_("Discard the options you set? The step is not applied yet.")))
        discard = box.addButton(str(_("Discard")), QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        keep = box.addButton(str(_("Keep editing")), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        return box.clickedButton() is discard

    def read_params(self) -> Params | None:
        """The form's current input (None: no form or invalid input)."""
        return self.form.get_value() if self.form is not None else None

    def focus_target(self) -> QtWidgets.QWidget | None:
        """What a started preview focuses: Apply, the first invalid field or the first field.

        A new step with nothing to set or with valid defaults: Apply is the next step.
        Browsing: the search field.
        """
        spec = self.app.state.preview
        form, op = self.form, self.op
        if spec is None:
            return self.browser.search
        if form is None or op is None:
            return None
        errors = form.get_errors()
        if spec.mode == "add" and (not op.Params.model_fields or not errors):
            return self.apply_button
        for key in errors:
            try:  # nested keys name the field first ("value.union[…].int", "bins.int")
                editor = form.get_editor(key.split(".", 1)[0])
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

    def column_kinds(self, index: int) -> dict[str, str]:
        """`{name: kind}` (`frames.kind_of_dtype`) of input `index` (empty if not computed)."""
        spec = self.app.state.preview
        if spec is None or index >= len(spec.inputs):
            return {}
        summary = self.app.session.summary(spec.inputs[index])
        if summary is None:
            return {}
        return {c.name: frames.kind_of_dtype(c.dtype) for c in summary.columns}

    def _is_text_value(self, field: str, values: Mapping[str, object]) -> bool:
        """Whether the value `field` is for text columns only: 10115 is text then."""
        spec, op = self.app.state.preview, self.op
        if spec is None or op is None or not spec.inputs:
            return False
        names = op.value_columns(field, values)
        summary = self.app.session.summary(spec.inputs[0])
        if names is None or summary is None:
            return False
        kinds = {c.value_kind for c in summary.columns if not names or c.name in names}
        return kinds == {"text"}

    def retranslate(self, _language: object = None) -> None:
        self.apply_button.setText(str(_("Apply")))
        self.apply_button.setToolTip(str(_("Apply the step (Enter)")))
        self.cancel_button.setText(str(_("Discard")))
        self.cancel_button.setToolTip(str(_("Discard the changes (Esc)")))
        self.back_button.setText(f"← {_('Operations')}")
        self.back_button.setToolTip(str(_("Back to the operations (discards this step)")))
        browser = self.browser
        browser.set_placeholder_text(str(_("Search operations…")))
        browser.search.setToolTip(
            str(_("Type to filter; Down moves into the list, Enter starts, Esc clears"))
        )
        browser.set_empty_text(str(_("No operation matches the search.")))
        browser.set_recent_title(str(_("Recently used")))
        browser.set_groups(op_groups(ops_by_category(self.app.session.registry)))
        self._update_blockers()  # the new rows are all enabled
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
            self._initial = self.form.get_raw_value()
        self._update_buttons()

    def _clear(self) -> None:
        focused = QtWidgets.QApplication.focusWidget()
        had_focus = focused is not None and self.edit_page.isAncestorOf(focused)
        self._key = None
        self.op = None
        self._emitted = None
        self._initial = None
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
        self.stack.setCurrentWidget(self.browser)
        self.setFocusProxy(self.browser)
        if had_focus:  # Apply / Discard / Esc in the form: carry on in the browser
            self.browser.focus_search()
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
        factories = form_factories(
            self.columns,
            getattr(op, "extensions", ()),
            editors,
            kinds=self.column_kinds,
            accepts=lambda name: field_kinds(op, name),
        )
        form = ParamsForm(
            op.Params,
            debounce_ms=self.app.state.settings.preview_debounce_ms,
            widget_factories=factories,
            translate=i18n.translate,
            defer_errors=spec.mode == "add",
            text_value=self._is_text_value,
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
        elif spec.mode == "add":
            if spec.inputs:
                self._prefill_time_column(form, op, spec.inputs[0])
            if spec.prefill:
                form.set_raw_value(dict(spec.prefill))
        self.form = form
        container = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(form)
        box.addStretch(1)
        self.scroll_area.setWidget(container)
        self.setFocusProxy(None)  # ty: ignore[invalid-argument-type]
        self.stack.setCurrentWidget(self.edit_page)
        self.header.show()
        self.description_label.setVisible(bool(str(op.description)))
        self._top_divider.show()
        self.scroll_area.show()
        self._bottom_divider.show()
        self.status_label.show()
        self._footer.show()
        form.value_changed.connect(self._send)
        form.errors_changed.connect(self._on_errors)
        self._initial = form.get_raw_value()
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

    # --- browse state ------------------------------------------------------------------
    def _update_recent(self, *_args: object) -> None:
        self.browser.set_recent(self.app.state.settings.recent_ops)

    def _update_blockers(self, *_args: object) -> None:
        app = self.app
        blockers = {op.id: r for op in app.session.registry if (r := blocker(app, op)) is not None}
        self.browser.set_disabled_reasons(blockers)

    def _on_dock_visible(self, visible: bool) -> None:
        """The dock's tab was selected (or the dock opened): browsing, type to search."""
        window = self.window()
        if visible and self.is_browsing() and window.isVisible() and window.isActiveWindow():
            self.browser.focus_search()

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
        self._update_status()

    # --- columns -----------------------------------------------------------------------
    def _on_materialized(self, ids: tuple[str, ...]) -> None:
        spec = self.app.state.preview
        if spec is not None and set(spec.inputs) & set(ids):
            self._refresh_columns()

    def _refresh_columns(self) -> None:
        for editor in self._column_editors:
            index = int(editor.property("column_input") or 0)
            editor.set_columns(self.columns(index), self.column_kinds(index))  # ty: ignore[missing-attribute]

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

    def needed_text(self) -> str | None:
        """What the form still needs before Apply (None: it is valid)."""
        form = self.form
        if form is None or not (errors := form.get_errors()):
            return None
        names = dict.fromkeys(key.split(".", 1)[0] for key in errors)
        titles = [title for n in names if (title := form.get_field_title(n)) is not None]
        if not titles:
            return str(_("Check the options to apply."))
        return str(_("Still needed to apply: {fields}")).format(fields=", ".join(titles))

    def _update_status(self, _state: object = None) -> None:
        slot = self.app.preview.slot
        is_error = False
        if self.app.state.preview is None:
            self.status_label.clear()
        elif (needed := self.needed_text()) is not None:
            self.status_label.setText(needed)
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


def install(_app: AppController, window: MainWindow) -> None:
    panel, dock = window.widgets.get("params"), window.docks.get("params")
    if isinstance(panel, ParamsPanel) and dock is not None:
        dock.visibilityChanged.connect(panel._on_dock_visible)


DOCKS = (DockSpec("params", _("Operations"), "right", create),)
