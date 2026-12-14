"""Dialog for the other inputs of a merge / concat: the tables first, all steps on request."""

from typing import TYPE_CHECKING

from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.app.docks.nodetree import format_shape
from datacook.engine.tables import op_title, table_ids, table_name, tree_order
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Iterable

    from datacook.app.protocols import SessionLike


ID_ROLE = QtCore.Qt.ItemDataRole.UserRole
CHECKED = QtCore.Qt.CheckState.Checked


def step_text(session: SessionLike, nid: str) -> str:
    """Name, last step and (if known) shape: `orders.csv - Filter rows (1,200 x 5)`."""
    node = session.get(nid)
    if node is None:
        return nid
    parts = dict.fromkeys((table_name(session, nid), op_title(session, node)))
    text = " \u2013 ".join(parts)
    shape = format_shape(session.summary(nid))
    return f"{text} ({shape})" if shape else text


class TableChooser(QtWidgets.QDialog):
    """Choose one (`multiple=False`) or several of `candidates` (node ids).

    Items are in tree order, `chosen()` too, so a concat gets the order shown. Middle steps
    (grey) are hidden until "Show all steps" is checked, which it is from the start when no
    candidate is a table. A checked middle step stays visible: nothing hidden is chosen.
    """

    def __init__(
        self,
        session: SessionLike,
        title: str,
        label: str,
        candidates: Iterable[str],
        *,
        multiple: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("table-chooser")
        self.setWindowTitle(title)
        self.resize(460, 340)
        self.multiple = multiple
        wanted = set(candidates)
        self._tables = wanted & set(table_ids(session))
        self.items = QtWidgets.QListWidget(self)
        self.items.setObjectName("table-chooser-items")
        ids = [nid for nid in tree_order(session) if nid in wanted]
        texts = [step_text(session, nid) for nid in ids]
        grey = self.palette().brush(QtGui.QPalette.ColorRole.PlaceholderText)
        for nid, text in zip(ids, texts, strict=True):
            # two branches of one named step can look the same
            item = QtWidgets.QListWidgetItem(
                f"{text} [{nid[:6]}]" if texts.count(text) > 1 else text
            )
            item.setData(ID_ROLE, nid)
            if nid not in self._tables:
                item.setForeground(grey)
            if multiple:
                item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(QtCore.Qt.CheckState.Unchecked)
            self.items.addItem(item)
        self.show_all = QtWidgets.QCheckBox(str(_("Show all steps")), self)
        self.show_all.setObjectName("table-chooser-all")
        self.show_all.setChecked(not self._tables)
        self.show_all.setEnabled(0 < len(self._tables) < len(ids))
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(label, self))
        layout.addWidget(self.items)
        layout.addWidget(self.show_all)
        layout.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.show_all.toggled.connect(self._update)
        if multiple:
            self.items.itemChanged.connect(self._update_ok)
        else:
            self.items.itemSelectionChanged.connect(self._update_ok)
            self.items.itemDoubleClicked.connect(self.accept)
        self._update()

    def _rows(self) -> list[QtWidgets.QListWidgetItem]:
        return [self.items.item(i) for i in range(self.items.count())]

    def visible_ids(self) -> list[str]:
        return [item.data(ID_ROLE) for item in self._rows() if not item.isHidden()]

    def chosen(self) -> list[str]:
        """The chosen node ids, in the order shown."""
        if self.multiple:
            return [i.data(ID_ROLE) for i in self._rows() if i.checkState() == CHECKED]
        return [item.data(ID_ROLE) for item in self.items.selectedItems()]

    def _update(self, _checked: object = None) -> None:
        show_all = self.show_all.isChecked()
        for item in self._rows():
            keep = self.multiple and item.checkState() == CHECKED
            item.setHidden(not (show_all or keep or item.data(ID_ROLE) in self._tables))
        if not self.multiple:
            selected = self.items.selectedItems()
            if not selected or selected[0].isHidden():
                visible = (i for i, item in enumerate(self._rows()) if not item.isHidden())
                self.items.setCurrentRow(next(visible, -1))
        self._update_ok()

    def _update_ok(self, _item: object = None) -> None:
        ok = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(bool(self.chosen()))

    def ask(self) -> list[str] | None:
        """Show the dialog; the chosen ids, None if cancelled."""
        accepted = self.exec() == QtWidgets.QDialog.DialogCode.Accepted
        return self.chosen() if accepted else None
