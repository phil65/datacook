"""Operations browser: a search field over a tree of the ops, grouped by category.

The browse state of the operations panel (`docks/params.py`). The tree has one group per
category (in the order given, the Steps menu's), each op with its icon, title and a
one-line description, and a "Recently used" group on top. Typing in the search field
filters synchronously (every term must appear in the title, description, category,
English texts, id or the pandas call), highlights the matches and selects the best one.

Starting an op is one click (or Enter): the rows are commands, like the Steps menu and the
palette, not objects to select first. Clicking a category opens / closes it. Keys: Down
moves from the search field into the tree, Up on the first row goes back, typing in the
tree goes to the search field, Enter starts the selected op, Esc clears the search.

Ops that cannot start now (`set_blockers`: no step selected, no second table, a missing
extra) look disabled and say why in the tooltip; starting one shows that reason as a
message (`OpActions.start`), like the menu does.

Building is a plain `QTreeWidget` fill (about 110 rows) and filtering hides rows, so
both are instant; `retranslate()` updates the texts in place.
"""

from typing import TYPE_CHECKING

from prettyqt import iconprovider
from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from datacook.engine import Op


ROLE_OP = QtCore.Qt.ItemDataRole.UserRole
"""Op id of an op row (None on group rows)."""
ROLE_GROUP = QtCore.Qt.ItemDataRole.UserRole + 1
"""Group id of a group row: a category id or `RECENT`."""
ROLE_DESCRIPTION = QtCore.Qt.ItemDataRole.UserRole + 2
ROLE_BLOCKED = QtCore.Qt.ItemDataRole.UserRole + 3
"""Why the op cannot start now (None: it can)."""
ROLE_COUNT = QtCore.Qt.ItemDataRole.UserRole + 4
"""Group rows: number of shown ops."""
ROLE_ICON = QtCore.Qt.ItemDataRole.UserRole + 5
"""Icon name (icons are drawn in the palette's text colour, redone on a palette change)."""
RECENT = "recent"
MATCH_COLOR = QtGui.QColor(229, 153, 0, 110)
"""Background of matched text (the palette's match colour, translucent)."""
Key = QtCore.Qt.Key


def search_text(op: type[Op]) -> str:
    """What the search looks in (lower case): translated and English texts, id, call."""
    parts = [
        str(op.title),
        str(op.description),
        str(op.category.title),
        getattr(op.title, "msgid", ""),
        getattr(op.description, "msgid", ""),
        getattr(op.category.title, "msgid", ""),
        op.id,
        op.id.replace("_", " "),
    ]
    calls = (getattr(op, attr, None) for attr in ("method", "function", "accessor"))
    parts.extend(value for value in calls if isinstance(value, str))
    return "\n".join(parts).lower()


def match_spans(text: str, terms: Sequence[str]) -> list[tuple[int, int]]:
    """Merged `(start, end)` ranges of every occurrence of the terms (case-insensitive)."""
    if not terms or not text:
        return []
    lower = text.lower()
    spans: list[tuple[int, int]] = []
    for term in terms:
        start = lower.find(term)
        while start >= 0:
            spans.append((start, start + len(term)))
            start = lower.find(term, start + 1)
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _score(title: str, terms: Sequence[str]) -> int:
    """Rank of a match (lower is better): title starts with / contains the terms."""
    lower = title.lower()
    if lower.startswith(terms[0]):
        return 0
    if all(t in lower for t in terms):
        return 1
    return 2


def _icon(name: str, color: str | None = None) -> QtGui.QIcon:
    try:
        return iconprovider.get_icon(name, color=color)
    except Exception:  # noqa: BLE001 - an unknown icon name must not break the tree
        return QtGui.QIcon()


class OpItemDelegate(QtWidgets.QStyledItemDelegate):
    """Group rows: chevron, icon, bold title, count; op rows: icon, title, description.

    Matches of the search terms (`terms`) get a coloured background.
    """

    ICON = 18
    PAD = 6

    def __init__(self, parent: QtCore.QObject | None = None):
        super().__init__(parent)
        self.terms: list[str] = []

    def _small(self, font: QtGui.QFont) -> QtGui.QFont:
        small = QtGui.QFont(font)
        small.setPointSizeF(max(font.pointSizeF() * 0.88, 6.0))
        return small

    def sizeHint(  # noqa: N802
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtCore.QSize:
        size = super().sizeHint(option, index)
        metrics = QtGui.QFontMetrics(option.font)
        if index.data(ROLE_OP) is None:
            return QtCore.QSize(size.width(), metrics.height() + 2 * self.PAD)
        small = QtGui.QFontMetrics(self._small(option.font))
        height = metrics.height() + small.height() + self.PAD + 2
        return QtCore.QSize(size.width(), max(height, self.ICON + 2 * self.PAD))

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        title, icon = opt.text, QtGui.QIcon(opt.icon)
        opt.text = ""
        opt.icon = QtGui.QIcon()
        widget = opt.widget
        style = widget.style() if widget is not None else QtWidgets.QApplication.style()
        assert style is not None
        style.drawControl(QtWidgets.QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
        selected = bool(opt.state & QtWidgets.QStyle.StateFlag.State_Selected)
        blocked = index.data(ROLE_BLOCKED) is not None
        palette = opt.palette
        group = QtGui.QPalette.ColorGroup.Disabled if blocked else QtGui.QPalette.ColorGroup.Normal
        role = QtGui.QPalette.ColorRole
        color = palette.color(group, role.HighlightedText if selected else role.Text)
        muted = (
            color
            if selected
            else palette.color(QtGui.QPalette.ColorGroup.Normal, role.PlaceholderText)
        )
        if blocked:
            muted = color
        rect = opt.rect.adjusted(self.PAD, 0, -self.PAD, 0)
        painter.save()
        try:
            if index.data(ROLE_OP) is None:
                self._paint_group(painter, opt, index, rect, title, icon, color, muted)
            else:
                self._paint_op(painter, opt, index, rect, title, icon, color, muted, blocked)
        finally:
            painter.restore()

    def _paint_group(
        self,
        painter: QtGui.QPainter,
        opt: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        rect: QtCore.QRect,
        title: str,
        icon: QtGui.QIcon,
        color: QtGui.QColor,
        muted: QtGui.QColor,
    ) -> None:
        view = opt.widget
        expanded = isinstance(view, QtWidgets.QTreeView) and view.isExpanded(
            view.model().index(index.row(), 0, index.parent())
        )
        metrics = QtGui.QFontMetrics(opt.font)
        painter.setPen(muted)
        painter.setFont(opt.font)
        chevron = QtCore.QRect(rect.x(), rect.y(), metrics.horizontalAdvance("▸ "), rect.height())
        painter.drawText(chevron, QtCore.Qt.AlignmentFlag.AlignVCenter, "▾" if expanded else "▸")
        x = chevron.right() + 2
        top = rect.y() + (rect.height() - self.ICON) // 2
        icon.paint(painter, QtCore.QRect(x, top, self.ICON, self.ICON))
        x += self.ICON + self.PAD
        count = index.data(ROLE_COUNT)
        count_text = str(count) if count is not None else ""
        count_width = metrics.horizontalAdvance(count_text) + self.PAD if count_text else 0
        font = QtGui.QFont(opt.font)
        font.setWeight(QtGui.QFont.Weight.DemiBold)
        text_rect = QtCore.QRect(x, rect.y(), rect.right() - x - count_width, rect.height())
        _draw_text(painter, text_rect, title, font, color, [])
        if count_text:
            painter.setFont(opt.font)
            painter.setPen(muted)
            right = QtCore.QRect(rect.right() - count_width, rect.y(), count_width, rect.height())
            painter.drawText(
                right,
                QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignRight,
                count_text,
            )

    def _paint_op(
        self,
        painter: QtGui.QPainter,
        opt: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        rect: QtCore.QRect,
        title: str,
        icon: QtGui.QIcon,
        color: QtGui.QColor,
        muted: QtGui.QColor,
        blocked: bool,
    ) -> None:
        top = rect.y() + (rect.height() - self.ICON) // 2
        mode = QtGui.QIcon.Mode.Disabled if blocked else QtGui.QIcon.Mode.Normal
        icon.paint(painter, QtCore.QRect(rect.x(), top, self.ICON, self.ICON), mode=mode)
        x = rect.x() + self.ICON + self.PAD + 2
        width = rect.right() - x
        metrics = QtGui.QFontMetrics(opt.font)
        small = self._small(opt.font)
        small_metrics = QtGui.QFontMetrics(small)
        y = rect.y() + (rect.height() - metrics.height() - small_metrics.height()) // 2
        title_rect = QtCore.QRect(x, y, width, metrics.height())
        _draw_text(painter, title_rect, title, opt.font, color, match_spans(title, self.terms))
        description = str(index.data(ROLE_DESCRIPTION) or "")
        if description:
            desc_rect = QtCore.QRect(x, y + metrics.height(), width, small_metrics.height())
            spans = match_spans(description, self.terms)
            _draw_text(painter, desc_rect, description, small, muted, spans)


def _draw_text(
    painter: QtGui.QPainter,
    rect: QtCore.QRect,
    text: str,
    font: QtGui.QFont,
    color: QtGui.QColor,
    spans: Sequence[tuple[int, int]],
) -> None:
    """One elided line; `spans` (of `text`) get the match background where visible."""
    metrics = QtGui.QFontMetrics(font)
    shown = metrics.elidedText(text, QtCore.Qt.TextElideMode.ElideRight, max(rect.width(), 0))
    visible = len(shown) if shown == text else max(len(shown) - 1, 0)  # minus the ellipsis
    for start, end in spans:
        end = min(end, visible)
        if start >= end:
            continue
        x0 = metrics.horizontalAdvance(shown[:start])
        x1 = metrics.horizontalAdvance(shown[:end])
        height = metrics.height()
        top = rect.y() + (rect.height() - height) // 2
        painter.fillRect(QtCore.QRect(rect.x() + x0, top, x1 - x0, height), MATCH_COLOR)
    painter.setFont(font)
    painter.setPen(color)
    painter.drawText(
        rect, QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft, shown
    )


class OpTree(QtWidgets.QTreeWidget):
    """The tree; Enter / click start ops, keys it does not use go to the browser."""

    activated_op = QtCore.Signal(str)
    escape_pressed = QtCore.Signal()
    left_top = QtCore.Signal()
    """Up on the first visible row."""
    typed = QtCore.Signal(str)
    """Printable text typed while the tree has the focus (for the search field)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)  # the delegate draws a chevron on group rows
        self.setIndentation(14)
        self.setUniformRowHeights(False)
        self.setExpandsOnDoubleClick(False)
        self.setMouseTracking(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setItemDelegate(OpItemDelegate(self))
        self.clicked.connect(self._on_clicked)

    @property
    def delegate(self) -> OpItemDelegate:
        delegate = self.itemDelegate()
        assert isinstance(delegate, OpItemDelegate)
        return delegate

    def activate_item(self, item: QtWidgets.QTreeWidgetItem | None) -> None:
        """Start an op row's op; open / close a group row."""
        if item is None:
            return
        op_id = item.data(0, ROLE_OP)
        if op_id is None:
            item.setExpanded(not item.isExpanded())
        else:
            self.activated_op.emit(op_id)

    def _on_clicked(self, index: QtCore.QModelIndex) -> None:
        self.activate_item(self.itemFromIndex(index))

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        plain = event.modifiers() in (
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.KeyboardModifier.KeypadModifier,
        )
        if plain and key in (Key.Key_Return, Key.Key_Enter):
            self.activate_item(self.currentItem())
            event.accept()
            return
        if plain and key == Key.Key_Escape:
            self.escape_pressed.emit()
            event.accept()
            return
        if plain and key == Key.Key_Up and self._is_first(self.currentItem()):
            self.left_top.emit()
            event.accept()
            return
        text = event.text()
        if (
            text
            and text.isprintable()
            and not text.isspace()
            and not (event.modifiers() & ~QtCore.Qt.KeyboardModifier.ShiftModifier)
        ):
            self.typed.emit(text)
            event.accept()
            return
        super().keyPressEvent(event)

    def _is_first(self, item: QtWidgets.QTreeWidgetItem | None) -> bool:
        if item is None:
            return True
        return self.itemAbove(item) is None


class OpBrowser(QtWidgets.QWidget):
    """Search field + `OpTree` of `ops` (already in display order; grouped by category)."""

    op_activated = QtCore.Signal(str)
    """(op id) an op was clicked or Enter was pressed on it."""

    def __init__(self, ops: Iterable[type[Op]], parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("ops-browser")
        self.search = QtWidgets.QLineEdit()
        self.search.setObjectName("ops-search")
        self.search.setClearButtonEnabled(True)
        self._search_icon = self.search.addAction(
            _icon("mdi.magnify", self._icon_color()),
            QtWidgets.QLineEdit.ActionPosition.LeadingPosition,
        )
        self.tree = OpTree()
        self.tree.setObjectName("ops-tree")
        self.empty_label = QtWidgets.QLabel()
        self.empty_label.setObjectName("ops-empty")
        self.empty_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.hide()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.search)
        layout.addWidget(self.empty_label)
        layout.addWidget(self.tree, 1)
        self.setFocusProxy(self.search)

        self._ops: dict[str, type[Op]] = {}
        self._groups: dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._group_titles: dict[str, object] = {}
        self._items: dict[str, list[QtWidgets.QTreeWidgetItem]] = {}
        """Op id -> its rows (the category row and the recently used one)."""
        self._recent: tuple[str, ...] = ()
        self._blockers: dict[str, str] = {}
        self._terms: list[str] = []
        self._expanded: set[str] = {RECENT}
        """Groups the user has open (restored when the search is cleared)."""
        self._filtering = False

        self.search.textChanged.connect(self.set_filter)
        self.search.installEventFilter(self)
        self.tree.activated_op.connect(self.op_activated)
        self.tree.escape_pressed.connect(self._on_tree_escape)
        self.tree.left_top.connect(self.focus_search)
        self.tree.typed.connect(self._on_typed)
        self.tree.itemExpanded.connect(self._on_expanded)
        self.tree.itemCollapsed.connect(self._on_collapsed)
        self._build(ops)
        self.retranslate()

    # --- building ----------------------------------------------------------------------
    def _build(self, ops: Iterable[type[Op]]) -> None:
        self.tree.clear()
        recent = self._add_group(RECENT, _("Recently used"), "mdi.history")
        recent.setHidden(True)
        for op in ops:
            self._ops[op.id] = op
            category = op.category
            group = self._groups.get(category.id)
            if group is None:
                group = self._add_group(category.id, category.title, category.icon)
            self._add_op(group, op)

    def _add_group(self, group_id: str, title: object, icon: str) -> QtWidgets.QTreeWidgetItem:
        item = QtWidgets.QTreeWidgetItem(self.tree)
        item.setData(0, ROLE_GROUP, group_id)
        item.setData(0, ROLE_ICON, icon)
        item.setIcon(0, _icon(icon, self._icon_color()))
        item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
        self._groups[group_id] = item
        self._group_titles[group_id] = title
        return item

    def _add_op(self, group: QtWidgets.QTreeWidgetItem, op: type[Op]) -> QtWidgets.QTreeWidgetItem:
        item = QtWidgets.QTreeWidgetItem(group)
        item.setData(0, ROLE_OP, op.id)
        item.setData(0, ROLE_ICON, op.icon)
        item.setIcon(0, _icon(op.icon, self._icon_color()))
        item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
        self._items.setdefault(op.id, []).append(item)
        self._update_op_item(item, op)
        return item

    def _update_op_item(self, item: QtWidgets.QTreeWidgetItem, op: type[Op]) -> None:
        item.setText(0, str(op.title))
        description = str(op.description)
        item.setData(0, ROLE_DESCRIPTION, description)
        reason = self._blockers.get(op.id)
        item.setData(0, ROLE_BLOCKED, reason)
        tip = "\n\n".join(t for t in (description, reason) if t)
        item.setToolTip(0, tip or str(op.title))

    def _icon_color(self) -> str:
        return self.palette().color(QtGui.QPalette.ColorRole.Text).name()

    def _recolor_icons(self) -> None:
        color = self._icon_color()
        self._search_icon.setIcon(_icon("mdi.magnify", color))
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while (item := iterator.value()) is not None:
            item.setIcon(0, _icon(item.data(0, ROLE_ICON), color))
            iterator += 1

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        if event.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "_search_icon"):
            self._recolor_icons()
        super().changeEvent(event)

    # --- public ------------------------------------------------------------------------
    def retranslate(self) -> None:
        self.search.setPlaceholderText(str(_("Search operations…")))
        self.search.setToolTip(
            str(_("Type to filter; Down moves into the list, Enter starts, Esc clears"))
        )
        self.empty_label.setText(str(_("No operation matches the search.")))
        for group_id, item in self._groups.items():
            item.setText(0, str(self._group_titles[group_id]))
        self._search_texts = {op_id: search_text(op) for op_id, op in self._ops.items()}
        for op_id, items in self._items.items():
            for item in items:
                self._update_op_item(item, self._ops[op_id])
        self._apply_filter()

    def set_recent(self, op_ids: Sequence[str]) -> None:
        """The "Recently used" group (newest first; unknown ids are skipped)."""
        ids = tuple(i for i in op_ids if i in self._ops)
        if ids == self._recent:
            return
        self._recent = ids
        group = self._groups[RECENT]
        for child in group.takeChildren():
            op_id = child.data(0, ROLE_OP)
            if op_id in self._items:
                self._items[op_id] = [i for i in self._items[op_id] if i is not child]
        for op_id in ids:
            self._add_op(group, self._ops[op_id])
        self._apply_filter()

    def set_blockers(self, blockers: Mapping[str, str]) -> None:
        """Op id -> why it cannot start now (shown disabled, reason in the tooltip)."""
        blockers = dict(blockers)
        if blockers == self._blockers:
            return
        self._blockers = blockers
        for op_id, items in self._items.items():
            for item in items:
                self._update_op_item(item, self._ops[op_id])
        self.tree.viewport().update()

    def set_filter(self, text: str) -> None:
        """Show the ops matching every term of `text` (synchronous)."""
        if self.search.text() != text:
            self.search.setText(text)  # comes back here through textChanged
            return
        self._terms = text.lower().split()
        self._apply_filter()

    def clear_filter(self) -> None:
        self.set_filter("")

    def focus_search(self) -> None:
        self.search.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        self.search.selectAll()

    def current_op(self) -> str | None:
        item = self.tree.currentItem()
        return item.data(0, ROLE_OP) if item is not None and not item.isHidden() else None

    def visible_ops(self, group: str | None = None) -> list[str]:
        """Op ids of the shown rows, in tree order (`group`: only that group)."""
        result: list[str] = []
        for group_id, item in self._groups.items():
            if item.isHidden() or (group is not None and group_id != group):
                continue
            for i in range(item.childCount()):
                child = item.child(i)
                if child is not None and not child.isHidden():
                    result.append(child.data(0, ROLE_OP))
        return result

    def visible_groups(self) -> list[str]:
        return [gid for gid, item in self._groups.items() if not item.isHidden()]

    def group_item(self, group_id: str) -> QtWidgets.QTreeWidgetItem:
        return self._groups[group_id]

    def op_item(self, op_id: str, group: str | None = None) -> QtWidgets.QTreeWidgetItem | None:
        """The row of `op_id` (in its category, or in `group`, e.g. `RECENT`)."""
        for item in self._items.get(op_id, []):
            parent = item.parent()
            parent_id = parent.data(0, ROLE_GROUP) if parent is not None else None
            if (group is None and parent_id != RECENT) or parent_id == group:
                return item
        return None

    # --- filtering ---------------------------------------------------------------------
    def _apply_filter(self) -> None:
        terms = self._terms
        texts = self._search_texts
        self.tree.delegate.terms = list(terms)
        self._filtering = True
        best: tuple[int, int, QtWidgets.QTreeWidgetItem] | None = None
        order = 0
        try:
            for group_id, group in self._groups.items():
                shown = 0
                for i in range(group.childCount()):
                    child = group.child(i)
                    if child is None:
                        continue
                    op_id = child.data(0, ROLE_OP)
                    hit = all(t in texts[op_id] for t in terms)
                    child.setHidden(not hit)
                    shown += hit
                    if hit and terms and group_id != RECENT:
                        rank = (_score(child.text(0), terms), order, child)
                        best = rank if best is None or rank[:2] < best[:2] else best
                    order += 1
                hide = shown == 0 or (group_id == RECENT and bool(terms))
                group.setHidden(hide)
                group.setData(0, ROLE_COUNT, shown if terms else None)
                group.setExpanded(bool(terms) or group_id in self._expanded)
        finally:
            self._filtering = False
        self.empty_label.setVisible(bool(terms) and best is None)
        if best is not None:
            self.tree.setCurrentItem(best[2])
            self.tree.scrollToItem(best[2])
        elif not terms:
            self.tree.scrollToTop()
        self.tree.viewport().update()

    def _on_expanded(self, item: QtWidgets.QTreeWidgetItem) -> None:
        if not self._filtering and not self._terms:
            self._expanded.add(item.data(0, ROLE_GROUP))

    def _on_collapsed(self, item: QtWidgets.QTreeWidgetItem) -> None:
        if not self._filtering and not self._terms:
            self._expanded.discard(item.data(0, ROLE_GROUP))

    # --- keys --------------------------------------------------------------------------
    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        if watched is self.search and event.type() == QtCore.QEvent.Type.KeyPress:
            assert isinstance(event, QtGui.QKeyEvent)
            if self._search_key(event):
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def _search_key(self, event: QtGui.QKeyEvent) -> bool:
        if event.modifiers() not in (
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.KeyboardModifier.KeypadModifier,
        ):
            return False
        match event.key():
            case Key.Key_Down | Key.Key_PageDown:
                self._enter_tree()
                return True
            case Key.Key_Return | Key.Key_Enter:
                if (op_id := self.current_op()) is not None and self._terms:
                    self.op_activated.emit(op_id)
                else:
                    self._enter_tree()
                return True
            case Key.Key_Escape if self.search.text():
                self.clear_filter()
                return True
        return False

    def _enter_tree(self) -> None:
        item = self.tree.currentItem()
        parent = item.parent() if item is not None else None
        if item is None or item.isHidden() or (parent is not None and parent.isHidden()):
            item = self._first_visible()
        if item is not None:
            self.tree.setCurrentItem(item)
        self.tree.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    def _first_visible(self) -> QtWidgets.QTreeWidgetItem | None:
        """The first shown op while searching, else the first shown row."""
        for group in self._groups.values():
            if group.isHidden():
                continue
            if not self._terms:
                return group
            for i in range(group.childCount()):
                child = group.child(i)
                if child is not None and not child.isHidden():
                    return child
        return None

    def _on_tree_escape(self) -> None:
        self.clear_filter()
        self.focus_search()

    def _on_typed(self, text: str) -> None:
        self.search.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        self.search.insert(text)
