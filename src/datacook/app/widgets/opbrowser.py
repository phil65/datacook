"""The ops as `FilterTree` groups: what the operations panel's browser shows.

The browser itself is prettyqt's `FilterTree` (`docks/params.py` builds it): a search
field over a tree with one group per category (in the order given, the Steps menu's;
closed until the user opens them), "Recently used" on top, match highlighting, disabled
rows with the reason (`actions.blocker`) and the keys. This module only turns the ops
into its groups; `search_text` adds the English texts, the id and the pandas call to
what the search looks in, so "fillna" or the English title find an op in German, too.
"""

from typing import TYPE_CHECKING

from prettyqt.custom_widgets.filtertree import FilterTreeGroup, FilterTreeItem


if TYPE_CHECKING:
    from collections.abc import Iterable

    from datacook.engine import Op


def search_text(op: type[Op]) -> str:
    """Extra search keywords (lower case): category and English texts, id, pandas call."""
    parts = [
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


def op_item(op: type[Op]) -> FilterTreeItem:
    """The browser row of `op` (translated texts: rebuilt on a language change)."""
    return FilterTreeItem(
        op.id, str(op.title), str(op.description), op.icon, keywords=search_text(op)
    )


def op_groups(ops: Iterable[type[Op]]) -> list[FilterTreeGroup]:
    """One closed group per category of `ops` (already in display order)."""
    groups: dict[str, tuple[type[Op], list[FilterTreeItem]]] = {}
    for op in ops:
        groups.setdefault(op.category.id, (op, []))[1].append(op_item(op))
    return [
        FilterTreeGroup(
            str(op.category.title), items, icon=op.category.icon, id=category, expanded=False
        )
        for category, (op, items) in groups.items()
    ]
