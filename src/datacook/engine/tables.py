"""The tables of a session (Qt-free): the ends of its lines of steps.

A line follows first parents, like the Steps tree (a merge is shown under its first input).
A node is a table when no step continues its line, i.e. it is no node's `parents[0]`; being
the second input of a merge does not end that. Derived from the tree, nothing is stored.
Design: `docs/design/tables-dock.md`.
"""

import pathlib
from typing import TYPE_CHECKING, Protocol


if TYPE_CHECKING:
    from collections.abc import Iterator

    from datacook.engine.node import Node
    from datacook.engine.ops import Op, Params
    from datacook.engine.registry import Registry


class TreeReader(Protocol):
    @property
    def registry(self) -> Registry[type[Op]]: ...

    def get(self, node_id: str) -> Node | None: ...

    def roots(self) -> tuple[Node, ...]: ...

    def children(self, node_id: str) -> tuple[Node, ...]: ...


def _walk(session: TreeReader) -> Iterator[tuple[str, bool]]:
    """`(node id, is a table)`, depth first in the order of the Steps tree (no recursion)."""
    stack = [node.id for node in reversed(session.roots())]
    while stack:
        nid = stack.pop()
        following = [c.id for c in session.children(nid) if c.parents[0] == nid]
        yield nid, not following
        stack.extend(reversed(following))


def tree_order(session: TreeReader) -> tuple[str, ...]:
    """All node ids in the order of the Steps tree (depth first)."""
    return tuple(nid for nid, _table in _walk(session))


def table_ids(session: TreeReader) -> tuple[str, ...]:
    """The tables, in tree order: a table keeps its place while steps are added to it."""
    return tuple(nid for nid, table in _walk(session) if table)


def op_title(session: TreeReader, node: Node) -> str:
    """The (translated) title of a node's op; its id if the op is not registered."""
    try:
        return str(session.registry.get(node.op_id).title)
    except KeyError:
        return node.op_id


def table_name(session: TreeReader, node_id: str) -> str:
    """Name of the table at `node_id`: the last name given on its line.

    Without one: what the line's reader reads (file name, sample dataset), else the title of
    the line's first op. So a name stays with the table while steps are added.
    """
    node = session.get(node_id)
    if node is None:
        return node_id
    while not node.name:
        parent = session.get(node.parents[0]) if node.parents else None
        if parent is None:
            return _source_name(node.record.params) or op_title(session, node)
        node = parent
    return node.name


def _source_name(params: Params) -> str:
    """File name (and sheet) or dataset name of a reader's params ("" if it has none)."""
    name = sheet = ""
    values = dict(params)  # no copies: called for every repaint of an unnamed table
    for field, info in type(params).model_fields.items():
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
        value = values[field]
        match extra.get("widget"):
            case "file" | "vega_dataset" if isinstance(value, str):
                # reads both separators: projects move between Windows and the rest
                name = pathlib.PureWindowsPath(value).name
            case "excel_sheet" if value != info.default:
                sheet = f" [{value}]"
    return f"{name}{sheet}" if name else ""
