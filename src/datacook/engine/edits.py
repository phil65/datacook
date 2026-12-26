"""Tree edits that can be reverted (Qt-free): undo steps and the agents' batches.

An `Edit` changes a session's tree (`apply`) and can take that back (`revert`), keeping node
ids, so a batch of edits is one unit: `apply_all` applies them in order and, if one fails,
reverts the ones before it and raises `EditError` naming the failing edit. Nothing here
computes frames; the caller checks the results and calls `revert_all` to roll back.

Reverts restore the state from before the edit, so they are meant to run last first (an
undo stack): the app's undo stack holds these edits too (`app/commands.EditsCommand`: one
user action, or an agent's whole batch, per undo step).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.node import Node
    from datacook.engine.ops import OpRecord
    from datacook.engine.plots import PlotRecord


class Tree(Protocol):
    """The session methods edits use (`engine.Session`, the app's `SessionLike`)."""

    def get(self, node_id: str) -> Node | None: ...

    def nodes(self) -> tuple[Node, ...]: ...

    def children(self, node_id: str) -> tuple[Node, ...]: ...

    def descendants(self, node_id: str) -> tuple[str, ...]: ...

    def add(
        self,
        record: OpRecord,
        parents: Sequence[Node | str] = (),
        *,
        name: str | None = None,
        comment: str | None = None,
        node_id: str | None = None,
        plots: Sequence[PlotRecord] = (),
    ) -> Node: ...

    def update(
        self,
        node_id: str,
        record: OpRecord | None = None,
        *,
        name: str | None = None,
        comment: str | None = None,
        plots: Sequence[PlotRecord] | None = None,
    ) -> Node: ...

    def remove(self, node_id: str) -> tuple[str, ...]: ...

    def reparent(self, node_id: str, parents: Sequence[Node | str]) -> Node: ...

    def remove_step(self, node_id: str) -> Node: ...


class EditError(Exception):
    """Edit number `index` (from 0) of a batch failed; the edits before it were reverted."""

    def __init__(self, index: int, error: BaseException) -> None:
        super().__init__(f"edit {index}: {error}")
        self.index = index
        self.error = error


class Edit(Protocol):
    node_id: str
    """The step it adds, edits or removes."""

    def apply(self, tree: Tree) -> None: ...

    def revert(self, tree: Tree) -> None: ...


@dataclass
class AddStep:
    """A new step (`node_id` chosen up front, so later edits of a batch can name it)."""

    record: OpRecord
    parents: tuple[str, ...]
    node_id: str
    name: str | None = None
    comment: str | None = None

    def apply(self, tree: Tree) -> None:
        tree.add(
            self.record, self.parents, name=self.name, comment=self.comment, node_id=self.node_id
        )

    def revert(self, tree: Tree) -> None:
        if tree.get(self.node_id) is not None:
            tree.remove(self.node_id)


@dataclass
class EditStep:
    """New params (`record`), name or comment of a step (None: unchanged)."""

    node_id: str
    record: OpRecord | None = None
    name: str | None = None
    comment: str | None = None
    _old: Node | None = field(default=None, init=False, repr=False)

    def apply(self, tree: Tree) -> None:
        old = tree.get(self.node_id)
        if old is None:
            raise KeyError(self.node_id)
        self._old = old
        tree.update(self.node_id, self.record, name=self.name, comment=self.comment)

    def revert(self, tree: Tree) -> None:
        old = self._old
        if old is None or tree.get(self.node_id) is None:
            return
        tree.update(self.node_id, old.record, name=old.name or "", comment=old.comment or "")

    def merge(self, then: EditStep) -> bool:
        """Take over `then`, an edit of the same step applied right after this one.

        The revert still goes back to before this edit: consecutive renames of a step are
        one undo step. False (nothing changed) for another step.
        """
        if then.node_id != self.node_id:
            return False
        if then.record is not None:
            self.record = then.record
        if then.name is not None:
            self.name = then.name
        if then.comment is not None:
            self.comment = then.comment
        return True


@dataclass
class RemoveSubtree:
    """A step and every step after it; revert re-adds them with the same ids.

    Known limit: re-added steps go to the end of their parents' children.
    """

    node_id: str
    _snapshot: tuple[Node, ...] = field(default=(), init=False, repr=False)

    def removed(self) -> set[str]:
        """The ids of the steps `apply` removed."""
        return {node.id for node in self._snapshot}

    def apply(self, tree: Tree) -> None:
        if tree.get(self.node_id) is None:
            raise KeyError(self.node_id)
        ids = {self.node_id, *tree.descendants(self.node_id)}
        self._snapshot = tuple(n for n in tree.nodes() if n.id in ids)  # parents first
        tree.remove(self.node_id)

    def revert(self, tree: Tree) -> None:
        for node in self._snapshot:
            if tree.get(node.id) is None:
                tree.add(
                    node.record,
                    node.parents,
                    name=node.name,
                    comment=node.comment,
                    node_id=node.id,
                    plots=node.plots,
                )


@dataclass
class RemoveStep:
    """One middle step; the steps after it move to its parent (`Session.remove_step`)."""

    node_id: str
    _node: Node | None = field(default=None, init=False, repr=False)
    _children: tuple[tuple[str, tuple[str, ...]], ...] = field(default=(), init=False, repr=False)

    def apply(self, tree: Tree) -> None:
        children = tuple((c.id, c.parents) for c in tree.children(self.node_id))
        self._node = tree.remove_step(self.node_id)
        self._children = children

    def revert(self, tree: Tree) -> None:
        node = self._node
        if node is None or tree.get(node.id) is not None:
            return
        tree.add(
            node.record,
            node.parents,
            name=node.name,
            comment=node.comment,
            node_id=node.id,
            plots=node.plots,
        )
        for child, parents in self._children:
            if tree.get(child) is not None:
                tree.reparent(child, parents)


@dataclass
class SetPlots:
    """Replace a step's saved plots (`Node.plots`); revert restores the old ones."""

    node_id: str
    plots: tuple[PlotRecord, ...]
    _old: tuple[PlotRecord, ...] | None = field(default=None, init=False, repr=False)

    def apply(self, tree: Tree) -> None:
        node = tree.get(self.node_id)
        if node is None:
            raise KeyError(self.node_id)
        self._old = node.plots
        tree.update(self.node_id, plots=self.plots)

    def revert(self, tree: Tree) -> None:
        if self._old is not None and tree.get(self.node_id) is not None:
            tree.update(self.node_id, plots=self._old)

    def merge(self, then: SetPlots) -> bool:
        """Take over the plots of `then`, applied right after this edit of the same step.

        The revert still restores the plots from before this edit (edits of one saved plot
        are one undo step). False (nothing changed) for another step.
        """
        if then.node_id != self.node_id:
            return False
        self.plots = then.plots
        return True


def apply_all(tree: Tree, edits: Sequence[Edit]) -> None:
    """Apply `edits` in order; on a failure revert the applied ones and raise `EditError`."""
    for i, edit in enumerate(edits):
        try:
            edit.apply(tree)
        except Exception as e:
            revert_all(tree, edits[:i])
            raise EditError(i, e) from e


def revert_all(tree: Tree, edits: Sequence[Any]) -> None:
    """Revert applied `edits` (last first)."""
    for edit in reversed(edits):
        edit.revert(tree)
