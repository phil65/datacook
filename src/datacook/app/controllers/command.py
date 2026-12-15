"""CommandController: every Session mutation, undoable (GUI thread only)."""

import contextlib
from typing import TYPE_CHECKING

from prettyqt import gui
from prettyqt.qt import QtCore

from datacook.app import commands
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from datacook.app.protocols import SessionLike
    from datacook.engine import OpRecord
    from datacook.engine.edits import Edit
    from datacook.engine.plots import PlotRecord


class CommandController(QtCore.QObject):
    """Owns the undo stack. Docks never call `Session.add/update/remove` directly.

    Undo / redo actions for menus: `undo_stack.createUndoAction(parent)` /
    `createRedoAction(parent)`. The clean state of the stack is the "saved" state.
    """

    def __init__(self, session: SessionLike, parent: QtCore.QObject | None = None):
        super().__init__(parent)
        self.session = session
        self.undo_stack = gui.UndoStack(self)

    def push(self, command: commands.SessionCommand) -> commands.SessionCommand:
        """Run `command`, then put it on the stack; a failing command raises, stack untouched.

        `QUndoStack.push` drops the redo history first, so a refused command must never
        reach it.
        """
        command.run()
        self.undo_stack.push(command)
        return command

    # --- operations --------------------------------------------------------------------
    def add_node(
        self,
        record: OpRecord,
        parents: Sequence[str] = (),
        *,
        name: str | None = None,
        comment: str | None = None,
        node_id: str | None = None,
    ) -> str:
        """Add a step (a new root if `parents` is empty, a branch if the parent has children)."""
        cmd = commands.AddNodeCommand(
            self.session, record, parents, name=name, comment=comment, node_id=node_id
        )
        self.push(cmd)
        return cmd.node_id

    def remove_subtree(self, node_id: str) -> None:
        self.push(commands.RemoveSubtreeCommand(self.session, node_id))

    def remove_step(self, node_id: str) -> None:
        """Delete one middle step, keep its children (they move to its parent).

        Raises `engine.restructure.StepError` (translated reason) for sources, merges and
        children that use columns the parent does not have.
        """
        self.push(commands.RemoveStepCommand(self.session, node_id))

    def edit_params(self, node_id: str, record: OpRecord) -> None:
        node = self.session.get(node_id)
        if node is not None and node.record == record:
            return
        self.push(commands.EditParamsCommand(self.session, node_id, record))

    def push_applied(self, applied: Sequence[Edit], text: object) -> commands.EditsCommand:
        """Put engine edits that already ran (an agent's batch) on the stack as one step."""
        command = commands.EditsCommand(self.session, applied, text)
        self.undo_stack.push(command)
        return command

    def rename(self, node_id: str, name: str) -> None:
        self.push(commands.RenameCommand(self.session, node_id, name))

    def set_comment(self, node_id: str, comment: str) -> None:
        self.push(commands.CommentCommand(self.session, node_id, comment))

    # --- saved plots (`Node.plots`) -----------------------------------------------------
    def add_plot(self, node_id: str, record: PlotRecord) -> int:
        """Save a plot on the node; returns its index in `node.plots`."""
        node = self.session.get(node_id)
        if node is None:
            raise KeyError(node_id)
        plots = (*node.plots, record)
        self.push(commands.SetPlotsCommand(self.session, node_id, plots, _("Save plot")))
        return len(plots) - 1

    def edit_plot(self, node_id: str, index: int, record: PlotRecord) -> None:
        """Replace saved plot `index`; consecutive edits of it are one undo step."""
        node = self.session.get(node_id)
        if node is None:
            raise KeyError(node_id)
        _check_plot_index(node.plots, index)
        if node.plots[index] == record:
            return
        plots = (*node.plots[:index], record, *node.plots[index + 1 :])
        cmd = commands.SetPlotsCommand(
            self.session, node_id, plots, _("Edit plot"), merge_key=("edit", node_id, index)
        )
        self.push(cmd)

    def remove_plot(self, node_id: str, index: int) -> None:
        node = self.session.get(node_id)
        if node is None:
            raise KeyError(node_id)
        _check_plot_index(node.plots, index)
        plots = (*node.plots[:index], *node.plots[index + 1 :])
        self.push(commands.SetPlotsCommand(self.session, node_id, plots, _("Delete plot")))

    @contextlib.contextmanager
    def macro(self, text: object) -> Generator[None]:
        """Group the commands pushed inside into one undo step."""
        self.undo_stack.beginMacro(str(text))
        try:
            yield
        finally:
            self.undo_stack.endMacro()

    # --- stack -------------------------------------------------------------------------
    def undo(self) -> None:
        self.undo_stack.undo()

    def redo(self) -> None:
        self.undo_stack.redo()

    def can_undo(self) -> bool:
        return self.undo_stack.canUndo()

    def can_redo(self) -> bool:
        return self.undo_stack.canRedo()

    def clear(self) -> None:
        """New / open project: forget the history."""
        self.undo_stack.clear()

    def is_clean(self) -> bool:
        return self.undo_stack.isClean()

    def set_clean(self) -> None:
        self.undo_stack.setClean()


def _check_plot_index(plots: tuple[PlotRecord, ...], index: int) -> None:
    """Saved plot indices count from 0 (a negative one would duplicate plots on slicing)."""
    if not 0 <= index < len(plots):
        msg = f"no saved plot {index} (the node has {len(plots)})"
        raise IndexError(msg)
