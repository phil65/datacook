"""The undo stack's command: engine edits (`engine.edits`) as one undo step (GUI thread).

Every change of the tree is an `engine.edits` edit (add, edit, remove a step, saved plots;
they store node ids and op records only, never frames: undo recomputes on demand), so the
undo logic exists once, for the user's actions (`CommandController`) and the agents'
batches alike. `EditsCommand` holds the edits of one undo step: `redo` applies them,
`undo` reverts them (last first).

`CommandController.push` runs a command (`run()`) before it goes on the stack: a command
that fails (e.g. a refused "delete step") raises the edit's error and leaves the stack,
including its redo history, untouched. The stack's first `redo` of a pushed command is then
a no-op. Edits that already ran (an agent's batch, an imported notebook) go on the stack
with `ran=True` (`CommandController.push_applied`).
"""

from typing import TYPE_CHECKING

from prettyqt.qt import QtGui

from datacook.engine import edits


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.app.protocols import SessionLike


MERGE_ID = 1001
"""`QUndoCommand.id` of commands with a `merge_key` (Qt merges only equal ids)."""


class EditsCommand(QtGui.QUndoCommand):
    """Engine edits as one undo step.

    `merge_key` set: a command pushed right after one with the same key merges into it (one
    undo step for consecutive renames of a step, or edits of one saved plot): the first
    command takes over the new values of the second (`EditStep.merge`, `SetPlots.merge`)
    and keeps what its undo restores.
    """

    def __init__(
        self,
        session: SessionLike,
        applied: Sequence[edits.Edit],
        text: object,
        *,
        merge_key: object = None,
        ran: bool = False,
    ) -> None:
        super().__init__(str(text))
        self.session = session
        self.edits = tuple(applied)
        self.merge_key = merge_key
        self._ran = ran

    def run(self) -> None:
        """First execution, before the push: raises the failing edit's error, nothing applied."""
        try:
            edits.apply_all(self.session, self.edits)
        except edits.EditError as e:
            raise e.error from None
        self._ran = True

    def redo(self) -> None:
        if self._ran:
            self._ran = False
            return
        edits.apply_all(self.session, self.edits)

    def undo(self) -> None:
        edits.revert_all(self.session, self.edits)

    def id(self) -> int:
        return MERGE_ID if self.merge_key is not None else -1

    def mergeWith(self, other: QtGui.QUndoCommand) -> bool:  # noqa: N802
        if (
            not isinstance(other, EditsCommand)
            or other.merge_key != self.merge_key
            or len(self.edits) != 1
            or len(other.edits) != 1
        ):
            return False
        mine, theirs = self.edits[0], other.edits[0]
        if isinstance(mine, edits.EditStep) and isinstance(theirs, edits.EditStep):
            return mine.merge(theirs)
        if isinstance(mine, edits.SetPlots) and isinstance(theirs, edits.SetPlots):
            return mine.merge(theirs)
        return False
