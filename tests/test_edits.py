"""engine.edits: reversible tree edits (the agent server's all-or-nothing batches)."""

import pytest

from datacook.engine import Session, edits
from datacook.engine.ops import rows, sources


def chain(session: Session) -> tuple[str, str, str]:
    a = session.add(sources.InlineData.record(data={"x": [1, 2, 3]}), node_id="a")
    b = session.add(rows.Head.record(n=2), [a], node_id="b")
    c = session.add(rows.Tail.record(n=1), [b], node_id="c")
    return a.id, b.id, c.id


def test_apply_all_reverts_on_failure(session: Session) -> None:
    _a, b, c = chain(session)
    before = session.nodes()
    batch = [
        edits.AddStep(rows.Head.record(n=1), (c,), "d"),
        edits.EditStep(b, rows.Head.record(n=3), name="B"),
        edits.RemoveStep(c),
        edits.AddStep(rows.Head.record(n=1), ("ghost",), "e"),
    ]
    with pytest.raises(edits.EditError) as info:
        edits.apply_all(session, batch)
    assert info.value.index == 3
    assert [(n.id, n.parents, n.record, n.name) for n in session.nodes()] == [
        (n.id, n.parents, n.record, n.name) for n in before
    ]


def test_remove_subtree_after_a_reverted_remove_step(session: Session) -> None:
    """A step re-added by a revert comes before its children again (parents first)."""
    a, b, c = chain(session)
    step = edits.RemoveStep(b)
    step.apply(session)
    step.revert(session)
    assert [n.id for n in session.nodes()] == [a, b, c]
    assert session[c].parents == (b,)
    subtree = edits.RemoveSubtree(b)
    subtree.apply(session)
    assert [n.id for n in session.nodes()] == [a]
    subtree.revert(session)
    assert [n.id for n in session.nodes()] == [a, b, c]


def test_blocked_steps_stay_blocked_through_remove_and_revert(session: Session) -> None:
    _a, b, _c = chain(session)
    session.block_code([b])
    removed = edits.RemoveSubtree(b)
    removed.apply(session)
    assert session.blocked_records() == (session_record := removed._snapshot[0].record,)
    removed.revert(session)
    assert session.blocked_ids() == (b,)
    assert session_record == session[b].record
