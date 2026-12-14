"""Tables (the ends of the lines of steps): which nodes, their order and their names."""

from typing import TYPE_CHECKING

import pytest

from datacook.engine.ops import combine, rows, sources
from datacook.engine.tables import table_ids, table_name, tree_order


if TYPE_CHECKING:
    from datacook.engine import Node, Session


def _source(session: Session, name: str | None = None) -> Node:
    return session.add(sources.InlineData.record(data={"k": [1, 2]}), name=name)


def _head(session: Session, parent: Node, name: str | None = None) -> Node:
    return session.add(rows.Head.record(n=1), [parent], name=name)


def test_the_end_of_a_line_is_the_table(session: Session) -> None:
    assert table_ids(session) == ()
    src = _source(session)
    assert table_ids(session) == (src.id,)
    a = _head(session, src)
    b = _head(session, a)
    assert table_ids(session) == (b.id,)
    branch = _head(session, a)
    assert table_ids(session) == (b.id, branch.id)
    session.remove(b.id)
    session.remove(branch.id)
    assert table_ids(session) == (a.id,)


def test_merge_continues_the_first_input_only(session: Session) -> None:
    left, right = _source(session), _source(session)
    merged = session.add(combine.Merge.record(on=["k"]), [left, right])
    assert table_ids(session) == (merged.id, right.id)
    extra = _source(session)
    stacked = session.add(combine.Concat.record(), [merged, right, extra])
    assert table_ids(session) == (stacked.id, right.id, extra.id)


def test_self_merge(session: Session) -> None:
    src = _source(session)
    merged = session.add(combine.Merge.record(on=["k"]), [src, src])
    assert table_ids(session) == (merged.id,)
    assert tree_order(session) == (src.id, merged.id)


def test_a_table_keeps_its_place_while_its_line_grows(session: Session) -> None:
    a, b = _source(session), _source(session)
    assert table_ids(session) == (a.id, b.id)
    a2 = _head(session, a)  # newest node, still the first table
    assert table_ids(session) == (a2.id, b.id)
    assert tree_order(session) == (a.id, a2.id, b.id)


def test_order_follows_children_after_removing_a_step(session: Session) -> None:
    a1 = _source(session)
    a2 = _head(session, a1)
    a3 = _head(session, a2)
    b = _head(session, a1)
    session.remove_step(a2.id)  # a3 moves behind b, also in the Steps tree
    assert [n.id for n in session.children(a1.id)] == [b.id, a3.id]
    assert table_ids(session) == (b.id, a3.id)


def test_long_line(session: Session) -> None:
    node = _source(session, name="long")
    for _ in range(3000):
        node = _head(session, node)
    assert table_ids(session) == (node.id,)
    assert table_name(session, node.id) == "long"


def test_name_follows_the_line(session: Session) -> None:
    src = _source(session)
    title = str(sources.InlineData.title)
    a = _head(session, src)
    assert table_name(session, a.id) == title
    session.update(src.id, name="sales")
    assert table_name(session, a.id) == "sales"
    b = _head(session, a, name="top")
    c = _head(session, b)
    assert table_name(session, c.id) == "top"
    assert table_name(session, a.id) == "sales"
    other = _source(session, name="stores")
    merged = session.add(combine.Merge.record(on=["k"]), [c, other])
    assert table_name(session, merged.id) == "top"
    assert table_name(session, "gone") == "gone"


@pytest.mark.parametrize(
    ("record", "name"),
    [
        (sources.ReadCsv.record(path="/data/orders.csv"), "orders.csv"),
        (sources.ReadCsv.record(path=r"C:\data\orders.csv"), "orders.csv"),
        (sources.ReadCsv.record(path=""), str(sources.ReadCsv.title)),
        (sources.ReadExcel.record(path="/data/book.xlsx"), "book.xlsx"),
        (sources.ReadExcel.record(path="/data/book.xlsx", sheet_name="May"), "book.xlsx [May]"),
        (sources.ReadVegaDataset.record(dataset="cars"), "cars"),
    ],
)
def test_source_names(session: Session, record, name: str) -> None:
    node = _head(session, session.add(record))
    assert table_name(session, node.id) == name
