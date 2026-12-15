"""#2 / #13 (engine): code steps of projects and recipes, blocking them until approved."""

from typing import TYPE_CHECKING

import pandas as pd
import pytest

from datacook.engine import EventKind, OpError, Session, project, recipes, trust
from datacook.engine.ops import code, default_ops, rows, sources


if TYPE_CHECKING:
    import pathlib


def _project(marker: pathlib.Path) -> dict:
    """The project of issue #2: its custom code creates `marker`."""
    return {
        "format": "datacook-project",
        "version": 1,
        "nodes": [
            {"id": "n1", "op": "inline_data", "params": {"data": {"a": [1, 2]}}, "parents": []},
            {
                "id": "n2",
                "op": "custom_code",
                "params": {"code": f"open({marker.as_posix()!r}, 'w').write('x')"},
                "parents": ["n1"],
                "name": "Drop missing rows",
            },
            {"id": "n3", "op": "filter_rows", "params": {"expr": "a > 1"}, "parents": ["n2"]},
        ],
    }


def test_session_code_steps_lists_custom_code_only(tmp_path: pathlib.Path) -> None:
    with Session() as session:
        project.from_dict(session, _project(tmp_path / "m"))
        steps = trust.session_code_steps(session.nodes(), session.registry)
    assert [(s.key, s.op_id, s.name) for s in steps] == [("n2", "custom_code", "Drop missing rows")]
    assert (tmp_path / "m").as_posix() in steps[0].code
    assert steps[0].label == "Drop missing rows (Custom code)"
    assert not (tmp_path / "m").exists()  # loading runs nothing


def test_recipe_code_steps_and_fingerprint() -> None:
    registry = default_ops()
    recipe = recipes.Recipe(
        name="Clean",
        steps=(
            recipes.RecipeStep(rows.Head.record(n=2)),
            recipes.RecipeStep(code.CustomCode.record(code="df = df"), (0,), name="Tidy"),
        ),
    )
    steps = trust.recipe_code_steps(recipe, registry)
    assert [(s.key, s.label, s.code) for s in steps] == [("2", "Tidy (Custom code)", "df = df")]
    renamed = recipes.Recipe(
        name="Other",
        steps=(recipes.RecipeStep(code.CustomCode.record(code="df = df"), name="x"),),
    )
    same = trust.fingerprint(trust.recipe_code_steps(renamed, registry))
    assert trust.fingerprint(steps) == same  # names and positions do not count
    changed = recipes.Recipe(
        name="Clean", steps=(recipes.RecipeStep(code.CustomCode.record(code="df = df.head()")),)
    )
    assert trust.fingerprint(trust.recipe_code_steps(changed, registry)) != same


def test_blocked_code_does_not_run_until_unblocked(tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "m"
    with Session() as session:
        project.from_dict(session, _project(marker))
        session.block_code(["n2"])
        assert session.blocked_ids() == ("n2",)
        with pytest.raises(trust.CodeBlocked, match="not run yet"):
            session.materialize("n2")
        with pytest.raises(trust.CodeBlocked):  # a step after it fails the same way
            session.materialize("n3")
        assert isinstance(session.error("n3"), trust.CodeBlocked)
        with pytest.raises(trust.CodeBlocked):  # an edit preview of the same code
            session.evaluate(session["n2"].record, ["n1"])
        assert len(session.materialize("n1")) == 2  # other steps compute
        assert not marker.exists()
        events = []
        session.subscribe(events.append)
        assert session.unblock_code() == ("n2",)
        assert session.blocked_ids() == ()
        assert [(e.kind, e.node_ids) for e in events] == [(EventKind.INVALIDATED, ("n2", "n3"))]
        assert session.error("n3") is None
        assert list(session.materialize("n3")["a"]) == [2]
        assert marker.exists()


def test_blocked_step_stays_blocked_when_edited_or_removed(tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "m"
    with Session() as session:
        project.from_dict(session, _project(marker))
        session.block_code(["n2"])
        original = session["n2"].record
        edited = code.CustomCode.Params(code=original.params.code + "  # looked at it")
        session.update("n2", params=edited)
        assert session.blocked_ids() == ("n2",)  # editing is no approval
        with pytest.raises(trust.CodeBlocked):
            session.materialize("n2")
        with pytest.raises(trust.CodeBlocked):  # nor is a preview of the edit
            session.evaluate(session["n2"].record, ["n1"])
        session.update("n2", original)  # undo of the edit
        assert session.blocked_ids() == ("n2",)
        removed = session["n2"]
        session.remove("n2")
        session.add(removed.record, ["n1"], node_id="n2")  # undo of a delete
        with pytest.raises(trust.CodeBlocked):
            session.materialize("n2")
        session.clear()
        assert session._blocked == {}
    assert not marker.exists()


def test_block_drops_results_computed_before(tmp_path: pathlib.Path) -> None:
    with Session() as session:
        project.from_dict(session, _project(tmp_path / "m"))
        session.materialize("n3")
        session.block_code(["n2"])
        assert session.summary("n3") is None
        with pytest.raises(trust.CodeBlocked):
            session.materialize("n3")


def test_fingerprint_of_any_json_string() -> None:
    step = trust.CodeStep("1", "custom_code", "Custom code", None, "x = '\ud800'")
    assert len(trust.fingerprint([step])) == 64  # a lone surrogate from a JSON file


def test_printable_shows_invisible_characters() -> None:
    code = "ok = 1  # \u202e evil\u200b\rx\n\tdone"
    assert trust.printable(code) == "ok = 1  # \\u202e evil\\u200b\\u000dx\n\tdone"
    assert trust.printable("a\nb", keep_newlines=False) == "a\\u000ab"


def test_waiters_get_the_same_error_type() -> None:
    error = trust.CodeBlocked("x")
    assert isinstance(type(error)(*error.args), OpError)


def test_unblock_unknown_or_unblocked_ids_is_quiet() -> None:
    with Session() as session:
        src = session.add(sources.InlineData.record(data={"a": [1]}))
        session.block_code(["nope", src.id])  # a reader runs no user code, blocking is ok
        assert session.unblock_code(["nope"]) == ()
        assert session.unblock_code() == (src.id,)
        assert isinstance(session.materialize(src.id), pd.DataFrame)
