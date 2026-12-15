"""Groups dock (O4): group table of the current step, steps from selected groups."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from cutepandas.pandasmodels import DataFrameHolder
import numpy as np
import pandas as pd
from prettyqt.qt import QtCore
import pytest

from datacook.app import groupsteps
from datacook.app.docks.groups import GROUPS_SLOT, MARKS_SLOT, GroupsDock
from datacook.app.docks.recipes import RecipeController
from datacook.engine.ops import groups, rows, sources
from datacook.engine.ops.code import CustomCode
from datacook.engine.recipes import Recipe, RecipeLibrary, RecipeStep
from tests.app.conftest import check_invariant, drain


if TYPE_CHECKING:
    import pathlib

    from datacook.app.controllers import AppController
    from datacook.app.testing import FakeSession


FRAME = pd.DataFrame({
    "region": ["East", "West", "East", "North", "West", "East"],
    "t": pd.to_datetime([
        "2024-01-01 10:00",
        "2024-01-01 11:00",
        "2024-01-02 09:00",
        "2024-01-02 12:00",
        "2024-01-03 08:00",
        "2024-01-03 18:00",
    ]),
    "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
})


class FakeOps:
    def __init__(self) -> None:
        self.started: list[tuple[str, dict[str, Any]]] = []

    def start(self, op_id: str, prefill: dict[str, Any] | None = None) -> bool:
        self.started.append((op_id, dict(prefill or {})))
        return True


@pytest.fixture
def window(app: AppController, tmp_path: pathlib.Path) -> SimpleNamespace:
    recipes = RecipeController(app)
    recipes.library = RecipeLibrary(tmp_path / "recipes", app.session.registry)
    return SimpleNamespace(op_actions=FakeOps(), recipes=recipes)


@pytest.fixture
def dock(qtbot, app: AppController, window: SimpleNamespace) -> GroupsDock:
    widget = GroupsDock(app, window)  # ty: ignore[invalid-argument-type]
    qtbot.addWidget(widget)
    return widget


def _root(app: AppController, fake: FakeSession) -> str:
    root = app.commands.add_node(sources.InlineData.record(data={"region": ["East"]}))
    fake.put(root, FRAME)
    drain(app)
    app.state.current = root
    drain(app)
    return root


def _wait(qtbot, app: AppController, dock: GroupsDock) -> None:
    def done() -> bool:
        drain(app)
        return not app.jobs.is_running(GROUPS_SLOT) and dock.table is not None

    qtbot.waitUntil(done, timeout=3000)


def _cells(dock: GroupsDock, column: int) -> list[str]:
    model = dock.model
    return [model.index(r, column).data() for r in range(model.rowCount())]


def test_group_table_by_key_column(qtbot, app, fake, dock) -> None:
    _root(app, fake)
    assert "Choose key columns" in dock.status.text()
    assert dock.time_column() == "t"  # the step's time column: start / end / duration
    dock.set_options(by=["region"], time_column="t", stats_column="x")
    _wait(qtbot, app, dock)
    headers = [dock.model.headerData(i, 1) for i in range(dock.model.columnCount())]
    assert headers[:5] == ["region", "Rows", "Start", "End", "Duration"]
    assert "x: mean" in headers
    assert _cells(dock, 0) == ["East", "North", "West"]
    assert _cells(dock, 1) == ["3", "1", "2"]
    assert dock.status.text() == "3 groups · 6 rows"
    check_invariant(app)


def test_correlation_with_a_column(qtbot, app, fake, dock) -> None:
    _root(app, fake)
    assert not dock.corr_combo.isEnabled()  # no numeric statistics column yet
    dock.set_options(by=["region"], stats_column="region", corr_column="x")
    assert not dock.corr_combo.isEnabled()
    assert dock.corr_column() is None
    dock.set_options(by=["region"], stats_column="x", corr_column="x")
    assert dock.corr_combo.isEnabled()
    _wait(qtbot, app, dock)
    headers = [dock.model.headerData(i, 1) for i in range(dock.model.columnCount())]
    assert headers[-1] == "x: correlation with x"
    assert _cells(dock, len(headers) - 1)[0] == "1.0"  # East: x with itself
    assert _cells(dock, 0) == ["East", "North", "West"]


def test_time_windows(qtbot, app, fake, dock) -> None:
    root = _root(app, fake)
    dock.set_options(by=["region"], time_column="t", window="1D")
    _wait(qtbot, app, dock)
    assert dock.window_combo.currentText() == "1 day"
    assert dock.freq() == "1D"
    assert dock.table is not None
    assert _cells(dock, 0) == ["East", "East", "East", "North", "West", "West"]
    dock.select_rows([0, 5])  # East on Jan 1, West on Jan 3: exactly these two groups
    assert dock.drop_button.isEnabled()
    new = dock.keep()
    assert new is not None
    params = fake[new].record.params
    assert (params.by, params.time_column, params.freq) == (["region"], "t", "1D")
    assert params.keys == [["East", "2024-01-01 00:00:00"], ["West", "2024-01-03 00:00:00"]]
    assert fake[new].parents == (root,)
    rows_kept = groups.GetGroups.apply(params, FRAME)
    assert rows_kept["x"].tolist() == [1.0, 5.0]


def test_typed_window_waits_for_a_pause(qtbot, app, fake, dock) -> None:
    _root(app, fake)
    dock.set_options(time_column="t")
    calls: list[int] = []
    dock.refresh = lambda: calls.append(1)  # ty: ignore[invalid-assignment]
    dock.window_combo.lineEdit().textEdited.emit("2")
    dock.window_combo.lineEdit().textEdited.emit("2D")
    assert calls == []
    qtbot.waitUntil(lambda: calls == [1], timeout=2000)


def test_no_actions_on_an_outdated_table(qtbot, app, fake, dock) -> None:
    """While the groups of new keys / another step compute, the old ones cannot be used."""
    _root(app, fake)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    dock.select_rows([0])
    assert dock.keep_button.isEnabled()
    dock.set_options(by=["region"], stats_column="x")  # a new job; old table still shown
    assert app.jobs.is_running(GROUPS_SLOT)
    assert not dock.keep_button.isEnabled()
    assert not dock.filter_button.isEnabled()
    assert dock.selected() == []
    assert dock.keep() is None
    assert dock.extract() == []
    _wait(qtbot, app, dock)
    assert dock.is_current()
    assert len(fake) == 1  # nothing was added from the outdated table


def test_closed_dock_ignores_its_job(qtbot, app, fake, window) -> None:
    widget = GroupsDock(app, window)  # ty: ignore[invalid-argument-type]
    _root(app, fake)
    widget.set_options(by=["region"])
    assert app.jobs.is_running(GROUPS_SLOT)
    widget.deleteLater()
    qtbot.waitUntil(lambda: not app.jobs.is_running(GROUPS_SLOT), timeout=3000)
    drain(app)  # a result posted before the cancel is dropped, no deleted widget touched


def test_keep_drop_extract_are_undoable_steps(qtbot, app, fake, dock) -> None:
    root = _root(app, fake)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    dock.select_rows([0, 2])
    n_undo = app.commands.undo_stack.count()
    kept = dock.keep()
    assert kept is not None
    assert fake[kept].record.params.keys == [["East"], ["West"]]
    assert fake[kept].name == "2 groups"
    assert app.state.current == kept
    app.state.current = root
    drain(app)
    _wait(qtbot, app, dock)
    dock.select_rows([1])
    dropped = dock.keep(invert=True)
    assert dropped is not None
    assert fake[dropped].record.params.invert
    app.state.current = root
    drain(app)
    _wait(qtbot, app, dock)
    dock.select_rows([0, 1, 2])
    ends = dock.extract()
    assert [fake[e].name for e in ends] == ["East", "North", "West"]
    assert app.state.current == root  # stays: more groups to look at
    assert app.commands.undo_stack.count() == n_undo + 3
    app.commands.undo()
    assert all(e not in fake for e in ends)


def test_extract_without_keys(qtbot, app, fake, dock) -> None:
    root = _root(app, fake)
    dock.set_options(by=["region"], time_column="t", window="1D")
    _wait(qtbot, app, dock)
    dock.select_rows([0, 5])
    assert dock.extract_bare_button.isEnabled()
    ends = dock.extract(drop_keys=True)
    assert len(ends) == 2
    params = fake[ends[0]].record.params
    assert params.drop_keys
    assert groups.GetGroups.apply(params, FRAME).columns.tolist() == ["t", "x"]
    assert app.state.current == root
    dock.set_options(by=[], time_column="t", window="1D")  # no key column to drop
    _wait(qtbot, app, dock)
    dock.select_rows([0])
    assert dock.extract_button.isEnabled()
    assert not dock.extract_bare_button.isEnabled()
    assert dock.extract(drop_keys=True) == []


def test_sorted_table_selects_the_right_groups(qtbot, app, fake, dock) -> None:
    _root(app, fake)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    dock.view.sortByColumn(1, QtCore.Qt.SortOrder.AscendingOrder)
    drain(app)
    qtbot.waitUntil(lambda: _cells(dock, 0)[0] == "North", timeout=3000)
    dock.select_rows([0])
    assert dock.selected() == [("North",)]


def test_op_buttons_prefill_keys(qtbot, app, fake, dock, window) -> None:
    _root(app, fake)
    dock.set_options(by=["region"], stats_column="x")
    _wait(qtbot, app, dock)
    dock.filter_button.click()
    dock.transform_button.click()
    assert window.op_actions.started == [
        (
            "filter_groups",
            {"by": ["region"], "time_column": None, "freq": None, "func": "mean", "column": "x"},
        ),
        (
            "group_transform",
            {"by": ["region"], "time_column": None, "freq": None, "columns": ["x"]},
        ),
    ]


def test_condition_opens_the_expression_filter(qtbot, app, fake, dock, window) -> None:
    _root(app, fake)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    assert dock.condition_edit.isEnabled()
    assert dock.filter_by_condition("size > 1 and x_mean < 4")
    assert window.op_actions.started == [
        (
            "filter_groups_expr",
            {
                "by": ["region"],
                "time_column": None,
                "freq": None,
                "expr": "size > 1 and x_mean < 4",
            },
        )
    ]
    params = groups.FilterGroupsByExpression.Params(**window.op_actions.started[0][1])
    assert groups.FilterGroupsByExpression.apply(params, FRAME)["region"].tolist() == [
        "East", "West", "East", "West", "East"
    ]  # fmt: skip
    assert not dock.filter_by_condition("bogus > 1")
    assert "Unknown name 'bogus'" in dock.status.text()
    assert not dock.filter_by_condition("y_mean > 1")
    assert "No such column for y_mean" in dock.status.text()
    assert len(window.op_actions.started) == 1


def test_apply_recipe_per_group(qtbot, app, fake, dock) -> None:
    _root(app, fake)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    dock.select_rows([0, 2])
    recipe = Recipe(
        "first",
        (RecipeStep(rows.Head.record(n=1), name="first row"),),
        required_columns=("x",),
    )
    ends = dock.apply_recipe(recipe)  # columns known: nothing computed for the check
    assert ends is not None
    assert not app.jobs.is_running("recipe-check")
    assert [fake[e].name for e in ends] == ["first row", "first row"]
    assert {fake[fake[e].parents[0]].name for e in ends} == {"East", "West"}


def test_recipe_checks_come_before_extracting(qtbot, app, fake, dock, window) -> None:
    _root(app, fake)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    dock.select_rows([0, 2])
    n = len(fake)
    missing = Recipe("needs y", (RecipeStep(rows.Head.record(n=1)),), required_columns=("y",))
    assert dock.apply_recipe(missing) is None
    assert len(fake) == n
    code = Recipe("code", (RecipeStep(CustomCode.record(code="df = df.head(1)")),))
    window.recipes.ask_code_trust = lambda *_args: "cancel"
    assert dock.apply_recipe(code) is None
    assert len(fake) == n  # declined: no group was extracted


def test_invalid_keys_and_errors(qtbot, app, fake, dock) -> None:
    _root(app, fake)
    dock.set_options(by=["region"], window="sometimes")
    assert "Not a time window" in dock.status.text()
    assert dock.table is None
    dock.set_options(by=[], window="1D")  # a window needs a time column
    dock.time_combo.setCurrentIndex(0)
    assert "time column needs a time window" in dock.status.text()


# --- marks in the data view (cutepandas >= 0.8) ---------------------------------------------

marks_needed = pytest.mark.skipif(
    not hasattr(DataFrameHolder, "set_row_marks"), reason="cutepandas without row marks"
)


def _marked(qtbot, app: AppController, dock: GroupsDock) -> list[int]:
    def done() -> bool:
        drain(app)
        return not app.jobs.is_running(MARKS_SLOT) and dock.marks() is not None

    qtbot.waitUntil(done, timeout=3000)
    return np.flatnonzero(dock.marks()).tolist()


@marks_needed
def test_selected_groups_are_marked_in_the_data_view(qtbot, app, fake, dock) -> None:
    root = _root(app, fake)
    dock.set_options(by=["region"], time_column="t", window="1D")
    _wait(qtbot, app, dock)
    n_undo = app.commands.undo_stack.count()
    dock.select_rows([0, 5])  # East on Jan 1, West on Jan 3
    assert _marked(qtbot, app, dock) == [0, 4]
    keep = groups.GetGroups.apply(
        groupsteps.keep(dock.table_keys, dock.selected()).record.params, FRAME
    )
    assert FRAME.index.get_indexer(keep.index).tolist() == [0, 4]  # the rows Keep keeps
    assert app.commands.undo_stack.count() == n_undo  # display only: no step
    assert len(fake) == 1
    dock.view.clearSelection()
    assert dock.marks() is None  # at once
    dock.select_rows([0])
    assert _marked(qtbot, app, dock) == [0]
    dock.set_options(by=["region"])  # another table: selection and marks cleared
    assert dock.marks() is None
    _wait(qtbot, app, dock)
    dock.select_rows([0])
    assert _marked(qtbot, app, dock) == [0, 2, 5]
    other = app.commands.add_node(rows.Head.record(n=3), (root,))
    app.state.current = other  # another step: its frame has no marks
    drain(app)
    assert dock.marks() is None


@marks_needed
def test_data_view_scrolls_to_a_marked_row(qtbot, app, fake, dock) -> None:
    from datacook.app.docks.dataview import DataView

    view = DataView(app)
    view.resize(500, 300)
    qtbot.addWidget(view)
    view.show()
    root = app.commands.add_node(sources.InlineData.record(data={"region": ["East"]}))
    big = pd.DataFrame({"region": ["East"] * 500 + ["West"] * 3, "x": range(503)})
    fake.put(root, big)
    drain(app)
    app.state.current = root
    drain(app)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    table = view.page.viewer.table_data
    assert table.rowAt(0) == 0
    dock.select_rows([1])  # West: the last rows
    assert _marked(qtbot, app, dock) == [500, 501, 502]

    def shown() -> bool:  # row 500 in the viewport (the end of the table: not at the top)
        return table.rowAt(0) <= 500 <= table.rowAt(table.viewport().height() - 1)

    qtbot.waitUntil(shown, timeout=2000)
    model = view.page.model
    color = model.data(model.index(500, 0), QtCore.Qt.ItemDataRole.BackgroundRole)
    assert color == model.mark_color
    assert model.data(model.index(499, 0), QtCore.Qt.ItemDataRole.BackgroundRole) is None


@marks_needed
def test_marks_go_with_the_table(qtbot, app, fake, dock) -> None:
    """A table reset (no keys, another step) clears marks; the same group marks again."""
    root = _root(app, fake)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    dock.select_rows([0])
    assert _marked(qtbot, app, dock) == [0, 2, 5]
    dock.set_options(by=[])  # no keys: no table, selection reset without selectionChanged
    assert dock.marks() is None
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    dock.select_rows([0])
    assert _marked(qtbot, app, dock) == [0, 2, 5]
    other = app.commands.add_node(rows.Head.record(n=3), (root,))
    app.state.current = other  # not computed: no frame, no table
    drain(app)
    app.state.current = root  # back: the same group marks again
    drain(app)
    _wait(qtbot, app, dock)
    dock.select_rows([0])
    assert _marked(qtbot, app, dock) == [0, 2, 5]


@marks_needed
def test_marks_job_does_not_hold_the_frame(qtbot, app, fake, dock, monkeypatch) -> None:
    """Its done callback keeps no frame (freed on the release thread, not the GUI thread)."""
    _root(app, fake)
    dock.set_options(by=["region"])
    _wait(qtbot, app, dock)
    callbacks: list[Any] = []
    submit = app.jobs.submit_view

    def spy(slot: str, fn: Any, *args: Any, on_done: Any) -> Any:
        if slot == MARKS_SLOT:
            callbacks.append(on_done)
        return submit(slot, fn, *args, on_done=on_done)

    monkeypatch.setattr(app.jobs, "submit_view", spy)
    dock.select_rows([0])
    assert _marked(qtbot, app, dock) == [0, 2, 5]
    assert callbacks
    held = [*callbacks[0].args, *callbacks[0].keywords.values()]
    assert not any(isinstance(value, pd.DataFrame) for value in held)
