"""Data view cell menu: quick filters / edits from a cell's value, per column dtype."""

import datetime as dt
from typing import TYPE_CHECKING

import pandas as pd
from prettyqt.qt import QtCore, QtGui
import pyarrow as pa
import pytest

from datacook import i18n
from datacook.app.cellactions import CellInfo, cell_actions
from datacook.app.mainwindow import MainWindow
from datacook.app.slots import SlotState
from datacook.app.state import SortSpec
from datacook.engine.ops import categorical, missing, rows, sources, strings, values
from tests.app.conftest import check_invariant, drain


if TYPE_CHECKING:
    from collections.abc import Iterator

    from prettyqt.qt import QtWidgets

    from datacook.app.controllers import AppController
    from datacook.app.docks.dataview import DataView
    from datacook.app.testing import FakeSession


def _table() -> pd.DataFrame:
    return pd.DataFrame({
        "price": pd.Series([12.5, None, 3.0, 7.25], dtype="float64[pyarrow]"),
        "region": pd.Series(["East", "West", "East", None], dtype=pd.ArrowDtype(pa.string())),
        "ts": pd.Series(
            pd.to_datetime(["2024-03-01 10:00", "2024-03-01 18:30", "2024-03-02 09:00", None]),
            dtype=pd.ArrowDtype(pa.timestamp("us")),
        ),
        "kind": pd.Series(["a", "b", "a", "b"], dtype="category"),
        "day": pd.Series(
            [dt.date(2024, 3, 1), dt.date(2024, 3, 2), None, dt.date(2024, 3, 4)],
            dtype=pd.ArrowDtype(pa.date32()),
        ),
        "ok": pd.Series([True, False, None, True], dtype="bool[pyarrow]"),
        "count": pd.Series([1, 2, 3, 4], dtype="int64[pyarrow]"),
    })


@pytest.fixture
def window(app: AppController, qtbot) -> Iterator[MainWindow]:
    win = MainWindow(
        app,
        modules=(
            "datacook.app.docks.dataview",
            "datacook.app.docks.params",
            "datacook.app.actions",
        ),
    )
    qtbot.addWidget(win)
    win.resize(1000, 700)
    yield win
    win.close()
    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    i18n.set_language(None)


@pytest.fixture
def view(window: MainWindow) -> DataView:
    return window.widgets["dataview"]


@pytest.fixture
def step(app: AppController, fake: FakeSession) -> str:
    """A step showing `_table()` (current, computed)."""
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}), name="data")
    fake.put(root, _table())
    drain(app)
    app.state.current = root
    assert app.nodes.slot.state == SlotState.READY
    return root


def _col(view: DataView, name: str) -> int:
    position = view.page.column_position(name)
    assert position is not None
    return position


def _entries(menu: QtWidgets.QMenu) -> dict[str, QtGui.QAction]:
    """Actions by object name without the "" prefix."""
    return {a.objectName().removeprefix("cell-"): a for a in menu.actions() if a.objectName()}


def _menu(view: DataView, row: int, column: str) -> dict[str, QtGui.QAction]:
    menu = view.cell_menu(row, _col(view, column))
    assert menu is not None
    return _entries(menu)


def _select(view: DataView, cells: list[tuple[int, int]]) -> None:
    table = view.viewer.table_data
    selection = table.selectionModel()
    model = table.model()
    selection.clearSelection()
    flag = QtCore.QItemSelectionModel.SelectionFlag.Select
    for row, column in cells:
        selection.select(model.index(row, column), flag)


def _added(app: AppController, parent: str) -> tuple[str, object]:
    drain(app)
    new = app.state.current
    assert new is not None
    assert new != parent
    node = app.session.get(new)
    assert node.parents == (parent,)
    return node.name, node.record


@pytest.mark.usefixtures("step")
def test_menu_entries_per_dtype(view: DataView) -> None:
    number = _menu(view, 0, "price")
    for key in ("keep-value", "remove-value", "min", "max", "gt", "lt", "replace", "fill-missing"):
        assert key in number, key
    assert "contains" not in number
    assert "rename-category" not in number
    assert "transform" not in number
    assert {"copy"} <= set(number)
    text = _menu(view, 0, "region")
    assert {"contains", "startswith", "replace", "keep-value"} <= set(text)
    assert "min" not in text
    stamp = _menu(view, 0, "ts")
    assert {"min", "max", "same-day", "from-day", "until-day"} <= set(stamp)
    assert "gt" not in stamp  # only >= / <= beside the day entries
    assert "fill-missing" not in stamp  # no typed value for "Fill missing values"
    category = _menu(view, 0, "kind")
    assert category["keep-value"].text() == "Keep rows with this category"
    assert "rename-category" in category
    assert "replace" not in category
    assert "fill-missing" in category  # pandas categorical: not known without a scan
    day = _menu(view, 0, "day")
    assert {"min", "max", "keep-value"} <= set(day)
    assert "same-day" not in day
    count = _menu(view, 0, "count")
    assert "fill-missing" not in count  # Arrow keeps the null count: none missing
    assert {"min", "max", "gt", "lt", "replace"} <= set(count)
    boolean = _menu(view, 0, "ok")
    assert {"keep-value", "remove-value"} <= set(boolean)
    assert "min" not in boolean


def _keys(menu: dict[str, QtGui.QAction]) -> set[str]:
    return set(menu)


@pytest.mark.usefixtures("step")
def test_transform_submenu_and_copy(view: DataView) -> None:
    menu = view.cell_menu(0, _col(view, "price"))
    assert menu is not None
    sub = next(a.menu() for a in menu.actions() if a.menu() is not None)
    assert sub.title() == "Transform 'price'"
    copy = _entries(menu)["copy"]
    copy.trigger()
    assert QtGui.QGuiApplication.clipboard().text() == "12.5"
    missing_menu = _entries(view.cell_menu(1, _col(view, "price")))
    assert not missing_menu["copy"].isEnabled()


def test_filter_step_with_name(view: DataView, app: AppController, step: str) -> None:
    _menu(view, 0, "price")["min"].trigger()
    name, record = _added(app, step)
    assert name == "price ≥ 12.5"
    assert record == rows.FilterCompare.record(column="price", comparison=">=", value=12.5)
    check_invariant(app)
    app.commands.undo()  # one undo step
    drain(app)
    assert app.state.current == step
    assert len(app.session.nodes()) == 1


def test_value_filter_and_day_filter(view: DataView, app: AppController, step: str) -> None:
    _menu(view, 0, "region")["remove-value"].trigger()
    name, record = _added(app, step)
    assert name == "region ≠ East"
    assert record == rows.FilterIsIn.record(column="region", values=["East"], invert=True)
    app.state.current = step
    drain(app)
    _menu(view, 1, "ts")["same-day"].trigger()
    name, record = _added(app, step)
    assert name == "ts on 2024-03-01"
    assert record == rows.FilterBetween.record(
        column="ts",
        left="2024-03-01 00:00:00",
        right="2024-03-02 00:00:00",
        inclusive="left",
        value_type="timestamp",
    )


def test_missing_cell(view: DataView, app: AppController, step: str) -> None:
    menu = _menu(view, 1, "price")
    assert _keys(menu) >= {"keep-missing", "remove-missing", "copy"}
    assert "keep-value" not in menu
    menu["remove-missing"].trigger()
    name, record = _added(app, step)
    assert name == "price is not missing"
    assert record == missing.DropMissing.record(subset=["price"])


def test_fill_missing_with_the_value(view: DataView, app: AppController, step: str) -> None:
    _menu(view, 2, "price")["fill-missing"].trigger()
    name, record = _added(app, step)
    assert name == "price: missing → 3.0"
    assert record == missing.FillMissing.record(value={"price": 3.0})


def test_selected_cells_of_one_column(view: DataView, app: AppController, step: str) -> None:
    price = _col(view, "price")
    _select(view, [(0, price), (1, price), (2, price)])  # 12.5, missing, 3.0
    menu = _menu(view, 0, "price")
    assert menu["keep-values"].text() == "Keep rows with these 2 values"
    assert "keep-value" not in menu
    assert "copy-selection" in menu
    assert menu["between"].text() == "Keep rows where price is between 3.0 and 12.5"
    menu["between"].trigger()
    name, record = _added(app, step)
    assert name == "3.0 ≤ price ≤ 12.5"
    assert record == rows.FilterBetween.record(column="price", left=3.0, right=12.5)
    # a click outside the selection: only that cell
    app.state.current = step
    drain(app)
    _select(view, [(0, price), (2, price)])
    assert "keep-value" in _menu(view, 3, "price")


def test_sorted_display_reads_the_shown_row(
    qtbot, view: DataView, app: AppController, step: str
) -> None:
    app.state.sort = SortSpec("price")  # 3.0, 7.25, 12.5, missing
    qtbot.waitUntil(lambda: view.page.model.row_order is not None, timeout=2000)
    _menu(view, 0, "price")["keep-value"].trigger()
    _name, record = _added(app, step)
    assert record == rows.FilterIsIn.record(column="price", values=[3.0])


def test_form_entries_start_the_op_prefilled(view: DataView, app: AppController, step: str) -> None:
    _menu(view, 0, "region")["contains"].trigger()
    spec = app.state.preview
    assert spec is not None
    assert spec.op_id == strings.FilterText.id
    assert spec.inputs == (step,)
    assert dict(spec.prefill or {}) == {
        "column": "region",
        "mode": "contains",
        "pat": "East",
        "regex": False,
    }
    app.preview.cancel()
    _menu(view, 0, "kind")["rename-category"].trigger()
    spec = app.state.preview
    assert spec is not None
    assert spec.op_id == categorical.RenameCategories.id
    assert dict(spec.prefill or {}) == {"column": "kind", "new_categories": {"a": "a"}}
    app.preview.cancel()
    _menu(view, 2, "price")["replace"].trigger()
    spec = app.state.preview
    assert spec is not None
    assert spec.op_id == values.ReplaceValues.id


def test_preview_and_odd_columns_offer_copy_only(
    view: DataView, app: AppController, fake: FakeSession, step: str
) -> None:
    app.preview.start_add(rows.Head.id, [step], params=rows.Head.Params(n=2))
    fake.complete(fake.pending_previews()[0], _table().head(2))
    drain(app)
    app.state.display = "preview"
    assert view.page.key == "preview"
    assert _keys(_entries(view.cell_menu(0, 0))) == {"copy"}
    app.preview.cancel()
    app.state.display = "node"
    # a column name that is no string (header=None) cannot be named in a step
    other = app.commands.add_node(rows.Head.record(n=2), [step])
    fake.put(other, pd.DataFrame({0: [1, 2], 1: ["a", "b"]}))
    drain(app)
    app.state.current = other
    assert _keys(_entries(view.cell_menu(0, 0))) == {"copy"}


def test_cell_actions_without_typed_value() -> None:
    from decimal import Decimal

    assert cell_actions(CellInfo("d", "number", Decimal("1.5"))) == []
    actions = cell_actions(CellInfo("x", "number", 2, missing_count=0))
    assert all(a is None or a.key != "fill-missing" for a in actions)


def test_german_texts(view: DataView, app: AppController, step: str) -> None:
    i18n.set_language("de")
    try:
        menu = _menu(view, 0, "price")
        assert menu["keep-value"].text() != "Keep rows with this value"
    finally:
        i18n.set_language(None)


def test_category_values_only_compare_for_equality() -> None:
    stamp = pd.Timestamp("2024-03-01 10:00")
    keys = {a.key for a in cell_actions(CellInfo("c", "category", stamp)) if a is not None}
    assert {"keep-value", "remove-value"} <= keys
    assert not keys & {"min", "max", "same-day", "from-day", "until-day"}
    keys = {a.key for a in cell_actions(CellInfo("c", "category", dt.time(8))) if a is not None}
    assert "min" not in keys


def test_nan_in_an_arrow_column_is_no_missing_value() -> None:
    nan = float("nan")
    assert cell_actions(CellInfo("x", "number", nan, missing=False)) == []  # Copy only
    keys = {a.key for a in cell_actions(CellInfo("x", "number", nan)) if a is not None}
    assert keys == {"keep-missing", "remove-missing"}  # NumPy column: NaN is missing


def test_ampersands_and_a_changed_selection(
    view: DataView, app: AppController, fake: FakeSession, step: str
) -> None:
    other = app.commands.add_node(rows.Head.record(n=2), [step])
    fake.put(other, pd.DataFrame({"R&D": pd.Series([1, 2], dtype="int64[pyarrow]")}))
    drain(app)
    app.state.current = other
    menu = _menu(view, 0, "R&D")
    assert menu["min"].text() == "Keep rows where R&&D ≥ 1 (as minimum)"  # shown as "R&D"
    app.state.current = step  # changed while the menu was open (e.g. by an agent)
    drain(app)
    menu["min"].trigger()
    drain(app)
    assert app.state.current == step
    assert len(app.session.nodes()) == 2  # nothing added
