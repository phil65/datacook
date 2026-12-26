"""Params forms easy to fill in.

Row editor for aggregations, columns by kind, deferred plain-worded errors, conditional
fields, list heights.
"""

from typing import TYPE_CHECKING, Any

import pandas as pd
from prettyqt.custom_widgets import pydanticform
from prettyqt.custom_widgets.pydanticform import ModelListEditor
from prettyqt.qt import QtCore, QtGui, QtTest
import pytest

from datacook import i18n
from datacook.app.docks.params import ParamsPanel
from datacook.app.widgets.columnchooser import ColumnChooser, ColumnsChooser, form_factories
from datacook.app.widgets.paramsform import PRETTYQT_LABELS, ParamsForm
from datacook.app.widgets.valueeditors import FloatEditor
from datacook.engine.ops import (
    combine,
    estimators,
    groups,
    rows as row_ops,
    sources,
    timeseries,
    values,
)
from tests.app.conftest import drain


if TYPE_CHECKING:
    import pydantic

    from datacook.app.controllers import AppController
    from datacook.app.testing import FakeSession


FRAME = pd.DataFrame({
    "g": ["a", "b", "a"],
    "x": [1.0, 2.0, 3.0],
    "n": [1, 2, 3],
    "t": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
})


@pytest.fixture
def panel(app: AppController, qtbot) -> ParamsPanel:
    app.state.update_settings(preview_debounce_ms=0)
    widget = ParamsPanel(app)
    qtbot.addWidget(widget)
    return widget


def _root(app: AppController, fake: FakeSession) -> str:
    root = app.commands.add_node(sources.InlineData.record(data={"g": ["a"]}))
    fake.put(root, FRAME)
    drain(app)
    return root


# --- row editor --------------------------------------------------------------------------


def test_group_by_aggregations_are_rows(
    app: AppController, fake: FakeSession, panel: ParamsPanel
) -> None:
    root = _root(app, fake)
    app.preview.start_add(combine.GroupByAggregate.id, [root])
    form = panel.form
    assert form is not None
    rows = form.get_editor("aggregations")
    assert isinstance(rows, ModelListEditor)
    assert rows.row_count() == 1  # a first row, ready to fill in
    column = rows.cell(0, "column")
    assert isinstance(column, ColumnChooser)
    assert column.columns() == ["g", "x", "n", "t"]
    assert rows.cell(0, "func").get_value() == "sum"  # ty: ignore[missing-attribute]
    assert rows.cell(0, "func").count() == len(combine.AGG_FUNCTIONS)  # ty: ignore[missing-attribute]
    form.get_editor("by").set_value(["g"])  # ty: ignore[missing-attribute]
    column.set_value("x")
    name = rows.cell(0, "name")
    assert name.placeholderText() == "x_sum"  # ty: ignore[missing-attribute]
    rows.add_row()
    rows.cell(1, "column").set_value("n")  # ty: ignore[missing-attribute]
    rows.cell(1, "func").set_value("mean")  # ty: ignore[missing-attribute]
    rows.cell(1, "name").set_value("avg")  # ty: ignore[missing-attribute]
    expected = combine.GroupByAggregate.Params(
        by=["g"],
        aggregations=[
            combine.Aggregation(column="x"),
            combine.Aggregation(column="n", func="mean", name="avg"),
        ],
    )
    assert form.get_value() == expected
    assert panel.apply_button.isEnabled()
    rows.remove_row(0)
    assert rows.row_count() == 1
    rest = expected.aggregations[1:]
    assert form.get_value() == expected.model_copy(update={"aggregations": rest})
    node = panel.apply()
    assert node is not None
    # editing the step loads its rows
    app.preview.start_edit(node)
    assert panel.form is not None
    rows = panel.form.get_editor("aggregations")
    assert isinstance(rows, ModelListEditor)
    assert rows.get_value() == [{"column": "n", "func": "mean", "name": "avg"}]
    app.preview.cancel()


def test_row_errors_name_the_row(app: AppController, fake: FakeSession, panel: ParamsPanel) -> None:
    root = _root(app, fake)
    app.preview.start_add(combine.GroupByAggregate.id, [root])
    form = panel.form
    assert form is not None
    form.get_editor("by").set_value(["g"])  # ty: ignore[missing-attribute]
    rows = form.get_editor("aggregations")
    assert isinstance(rows, ModelListEditor)
    rows.cell(0, "column").set_value("x")  # ty: ignore[missing-attribute]
    rows.add_row()
    form.get_value()
    assert form.get_errors() == {"aggregations": "Row 2: Choose a column."}
    assert form.visible_errors() == {}  # a row just added is not an error to show yet
    assert not panel.apply_button.isEnabled()
    rows.cell(1, "func").set_value("mean")  # ty: ignore[missing-attribute]
    form.get_value()
    assert form.visible_errors() == {"aggregations": "Row 2: Choose a column."}
    rows.cell(1, "column").set_value("x")  # ty: ignore[missing-attribute]
    rows.cell(1, "func").set_value("sum")  # ty: ignore[missing-attribute]
    form.get_value()
    assert form.get_errors() == {
        "aggregations": "Two aggregations have the same result name: x_sum"
    }
    app.preview.cancel()
    # editing a step: a new empty row stays quiet too, until Apply
    node = app.commands.add_node(
        combine.GroupByAggregate.record(by=["g"], aggregations=[{"column": "x"}]), [root]
    )
    app.preview.start_edit(node)
    form = panel.form
    assert form is not None
    rows = form.get_editor("aggregations")
    assert isinstance(rows, ModelListEditor)
    rows.add_row()
    form.get_value()
    assert form.visible_errors() == {}
    assert panel.apply() is None
    assert form.visible_errors() == {"aggregations": "Row 2: Choose a column."}
    app.preview.cancel()


def test_row_editor_without_factories(qapp) -> None:
    form = ParamsForm(combine.GroupByAggregate.Params, debounce_ms=0)
    rows = form.get_editor("aggregations")
    assert isinstance(rows, ModelListEditor)
    rows.cell(0, "column").set_value("a")  # ty: ignore[missing-attribute]
    form.get_editor("by").set_value(["g"])  # ty: ignore[missing-attribute]
    assert form.get_value() == combine.GroupByAggregate.Params(
        by=["g"], aggregations=[combine.Aggregation(column="a")]
    )


# --- columns by kind ---------------------------------------------------------------------


def test_columns_the_op_cannot_use_are_disabled(
    app: AppController, fake: FakeSession, panel: ParamsPanel
) -> None:
    root = _root(app, fake)
    app.preview.start_add("cluster", [root])
    assert panel.form is not None
    chooser = panel.form.get_editor("columns")
    assert isinstance(chooser, ColumnsChooser)
    assert chooser.usable_columns() == ["x", "n"]
    texts = [chooser.item(i).text() for i in range(chooser.count())]  # ty: ignore[possibly-missing-attribute]
    assert texts == ["x", "n", "g", "t"]  # usable first, the others last
    item = chooser.item(2)
    assert item is not None
    assert not item.flags() & item.flags().ItemIsEnabled
    assert item.toolTip() == "Only number columns can be used here; this one holds text."
    app.preview.cancel()
    # a time column takes date / time columns
    app.preview.start_add("resample", [root])
    assert panel.form is not None
    time = panel.form.get_editor("time_column")
    assert isinstance(time, ColumnChooser)
    assert time.usable_columns() == ["t"]
    assert time.get_value() == "t"  # pre-filled with the input's time column
    app.preview.cancel()


def test_existing_value_of_another_kind_stays_removable(qapp) -> None:
    kinds = {"a": "number", "b": "text"}
    chooser = ColumnsChooser(["a", "b"], kinds=kinds, accepts=frozenset({"number"}))
    chooser.set_value(["b"])
    item = chooser.item(0)
    assert item is not None
    assert item.text() == "b"
    assert item.flags() & item.flags().ItemIsEnabled  # checked: can still be unchecked
    assert "holds text" in item.toolTip()


# --- errors ------------------------------------------------------------------------------


def test_new_step_holds_back_errors_until_touched_or_applied(
    app: AppController, fake: FakeSession, panel: ParamsPanel
) -> None:
    root = _root(app, fake)
    app.preview.start_add("cluster", [root])
    form = panel.form
    assert form is not None
    assert form.get_errors() == {"columns": "Choose at least one column."}
    assert form.visible_errors() == {}
    assert not panel.apply_button.isEnabled()
    assert panel.status_label.text() == "Still needed to apply: Columns"
    chooser = form.get_editor("columns")
    assert isinstance(chooser, ColumnsChooser)
    chooser.set_value(["x"])  # the user checks a column ...
    assert form.get_errors() == {}
    assert panel.apply_button.isEnabled()
    chooser.set_value([])  # ... and unchecks it: now the error shows
    assert form.visible_errors() == {"columns": "Choose at least one column."}
    app.preview.cancel()
    # Apply (Enter) on an untouched invalid form shows every error
    app.preview.start_add("rename_columns", [root])
    form = panel.form
    assert form is not None
    assert form.visible_errors() == {}
    assert panel.apply() is None
    assert form.visible_errors() == {"columns": "Fill in at least one row."}
    app.preview.cancel()


def test_editing_a_step_shows_errors_at_once(
    app: AppController, fake: FakeSession, panel: ParamsPanel
) -> None:
    root = _root(app, fake)
    node = app.commands.add_node(
        combine.GroupByAggregate.record(by=["g"], aggregations=[{"column": "x"}]), [root]
    )
    app.preview.start_edit(node)
    form = panel.form
    assert form is not None
    form.get_editor("by").set_value([])  # ty: ignore[missing-attribute]
    assert form.visible_errors() == {"by": "Choose at least one column."}
    app.preview.cancel()


# --- conditional fields ------------------------------------------------------------------


def test_algorithm_specific_fields_follow_the_algorithm(
    app: AppController, fake: FakeSession, panel: ParamsPanel
) -> None:
    root = _root(app, fake)
    app.preview.start_add("cluster", [root])
    form = panel.form
    assert form is not None
    assert form.is_field_shown("n_clusters")
    assert not form.is_field_shown("eps")
    assert not form.get_editor("eps").isVisibleTo(form)
    form.get_editor("algorithm").set_value("DBSCAN")  # ty: ignore[missing-attribute]
    assert form.is_field_shown("eps")
    assert form.get_editor("eps").isVisibleTo(form)
    assert not form.get_editor("n_clusters").isVisibleTo(form)
    assert form.is_field_shown("name")  # the label column is used by both
    app.preview.cancel()


# --- layout ------------------------------------------------------------------------------


def test_lists_grow_with_their_rows_up_to_a_limit(qapp) -> None:
    short = ColumnsChooser(["a", "b", "c"])
    longer = ColumnsChooser([f"c{i}" for i in range(pydanticform.LIST_MAX_ROWS)])
    many = ColumnsChooser([f"c{i}" for i in range(40)])
    assert short.height() < longer.height() == many.height()
    row = short.sizeHintForRow(0)
    assert short.height() >= 3 * row  # three rows without a scroll bar


def test_factories_pass_kinds(qapp) -> None:
    created: list = []
    factories = form_factories(
        lambda _i: ["a", "b"],
        created=created,
        kinds=lambda _i: {"a": "number", "b": "text"},
        accepts=lambda name: frozenset({"text"}) if name == "col" else None,
    )
    chooser = factories["column"]("col", None, {})  # ty: ignore[invalid-argument-type]
    assert isinstance(chooser, ColumnChooser)
    assert chooser.usable_columns() == ["b"]
    assert created == [chooser]


def test_column_map_refreshes_with_kinds(
    app: AppController, fake: FakeSession, panel: ParamsPanel
) -> None:
    root = app.commands.add_node(sources.InlineData.record(data={"g": ["a"]}))
    drain(app)
    app.preview.start_add("rename_columns", [root])
    assert panel.form is not None
    editor = panel.form.get_editor("columns")
    fake.put(root, FRAME)  # the input is computed: every column editor refreshes
    drain(app)
    assert editor.columns() == ["g", "x", "n", "t"]  # ty: ignore[missing-attribute]
    app.preview.cancel()


def test_hiding_an_invalid_field_resets_it(qapp) -> None:
    from datacook.engine.ops import default_ops

    op = default_ops().get("apply_model")
    form = ParamsForm(op.Params, debounce_ms=0, widget_factories=form_factories(lambda _i: []))
    form.get_editor("columns").set_value(["a"])  # ty: ignore[missing-attribute]
    form.get_editor("estimator").set_value("KMeans")  # ty: ignore[missing-attribute]
    form.get_editor("name").set_value("")  # ty: ignore[missing-attribute]
    assert "name" in form.get_errors()
    form.get_editor("estimator").set_value("StandardScaler")  # ty: ignore[missing-attribute]
    assert not form.is_field_shown("name")
    assert form.get_errors() == {}
    assert form.get_raw_value()["name"] == "cluster"


def test_row_cells_follow_the_input_columns(
    app: AppController, fake: FakeSession, panel: ParamsPanel
) -> None:
    """Column cells come from the "column" factory: refreshed with the input.

    A removed row's cells leave the refresh list.
    """
    root = app.commands.add_node(sources.InlineData.record(data={"g": ["a"]}))
    drain(app)
    app.preview.start_add(combine.GroupByAggregate.id, [root])
    assert panel.form is not None
    rows = panel.form.get_editor("aggregations")
    assert isinstance(rows, ModelListEditor)
    rows.add_row()
    rows.remove_row(0)
    drain(app)  # the removed row's widgets are deleted
    fake.put(root, FRAME)  # the input is computed: every column editor refreshes
    drain(app)
    cell = rows.cell(0, "column")
    assert isinstance(cell, ColumnChooser)
    assert cell.columns() == ["g", "x", "n", "t"]
    app.preview.cancel()


def test_prettyqt_texts_are_in_the_catalog(qapp) -> None:
    assert set(pydanticform.MESSAGES) <= set(PRETTYQT_LABELS)
    form = ParamsForm(combine.GroupByAggregate.Params, debounce_ms=0, translate=i18n.translate)
    i18n.set_language("de")
    try:
        form.retranslate()
        form.reveal_errors()
        assert form.get_errors() == {
            "by": "Mindestens eine Spalte wählen.",
            "aggregations": "Zeile 1: Eine Spalte wählen.",
        }
        bound = {"type": "greater_than_equal", "loc": ("x",), "msg": "", "input": 0}
        assert form.error_text(bound | {"ctx": {"ge": 1}}) == "1 oder mehr eingeben."  # ty: ignore[invalid-argument-type]
    finally:
        i18n.set_language(None)


def test_values_inside_a_column_map_get_their_own_error(qapp) -> None:
    from datacook.engine.ops import columns

    form = ParamsForm(columns.RenameColumns.Params, debounce_ms=0)
    spec = form._specs["columns"]
    inner = {"type": "string_too_short", "loc": ("columns", "a"), "msg": "", "input": ""}
    inner["ctx"] = {"min_length": 1}
    assert form.error_text(inner, spec) == "Enter a value."  # ty: ignore[invalid-argument-type]
    empty = {"type": "too_short", "loc": ("columns",), "msg": "", "input": {}}
    empty["ctx"] = {"min_length": 1}
    assert form.error_text(empty, spec) == "Fill in at least one row."  # ty: ignore[invalid-argument-type]


# --- values: number or text --------------------------------------------------------------


def _form(model: type[pydantic.BaseModel]) -> ParamsForm:
    return ParamsForm(model, debounce_ms=0, widget_factories=form_factories(lambda _i: []))


TEXTS = ["10115", "01067", "1.50", "true", "null", "NaN", "[1]", '"quoted"', "", " a", "a"]


@pytest.mark.parametrize("value", [*TEXTS, 10115, 1.0, 0.1, True])
@pytest.mark.parametrize(
    ("params", "field"),
    [
        (row_ops.FilterCompare.Params(column="plz", value="x"), "value"),
        (row_ops.FilterBetween.Params(column="plz", left="x", right="x"), "right"),
        (groups.FilterGroups.Params(by=["g"], func="max", column="plz", value="x"), "value"),
        (values.ReplaceValues.Params(to_replace=["y"], value="x"), "value"),
    ],
    ids=["compare", "between", "groups", "replace"],
)
def test_values_of_a_step_stay_text_or_number(qapp, params: Any, field: str, value: object) -> None:
    params = params.model_copy(update={field: value})
    form = _form(type(params))
    form.set_raw_value(params)
    result = form.get_value()
    assert result == params
    assert type(getattr(result, field)) is type(value)


def _type(form: ParamsForm, field: str, text: str) -> None:
    editor: Any = form.get_editor(field)
    getattr(editor, "editor", editor).lineedit.setText(text)


@pytest.mark.parametrize("dtype", ["str", "string[pyarrow]", "category"])
def test_what_is_typed_for_a_text_column_is_text(
    app: AppController, fake: FakeSession, panel: ParamsPanel, dtype: str
) -> None:
    root = app.commands.add_node(sources.InlineData.record(data={"g": ["a"]}))
    fake.put(root, pd.DataFrame({"plz": pd.Series(["10115", "01067"], dtype=dtype), "n": [1, 2]}))
    drain(app)
    app.preview.start_add(row_ops.FilterCompare.id, [root])
    form = panel.form
    assert form is not None
    _type(form, "value", "10115")
    form.get_editor("column").set_value("n")  # ty: ignore[missing-attribute]
    assert form.get_raw_value()["value"] == 10115
    form.get_editor("column").set_value("plz")  # ty: ignore[missing-attribute]
    assert form.get_raw_value()["value"] == "10115"
    for text, value in {'"10115"': "10115", "true": "true", "1.50": "1.50", "x": "x"}.items():
        _type(form, "value", text)
        assert form.get_raw_value()["value"] == value
    app.preview.cancel()

    app.preview.start_add(groups.FilterGroups.id, [root], prefill={"column": "plz"})
    form = panel.form
    assert form is not None
    _type(form, "value", "2")
    for func, value in {"nunique": 2, "max": "2"}.items():  # a count is a number
        form.get_editor("func").set_value(func)  # ty: ignore[missing-attribute]
        assert form.get_raw_value()["value"] == value
    app.preview.cancel()

    app.preview.start_add(values.ReplaceValues.id, [root], prefill={"value": "x"})
    form = panel.form
    assert form is not None
    _type(form, "value", "1")
    for names, value in ((None, 1), (["plz"], "1"), (["plz", "n"], 1)):
        form.set_raw_value({"columns": names})
        assert form.get_raw_value()["value"] == value
    app.preview.cancel()


def test_a_number_in_a_text_filter_is_text_once_it_is_typed_again(
    app: AppController, fake: FakeSession, panel: ParamsPanel
) -> None:
    root = app.commands.add_node(sources.InlineData.record(data={"g": ["a"]}))
    fake.put(root, pd.DataFrame({"plz": ["10115", "01067"]}))
    node = app.commands.add_node(row_ops.FilterCompare.record(column="plz", value=10115), [root])
    drain(app)
    app.preview.start_edit(node)
    form = panel.form
    assert form is not None
    assert form.get_raw_value()["value"] == 10115  # nothing changes just by opening it
    _type(form, "value", "1011")
    _type(form, "value", "10115")
    assert form.get_raw_value()["value"] == "10115"
    app.preview.cancel()


# --- decimal numbers ---------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.00003, 0.12345, 1 / 3, -1e-12, 1.5e300, 1234567.891, 0.0, 3.0])
def test_decimal_numbers_keep_every_digit(qapp, value: float) -> None:
    params = values.Clip.Params(columns=["x"], lower=value, upper=2e300)
    form = ParamsForm(
        values.Clip.Params, debounce_ms=0, widget_factories=form_factories(lambda _i: [])
    )
    form.set_raw_value(params)
    assert form.get_value() == params


def _number_editor(form: ParamsForm, field: str) -> FloatEditor:
    editor: Any = form.get_editor(field)
    if (inner := getattr(editor, "editor", None)) is not None:
        editor.checkbox.setChecked(True)
        editor = inner
    assert isinstance(editor, FloatEditor)
    return editor


def _type_number(editor: FloatEditor, text: str) -> tuple[str, float]:
    editor.selectAll()
    QtTest.QTest.keyClicks(editor, text)
    QtTest.QTest.keyClick(editor, QtCore.Qt.Key.Key_Return)
    return editor.text(), editor.value()


@pytest.mark.parametrize("language", ["de_DE", "en_US"])
def test_point_and_comma_are_the_decimal_separator(qtbot, language: str) -> None:
    form = ParamsForm(
        values.Clip.Params, debounce_ms=0, widget_factories=form_factories(lambda _i: [])
    )
    qtbot.addWidget(form)
    editor = _number_editor(form, "upper")
    locale = QtCore.QLocale(language)
    editor.setLocale(locale)
    point = locale.decimalPoint()
    for typed, value in {"0.5": 0.5, "0,5": 0.5, "1.234": 1.234, "1,234": 1.234}.items():
        assert _type_number(editor, typed) == (str(value).replace(".", point), value)
    assert _type_number(editor, "0.00003") == (f"0{point}00003", 0.00003)
    assert _type_number(editor, "2.5e-12") == (f"2{point}5e-12", 2.5e-12)
    assert _type_number(editor, "-2") == ("-2", -2.0)
    assert _type_number(editor, "1.2.3")[1] == 1.23  # the second point is not accepted
    editor.setSingleStep(0.1)
    editor.setValue(0.1)
    editor.stepBy(2)
    assert (editor.text(), editor.value()) == (f"0{point}3", 0.3)


def test_limits_of_decimal_numbers(qtbot) -> None:
    form = ParamsForm(
        timeseries.ToleranceBands.Params, widget_factories=form_factories(lambda _i: [])
    )
    qtbot.addWidget(form)
    editor = _number_editor(form, "pct")
    state = QtGui.QValidator.State
    texts = {"0.5": state.Acceptable, "1": state.Acceptable, "1.5": state.Invalid}
    texts |= {"": state.Intermediate, "1e": state.Intermediate, "x": state.Invalid}
    assert {text: editor.validate(text, 0)[0] for text in texts} == texts
    assert _type_number(editor, "")[1] == 0.1  # nothing typed: the number stays

    form = _form(estimators.Cluster.Params)
    qtbot.addWidget(form)
    editor = _number_editor(form, "eps")  # greater than 0
    assert _type_number(editor, "0.00001")[1] == 0.00001
    assert _type_number(editor, "0")[1] > 0
