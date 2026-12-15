"""Qt-free rules behind the params forms: error texts (`app/errortext.py`), column kinds."""

import pydantic
import pytest

from datacook import i18n
from datacook.app import errortext
from datacook.engine.ops import base, columns, combine, default_ops, estimators, timeseries


def _errors(model: type[pydantic.BaseModel], data: dict) -> list:
    with pytest.raises(pydantic.ValidationError) as info:
        model.model_validate(data)
    return info.value.errors(include_url=False)


def test_empty_values_are_worded_for_the_editor() -> None:
    (error,) = _errors(estimators.Cluster.Params, {"columns": []})
    assert errortext.error_text(error, "columns") == "Choose at least one column."
    (error,) = _errors(columns.RenameColumns.Params, {"columns": {}})
    assert errortext.error_text(error, "column_map") == "Fill in at least one row."
    missing = {"type": "string_type", "loc": ("column",), "msg": "x", "input": None}
    assert errortext.error_text(missing, "column") == "Choose a column."
    assert errortext.error_text(missing) == "Enter a value."
    (error,) = _errors(combine.GroupByAggregate.Params, {"by": ["a"], "aggregations": []})
    assert errortext.error_text(error, "model_list") == "Add at least one row."


def test_types_bounds_and_validators_get_plain_texts() -> None:
    errors = _errors(estimators.Cluster.Params, {"columns": ["a"], "n_clusters": 0, "eps": "x"})
    texts = {e["loc"][0]: errortext.error_text(e) for e in errors}
    assert texts == {"n_clusters": "Enter 1 or more.", "eps": "Enter a number."}
    (error,) = _errors(estimators.Cluster.Params, {"columns": ["a"], "algorithm": "nope"})
    assert errortext.error_text(error) == "Choose one of the offered values."
    data = {"by": ["g"], "aggregations": [{"column": "a"}, {"column": "a"}]}
    (error,) = _errors(combine.GroupByAggregate.Params, data)
    assert errortext.error_text(error) == "Two aggregations have the same result name: a_sum"
    unknown = {"type": "some_new_type", "loc": (), "msg": "Original text", "input": 1}
    assert errortext.error_text(unknown) == "Original text"
    assert errortext.row_text(1, "Choose a column.") == "Row 2: Choose a column."


def test_error_texts_are_translated() -> None:
    (error,) = _errors(estimators.Cluster.Params, {"columns": []})
    i18n.set_language("de")
    try:
        assert errortext.error_text(error, "columns") == "Mindestens eine Spalte wählen."
    finally:
        i18n.set_language(None)


def test_field_kinds_follow_the_op_metadata() -> None:
    assert base.field_kinds(estimators.Cluster, "columns") == {"number"}
    assert base.field_kinds(estimators.Cluster, "algorithm") is None
    assert base.field_kinds(timeseries.Resample, "time_column") == {"datetime"}
    assert base.field_kinds(timeseries.Resample, "by") is None  # group keys: any kind
    assert base.field_kinds(combine.GroupByAggregate, "by") is None
    registry = default_ops()
    assert base.field_kinds(registry.get("str_case"), "columns") == {"text"}  # accessor
    rolling = registry.get("rolling")
    assert base.field_kinds(rolling, "columns") == {"number"}
    assert base.field_kinds(rolling, "time_column") == {"datetime"}


def test_column_target_uses_the_field_kinds() -> None:
    for op in default_ops():
        target = base.column_target(op)
        if target is not None:
            assert target.kinds == base.field_kinds(op, target.field), op.id


def test_none_required_is_not_an_empty_value() -> None:
    error = {"type": "none_required", "loc": ("n",), "msg": "Input should be None", "input": "a"}
    assert not errortext.is_empty(error)


def test_op_kinds_apply_to_a_single_column_param() -> None:
    """An op with column kinds has at most one non-time column param on input 0.

    `field_kinds` gives `Op.column_kinds` to each of them: a second one (a group key)
    would be restricted too.
    """
    for op in default_ops():
        if op.column_kinds is None and getattr(op, "accessor", None) is None:
            continue
        restricted = []
        for name, info in op.Params.model_fields.items():
            extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
            if extra.get("role") != "time" and base.field_kinds(op, name) is not None:
                restricted.append(name)
        assert len(restricted) <= 1, (op.id, restricted)
