"""Qt-free rules behind the params forms: our error texts (`app/errortext.py`), kinds."""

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
    assert errortext.widget_text(error, "columns") == "Choose at least one column."
    (error,) = _errors(columns.RenameColumns.Params, {"columns": {}})
    assert errortext.widget_text(error, "column_map") == "Fill in at least one row."
    missing = {"type": "string_type", "loc": ("column",), "msg": "x", "input": None}
    assert errortext.widget_text(missing, "column") == "Choose a column."
    assert errortext.widget_text(missing, None) is None  # prettyqt's "Enter a value."
    short = {"type": "too_short", "loc": ("c",), "msg": "x", "input": [], "ctx": {"min_length": 2}}
    assert errortext.widget_text(short, "columns") == "Choose at least 2 columns."
    bound = {"type": "greater_than_equal", "loc": ("c",), "msg": "x", "input": 0}
    assert errortext.widget_text(bound, "column") is None  # not about an empty value


def test_error_texts_are_translated() -> None:
    (error,) = _errors(estimators.Cluster.Params, {"columns": []})
    i18n.set_language("de")
    try:
        assert errortext.widget_text(error, "columns") == "Mindestens eine Spalte wählen."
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
