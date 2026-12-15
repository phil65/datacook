"""Steps from groups chosen in the Groups dock (Qt-free).

A group is the tuple of its key values in the group table (`engine.ops.groups.summarize`):
the key columns' values, then the time window's label if the groups have one. The steps:

- key columns only: `get_groups` (keep or drop the groups);
- a time window: `filter_between` on the time column with the window's range
  (`groups.window_bounds`); with key columns too, a `get_groups` step first. Keeping several
  windows keeps the range from the first to the last one (one range: windows in between
  are kept too); dropping windows is not offered (`filter_groups` can do it by condition).

Values become typed params through `ops.scalars.from_python`; a missing value or a type
without a typed form (e.g. `Decimal`) cannot be selected (`SelectionError`).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from datacook.engine.ops import groups, rows, scalars
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.ops import OpRecord


class SelectionError(ValueError):
    """The chosen groups cannot become a step (translated message)."""


@dataclass(frozen=True, slots=True)
class Step:
    record: OpRecord
    name: str | None = None


type Group = tuple[Any, ...]


def _typed(value: Any) -> tuple[scalars.Scalar, scalars.ValueType]:
    typed = scalars.from_python(value)
    if typed is None:
        raise SelectionError(
            str(
                _("A group with a missing or unusual key value cannot be chosen: {value!r}")
            ).format(value=value)
        )
    return typed


def label(keys: groups.GroupKeys, group: Group) -> str:
    """`a, 2024-03-01`: the key values of a group, short."""
    parts = []
    for value in group:
        typed = scalars.from_python(value)
        parts.append(scalars.display(*typed, width=24) if typed is not None else str(value))
    return ", ".join(parts)


def _column_keys(keys: groups.GroupKeys, chosen: Sequence[Group]) -> list[Group]:
    """The key columns' part of each group (without the window label), each once."""
    n = len(keys.by or ())
    return list(dict.fromkeys(group[:n] for group in chosen)) if n else []


def get_groups(by: Sequence[str], chosen: Sequence[Group], *, invert: bool = False) -> OpRecord:
    """A `get_groups` record of the groups' key values (one per key column)."""
    typed_keys = [[_typed(v) for v in group] for group in chosen]
    types: list[scalars.ValueType] = []
    for position in range(len(by)):
        found = {key[position][1] for key in typed_keys}
        if len(found) > 1:
            message = _("The values of {column!r} have different types: choose fewer groups.")
            raise SelectionError(str(message).format(column=by[position]))
        types.append(found.pop())
    return groups.GetGroups.record(
        by=list(by),
        keys=[[v for v, _t in key] for key in typed_keys],
        key_types=types if any(t != "value" for t in types) else None,
        invert=invert,
    )


def window_filter(keys: groups.GroupKeys, start: Any, end: Any) -> OpRecord:
    """`filter_between` of the time column from the window `start` to the window `end`."""
    assert keys.time_column is not None
    assert keys.freq is not None
    low, _high, inclusive = groups.window_bounds(start, keys.freq)
    _low, high, _inclusive = groups.window_bounds(end, keys.freq)
    left, left_type = _typed(low)
    right, right_type = _typed(high)
    if left_type != right_type:  # pragma: no cover - both are timestamps
        raise SelectionError(str(_("Cannot filter this time window.")))
    return rows.FilterBetween.record(
        column=keys.time_column,
        left=left,
        right=right,
        inclusive=inclusive,
        value_type=left_type,
    )


def keep(keys: groups.GroupKeys, chosen: Sequence[Group], *, invert: bool = False) -> list[Step]:
    """Steps (a chain) keeping the chosen groups, or dropping them (`invert`)."""
    if not chosen:
        raise SelectionError(str(_("Select one or more groups first.")))
    n = len(chosen)
    if invert:
        name = (
            str(_("Without {group}")).format(group=label(keys, chosen[0]))
            if n == 1
            else str(_("Without {n} groups")).format(n=n)
        )
    else:
        name = label(keys, chosen[0]) if n == 1 else str(_("{n} groups")).format(n=n)
    by = keys.by or []
    if keys.time_column is None:
        return [Step(get_groups(by, chosen, invert=invert), name)]
    if invert:
        raise SelectionError(
            str(_("Time windows cannot be dropped here: use Filter groups with a condition."))
        )
    labels = sorted(group[-1] for group in chosen)
    steps = []
    column_keys = _column_keys(keys, chosen)
    if column_keys:
        steps.append(Step(get_groups(by, column_keys)))
    steps.append(Step(window_filter(keys, labels[0], labels[-1]), name))
    return steps


def extract(keys: groups.GroupKeys, chosen: Sequence[Group]) -> list[list[Step]]:
    """One chain of steps per chosen group (each its own table)."""
    if not chosen:
        raise SelectionError(str(_("Select one or more groups first.")))
    return [keep(keys, [group]) for group in chosen]
