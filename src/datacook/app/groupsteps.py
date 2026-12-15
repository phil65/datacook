"""Steps from groups chosen in the Groups dock (Qt-free).

A group is the tuple of its key values in the group table (`engine.ops.groups.summarize`):
the key columns' values, then the time window's label if the groups have one. Every action
is one `get_groups` step with the dock's keys, which keeps (or drops) exactly the rows of the
chosen groups, also for time windows (see `GetGroups`).

Values become typed params through `ops.scalars.from_python`; a missing value or a type
without a typed form (e.g. `Decimal`) cannot be chosen (`SelectionError`).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from datacook.engine.ops import groups, scalars
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.ops import OpRecord


WINDOWS = (
    ("1min", N_("1 minute")),
    ("10min", N_("10 minutes")),
    ("1h", N_("1 hour")),
    ("1D", N_("1 day")),
    ("1W", N_("1 week (to Sunday)")),
    ("1MS", N_("Month")),
    ("1QS", N_("Quarter")),
    ("1YS", N_("Year")),
)
"""Time windows offered: pandas frequency, label (any pandas frequency can be typed)."""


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
        message = _("A group with a missing or unusual key value cannot be chosen: {value!r}")
        raise SelectionError(str(message).format(value=value))
    return typed


def label(group: Group) -> str:
    """`a, 2024-03-01`: the key values of a group, short."""
    parts = []
    for value in group:
        typed = scalars.from_python(value)
        parts.append(scalars.display(*typed, width=24) if typed is not None else str(value))
    return ", ".join(parts)


def get_groups(
    keys: groups.GroupKeys,
    chosen: Sequence[Group],
    *,
    invert: bool = False,
    drop_keys: bool = False,
) -> OpRecord:
    """A `get_groups` record of the chosen groups (one value per key)."""
    names = keys.key_columns()
    typed_keys = [[_typed(v) for v in group] for group in chosen]
    types: list[scalars.ValueType] = []
    for position, name in enumerate(names):
        found = {key[position][1] for key in typed_keys}
        if len(found) > 1:
            message = _("The values of {column!r} have different types: choose fewer groups.")
            raise SelectionError(str(message).format(column=name))
        types.append(found.pop())
    return groups.GetGroups.record(
        by=keys.by,
        time_column=keys.time_column,
        freq=keys.freq,
        keys=[[v for v, _t in key] for key in typed_keys],
        key_types=types if any(t != "value" for t in types) else None,
        invert=invert,
        drop_keys=drop_keys,
    )


def keep(
    keys: groups.GroupKeys,
    chosen: Sequence[Group],
    *,
    invert: bool = False,
    drop_keys: bool = False,
) -> Step:
    """The step keeping exactly the rows of the chosen groups, or dropping them (`invert`).

    `drop_keys`: without the key columns (a time column stays).
    """
    if not chosen:
        raise SelectionError(str(_("Select one or more groups first.")))
    n = len(chosen)
    if invert:
        name = (
            str(_("Without {group}")).format(group=label(chosen[0]))
            if n == 1
            else str(_("Without {n} groups")).format(n=n)
        )
    else:
        name = label(chosen[0]) if n == 1 else str(_("{n} groups")).format(n=n)
    return Step(get_groups(keys, chosen, invert=invert, drop_keys=drop_keys), name)


def extract(
    keys: groups.GroupKeys, chosen: Sequence[Group], *, drop_keys: bool = False
) -> list[Step]:
    """One step per chosen group (each its own table; `drop_keys`: without the key columns)."""
    if not chosen:
        raise SelectionError(str(_("Select one or more groups first.")))
    return [keep(keys, [group], drop_keys=drop_keys) for group in chosen]
