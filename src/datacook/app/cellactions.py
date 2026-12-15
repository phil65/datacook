"""Quick actions of a data cell (the data view's cell menu), Qt-free.

`cell_actions(cell)` lists what a right click on a cell of the current step offers, by the
column's kind and the cell's value: keep / remove rows with this value (or with the
selected values), compare with it (as minimum / maximum, `>`, `<`, between the selection's
smallest and largest value), days of a timestamp, rows where the column is missing, fill
missing values with it; text: contains / starts with, replace; categories: rename. Each
action is a new step after the current one: either a record added directly (one undo step,
with a readable step name) or an op started in the params form with values filled in
(`OpActions.start`). The data view (`docks/dataview.py`) reads the cells and builds the menu.

Values come from the frame as pandas / Python scalars and go into the params as typed
values (`engine.ops.scalars`): never as text formatted into code.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from datacook.engine import frames
from datacook.engine.ops import categorical, missing, rows, scalars, strings, values
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from datacook.engine.frames import DtypeKind
    from datacook.engine.ops import OpRecord
    from datacook.engine.ops.scalars import Scalar, ValueType


MAX_VALUES = 50
"""Distinct selected values the selection entries take at most (more: the clicked one)."""
NAME_VALUES = 3
"""Values listed in the name of such a step (then "…")."""
COMPARED_KINDS: frozenset[str] = frozenset({"number", "datetime", "timedelta"})
"""Column kinds offering comparisons (`≥`, `≤`, ...); time-of-day values too."""


@dataclass(frozen=True, slots=True)
class CellInfo:
    """What the menu needs to know about the clicked cell (and the selection)."""

    column: str
    kind: DtypeKind
    value: Any
    """The clicked cell's value (pandas / Python scalar; missing: NA / NaN / NaT)."""
    selected: Sequence[Any] = ()
    """Values of the selected cells in the same column (empty: only the clicked one)."""
    missing_count: int | None = None
    """Missing values in the column (None: not known without a scan)."""
    missing: bool | None = None
    """The clicked cell is missing (None: `frames.is_missing(value)`)."""


@dataclass(frozen=True, slots=True)
class CellAction:
    """One menu entry: a step added directly (`record`) or an op started in the form."""

    key: str
    """Object name of the action (`cell-<key>`)."""
    text: str
    icon: str
    record: OpRecord | None = None
    name: str = ""
    """Name of the added step."""
    op_id: str | None = None
    prefill: Mapping[str, Any] = field(default_factory=dict)


type Entry = CellAction | None
"""An action, or None for a separator."""


def cell_actions(cell: CellInfo) -> list[Entry]:
    """The step actions for a cell (separators between groups, none at the ends)."""
    missing_ = frames.is_missing(cell.value) if cell.missing is None else cell.missing
    if missing_:
        groups = [_missing_actions(cell)]
    else:
        typed = scalars.from_python(cell.value)
        if typed is None:
            return []  # e.g. a Decimal or a list: no typed value for the params
        chosen = _selection(cell, typed)
        groups = [
            _equal_actions(cell, chosen),
            _compare_actions(cell, typed, chosen),
            _day_actions(cell),
            _text_actions(cell, typed),
            _fill_actions(cell, typed),
        ]
    entries: list[Entry] = []
    for group in groups:
        if group:
            if entries:
                entries.append(None)
            entries.extend(group)
    return entries


def _selection(cell: CellInfo, typed: tuple[Scalar, ValueType]) -> list[tuple[Scalar, ValueType]]:
    """Distinct typed values of the selection (missing ones left out), else the clicked one."""
    found: dict[tuple[Any, ValueType], tuple[Scalar, ValueType]] = {}
    for raw in cell.selected:
        if frames.is_missing(raw) or (item := scalars.from_python(raw)) is None:
            continue
        found.setdefault((_key(item[0]), item[1]), item)
    if not 2 <= len(found) <= MAX_VALUES or len({t for _v, t in found.values()}) > 1:  # noqa: PLR2004
        return [typed]
    return list(found.values())


def _key(value: Scalar) -> Any:
    """Dictionary key of a value: 1, 1.0 and True stay apart."""
    return (type(value), value)


def _missing_actions(cell: CellInfo) -> list[Entry]:
    column = cell.column
    return [
        CellAction(
            "keep-missing",
            str(_("Keep rows where {column} is missing")).format(column=column),
            "mdi.filter-outline",
            missing.FilterMissing.record(columns=[column]),
            str(_("{column} is missing")).format(column=column),
        ),
        CellAction(
            "remove-missing",
            str(_("Remove rows where {column} is missing")).format(column=column),
            "mdi.filter-remove-outline",
            missing.DropMissing.record(subset=[column]),
            str(_("{column} is not missing")).format(column=column),
        ),
    ]


def _values_text(chosen: Sequence[tuple[Scalar, ValueType]]) -> str:
    shown = [scalars.display(v, t, 20) for v, t in chosen[:NAME_VALUES]]
    return ", ".join(shown) + (", …" if len(chosen) > NAME_VALUES else "")


def _equal_actions(cell: CellInfo, chosen: list[tuple[Scalar, ValueType]]) -> list[Entry]:
    column = cell.column
    value_type = chosen[0][1]
    values_ = [v for v, _t in chosen]
    keep = rows.FilterIsIn.record(column=column, values=values_, value_type=value_type)
    remove = rows.FilterIsIn.record(
        column=column, values=values_, value_type=value_type, invert=True
    )
    if len(chosen) > 1:
        n = len(chosen)
        listed = _values_text(chosen)
        return [
            CellAction(
                "keep-values",
                str(_("Keep rows with these {n} values")).format(n=n),
                "mdi.filter-outline",
                keep,
                str(_("{column} is one of {values}")).format(column=column, values=listed),
            ),
            CellAction(
                "remove-values",
                str(_("Remove rows with these {n} values")).format(n=n),
                "mdi.filter-remove-outline",
                remove,
                str(_("{column} is none of {values}")).format(column=column, values=listed),
            ),
        ]
    shown = scalars.display(*chosen[0])
    category = cell.kind == "category"
    return [
        CellAction(
            "keep-value",
            str(_("Keep rows with this category") if category else _("Keep rows with this value")),
            "mdi.filter-outline",
            keep,
            f"{column} = {shown}",
        ),
        CellAction(
            "remove-value",
            str(
                _("Remove rows with this category")
                if category
                else _("Remove rows with this value")
            ),
            "mdi.filter-remove-outline",
            remove,
            f"{column} ≠ {shown}",
        ),
    ]


def _compared(cell: CellInfo, typed: tuple[Scalar, ValueType]) -> bool:
    value, value_type = typed
    if not scalars.is_ordered(value, value_type):
        return False
    if cell.kind == "category":  # unordered categories compare only for equality
        return False
    return cell.kind in COMPARED_KINDS or value_type == "time"


_COMPARE_ENTRIES: tuple[tuple[rows.Comparison, str, str], ...] = (
    (">=", "min", "mdi.greater-than-or-equal"),
    ("<=", "max", "mdi.less-than-or-equal"),
    (">", "gt", "mdi.greater-than"),
    ("<", "lt", "mdi.less-than"),
)


def _compare_actions(
    cell: CellInfo, typed: tuple[Scalar, ValueType], chosen: list[tuple[Scalar, ValueType]]
) -> list[Entry]:
    if not _compared(cell, typed):
        return []
    column = cell.column
    if len(chosen) > 1:
        if not all(_compared(cell, item) for item in chosen):
            return []
        value_type = chosen[0][1]
        ordered = sorted(chosen, key=lambda item: scalars.sort_key(*item))
        (low, _t), (high, _t2) = ordered[0], ordered[-1]
        low_text, high_text = scalars.display(low, value_type), scalars.display(high, value_type)
        return [
            CellAction(
                "between",
                str(_("Keep rows where {column} is between {low} and {high}")).format(
                    column=column, low=low_text, high=high_text
                ),
                "mdi.arrow-expand-horizontal",
                rows.FilterBetween.record(
                    column=column, left=low, right=high, value_type=value_type
                ),
                f"{low_text} ≤ {column} ≤ {high_text}",
            )
        ]
    value, value_type = typed
    shown = scalars.display(value, value_type)
    texts = {
        ">=": _("Keep rows where {column} ≥ {value} (as minimum)"),
        "<=": _("Keep rows where {column} ≤ {value} (as maximum)"),
        ">": _("Keep rows where {column} > {value}"),
        "<": _("Keep rows where {column} < {value}"),
    }
    entries: list[Entry] = []
    for comparison, key, icon in _COMPARE_ENTRIES:
        if value_type == "timestamp" and comparison in (">", "<"):
            continue  # beside ≥ / ≤ and the day entries: clutter
        sign = rows.COMPARISON_SIGNS[comparison]
        entries.append(
            CellAction(
                key,
                str(texts[comparison]).format(column=column, value=shown),
                icon,
                rows.FilterCompare.record(
                    column=column, comparison=comparison, value=value, value_type=value_type
                ),
                f"{column} {sign} {shown}",
            )
        )
    return entries


def _day_actions(cell: CellInfo) -> list[Entry]:
    """Timestamps: rows of the same day, from that day, until that day (calendar days)."""
    bounds = None if cell.kind == "category" else scalars.day_bounds(cell.value)
    if bounds is None:
        return []
    start, end = bounds
    day = start[:10]
    column = cell.column
    return [
        CellAction(
            "same-day",
            str(_("Keep rows on {day}")).format(day=day),
            "mdi.calendar-today",
            rows.FilterBetween.record(
                column=column, left=start, right=end, inclusive="left", value_type="timestamp"
            ),
            str(_("{column} on {day}")).format(column=column, day=day),
        ),
        CellAction(
            "from-day",
            str(_("Keep rows from {day} on")).format(day=day),
            "mdi.calendar-start",
            rows.FilterCompare.record(
                column=column, comparison=">=", value=start, value_type="timestamp"
            ),
            str(_("{column} from {day}")).format(column=column, day=day),
        ),
        CellAction(
            "until-day",
            str(_("Keep rows until {day} (inclusive)")).format(day=day),
            "mdi.calendar-end",
            rows.FilterCompare.record(
                column=column, comparison="<", value=end, value_type="timestamp"
            ),
            str(_("{column} until {day}")).format(column=column, day=day),
        ),
    ]


def _text_actions(cell: CellInfo, typed: tuple[Scalar, ValueType]) -> list[Entry]:
    """Ops opened in the form: contains / starts with, replace, rename a category."""
    value, value_type = typed
    if value_type != "value":
        return []
    column = cell.column
    entries: list[Entry] = []
    if cell.kind in ("text", "other") and isinstance(value, str) and value:
        entries += [
            CellAction(
                "contains",
                str(_("Keep rows where {column} contains…")).format(column=column),
                "mdi.text-search",
                op_id=strings.FilterText.id,
                prefill={"column": column, "mode": "contains", "pat": value, "regex": False},
            ),
            CellAction(
                "startswith",
                str(_("Keep rows where {column} starts with…")).format(column=column),
                "mdi.format-letter-starts-with",
                op_id=strings.FilterText.id,
                prefill={"column": column, "mode": "startswith", "pat": value},
            ),
        ]
    if cell.kind == "category":
        if isinstance(value, str):
            entries.append(
                CellAction(
                    "rename-category",
                    str(_("Rename category…")),
                    "mdi.rename-box",
                    op_id=categorical.RenameCategories.id,
                    prefill={"column": column, "new_categories": {value: value}},
                )
            )
    elif not scalars.is_nan(value):
        entries.append(
            CellAction(
                "replace",
                str(_("Replace this value…")),
                "mdi.find-replace",
                op_id=values.ReplaceValues.id,
                prefill={"to_replace": [value], "value": value, "columns": [column]},
            )
        )
    return entries


def _fill_actions(cell: CellInfo, typed: tuple[Scalar, ValueType]) -> list[Entry]:
    """Fill the column's missing values with this value (plain values; if any are missing)."""
    value, value_type = typed
    if value_type != "value" or cell.missing_count == 0 or scalars.is_nan(value):
        return []
    column = cell.column
    shown = scalars.display(value, value_type)
    return [
        CellAction(
            "fill-missing",
            str(_("Fill missing values in {column} with {value}")).format(
                column=column, value=shown
            ),
            "mdi.format-color-fill",
            missing.FillMissing.record(value={column: value}),
            str(_("{column}: missing → {value}")).format(column=column, value=shown),
        )
    ]
