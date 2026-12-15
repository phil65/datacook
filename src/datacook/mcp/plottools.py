"""Plot tools: the plot kinds, saved plots on steps, a plot as an image (Qt-free).

A plot is a `PlotRecord` (engine `plots`: kind id + params) saved on a step (`Node.plots`,
in the project and the script, shown in the app's Plot dock). `save_plot` / `remove_plot`
change a step's plots all or nothing (the app: one undo step); a plot is checked first (its
columns, and that it can be drawn). `render_plot` draws a saved or an unsaved plot as a PNG
of bounded size: `PlotKind.prepare` reduces the frame for that many pixels (here, on the
tool's thread), the backend draws the result (headless: matplotlib, `engine.plots.image`;
the app: its Plot dock's renderer on the GUI thread).
"""

import base64
import datetime as dt
import difflib
import json
import math
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.tools.base import ToolResult
from mcp.types import ImageContent, TextContent
import pydantic

from datacook.engine import edits
from datacook.engine.ops.base import column_refs
from datacook.engine.plots import PlotRecord, PlotSource, View, default_plots
from datacook.i18n import _
from datacook.mcp.tools import (
    MAX_SCHEMA_COLUMNS,
    en,
    model_schema,
    params_data,
    plot_line,
    validation_text,
)


if TYPE_CHECKING:
    from datacook.engine.node import Node
    from datacook.engine.plots import PlotData, PlotKind, PlotParams
    from datacook.mcp.tools import Tools


MAX_WIDTH = 1200
MAX_HEIGHT = 800
MIN_WIDTH = 200
MIN_HEIGHT = 150
DEFAULT_WIDTH = 800
DEFAULT_HEIGHT = 500
CHECK_VIEW = View(DEFAULT_WIDTH, DEFAULT_HEIGHT)
"""The view a plot is prepared for when `save_plot` checks it."""


def _column_hint(_name: str | None, node: dict[str, Any]) -> str:
    if node.get("widget") == "columns":
        return "a list of column names of the step's table"
    return "a column name of the step's table"


EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)


def _when(value: float, time: bool) -> float | str | None:
    """An axis value for the agent: seconds since the epoch as an ISO time; None if invalid.

    (`EPOCH + timedelta`: `fromtimestamp` refuses times before 1970 on Windows.)
    """
    if not math.isfinite(value):
        return None
    if not time:
        return round(value, 6)
    try:
        return (EPOCH + dt.timedelta(seconds=value)).isoformat(timespec="seconds")
    except OverflowError:
        return None


class PlotTools:
    def __init__(self, tools: Tools) -> None:
        self.tools = tools
        self.backend = tools.backend
        self.session = tools.session
        self.kinds = default_plots()

    def _kind(self, kind_id: str) -> type[PlotKind]:
        try:
            return self.kinds[kind_id]
        except KeyError:
            ids = [k.id for k in self.kinds]
            close = difflib.get_close_matches(kind_id, ids, n=3)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            msg = f"Unknown plot kind {kind_id!r}.{hint} Kinds: {', '.join(ids)}."
            raise ToolError(msg) from None

    # --- plot_kinds -------------------------------------------------------------------
    def plot_kinds(self, kind: str | None = None) -> dict:
        if kind is None:
            lines = []
            for found in self.kinds:
                fields = []
                for name, info in found.Params.model_fields.items():
                    fields.append(f"{name}*" if info.is_required() else name)
                line = f"{found.id}: {en(found.title)}"
                if description := en(found.description):
                    line += f" — {description}"
                lines.append(f"{line} (params: {', '.join(fields)}; * = required)")
            return {"kinds": lines, "hint": "plot_kinds(kind='<id>') gives a kind's params"}
        found = self._kind(kind)
        return {
            "id": found.id,
            "title": en(found.title),
            "description": en(found.description),
            "params": model_schema(found.Params, _column_hint),
        }

    # --- checks -----------------------------------------------------------------------
    def _params(self, kind: type[PlotKind], values: dict[str, Any]) -> PlotParams:
        try:
            return kind.Params.model_validate(values)
        except pydantic.ValidationError as e:
            msg = f"{kind.id} params: {validation_text(e)} (plot_kinds({kind.id!r}) lists them)"
            raise ToolError(msg) from None

    def _prepare(self, node: Node, record: PlotRecord, view: View) -> PlotData:
        """The plot's data for `view` (its columns checked first); ToolError if it fails."""
        try:
            frame = self.session.materialize(node.id)
        except Exception as e:  # noqa: BLE001 - the step fails: tell the agent why
            raise ToolError(f"Step {node.id} fails: {self.tools.error_text(node.id, e)}") from None
        names = [str(c) for c in frame.columns]
        if missing := [c for c in column_refs(record.params).get(0, []) if c not in names]:
            have = ", ".join(names[:MAX_SCHEMA_COLUMNS])
            msg = f"Step {node.id} has no column {missing}; it has: {have}"
            raise ToolError(msg)
        kind = self.kinds[record.plot_id]
        try:
            return kind.prepare(record.params, PlotSource(frame), view)
        except Exception as e:  # noqa: BLE001 - e.g. a text column for a numeric axis
            msg = f"The {kind.id} plot cannot be drawn from step {node.id}: {e}"
            raise ToolError(msg) from None

    def _saved(self, node: Node, index: int) -> PlotRecord:
        if not 0 <= index < len(node.plots):
            count = len(node.plots)
            have = f"its plots are 0 to {count - 1}" if count else "it has no saved plots"
            raise ToolError(f"Step {node.id} has no plot {index}: {have}.")
        return node.plots[index]

    # --- save_plot / remove_plot ------------------------------------------------------
    def save_plot(
        self,
        step: str | None = None,
        kind: str | None = None,
        params: dict[str, Any] | None = None,
        index: int | None = None,
    ) -> dict:
        node = self.tools.step_or_current(step)
        values = dict(params or {})
        old: PlotRecord | None = None
        if index is not None:
            old = self._saved(node, index)
            if kind is None or kind == old.plot_id:
                kind = old.plot_id
                values = old.params.model_dump() | values
        if kind is None:
            raise ToolError("Which plot? Give a kind (plot_kinds lists them).")
        found = self._kind(kind)
        record = PlotRecord(found.id, self._params(found, values))
        data = self._prepare(node, record, CHECK_VIEW)
        saved: list[int] = []

        def build() -> list[edits.Edit]:
            plots = list(self._current_plots(node.id, index, old))
            if index is None:
                plots.append(record)
                saved.append(len(plots) - 1)
            else:
                plots[index] = record
                saved.append(index)
            return [edits.SetPlots(node.id, tuple(plots))]

        label = str(_("Save plot") if index is None else _("Edit plot"))
        with self.backend.batch_lock:
            self.tools.execute_edits(
                build,
                lambda _i: f"Saving the plot on step {node.id}",
                label=label,
                then=lambda: self.backend.plot_saved(node.id, saved[-1]),
            )
            plots = self._plots_after(node.id)
        out: dict[str, Any] = {
            "step": node.id,
            "index": saved[-1],
            "kind": found.id,
            "params": params_data(record.params),
            "rows": data.rows,
        }
        if data.note:
            out["note"] = data.note
        out["plots"] = plots
        out["hint"] = f"render_plot(step={node.id!r}, index={saved[-1]}) shows it"
        return out

    def remove_plot(self, step: str | None, index: int) -> dict:
        node = self.tools.step_or_current(step)
        old = self._saved(node, index)

        def build() -> list[edits.Edit]:
            plots = list(self._current_plots(node.id, index, old))
            del plots[index]
            return [edits.SetPlots(node.id, tuple(plots))]

        with self.backend.batch_lock:
            self.tools.execute_edits(
                build,
                lambda _i: f"Removing plot {index} of step {node.id}",
                label=str(_("Delete plot")),
            )
            plots = self._plots_after(node.id)
        return {"step": node.id, "removed": index, "plots": plots}

    def _current_plots(
        self, node_id: str, index: int | None, old: PlotRecord | None
    ) -> tuple[PlotRecord, ...]:
        """Mutation thread: the step's plots now; the one at `index` must still be `old`."""
        node = self.session.get(node_id)
        if node is None:
            raise ToolError(f"Step {node_id} was removed meanwhile. Nothing was changed.")
        if index is not None and (index >= len(node.plots) or node.plots[index] != old):
            msg = (
                f"Plot {index} of step {node_id} changed meanwhile (the user edited the "
                "plots?): look again (inspect). Nothing was changed."
            )
            raise ToolError(msg)
        return node.plots

    def _plots_after(self, node_id: str) -> list[str]:
        node = self.session.get(node_id)
        return [plot_line(i, r) for i, r in enumerate(node.plots)] if node is not None else []

    # --- render_plot ------------------------------------------------------------------
    def render_plot(
        self,
        step: str | None = None,
        index: int | None = None,
        kind: str | None = None,
        params: dict[str, Any] | None = None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
    ) -> ToolResult:
        node = self.tools.step_or_current(step)
        if kind is not None:
            if index is not None:
                raise ToolError("Give a saved plot (index) or a new one (kind, params), not both.")
            found = self._kind(kind)
            record = PlotRecord(found.id, self._params(found, params or {}))
            which = "unsaved"
        else:
            if params:
                raise ToolError("params need a kind (to change a saved plot: save_plot).")
            if index is None and not node.plots:
                msg = (
                    f"Step {node.id} has no saved plots: give a kind and params (plot_kinds) "
                    "to draw one without saving it, or save_plot first."
                )
                raise ToolError(msg)
            index = index or 0
            record = self._saved(node, index)
            which = f"saved plot {index}"
        if not self.backend.can_render_plots():
            msg = (
                "Plot images need the extra 'plots' (matplotlib): pip install "
                "'datacook-app[plots]' (headless: uvx --from 'datacook-app[mcp,plots]' "
                "datacook-app mcp)."
            )
            raise ToolError(msg)
        width = max(MIN_WIDTH, min(width, MAX_WIDTH))
        height = max(MIN_HEIGHT, min(height, MAX_HEIGHT))
        data = self._prepare(node, record, View(width, height))
        try:
            png = self.backend.render_plot(data, width, height)
        except Exception as e:  # noqa: BLE001 - a renderer failure is the agent's answer
            raise ToolError(f"Drawing the plot failed: {e}") from None
        out: dict[str, Any] = {
            "step": node.id,
            "plot": which,
            "kind": record.plot_id,
            "params": params_data(record.params),
            "rows": data.rows,
            "drawn": data.points,
        }
        if data.note:
            out["note"] = data.note
        time = data.x_kind == "time"
        for axis, label, bounds in (
            ("x", data.x_label, data.x_bounds),
            ("y", data.y_label, data.y_bounds),
        ):
            entry: dict[str, Any] = {"label": label}
            if bounds is not None:
                entry["range"] = [_when(v, time and axis == "x") for v in bounds]
            out[axis] = entry
        out["image"] = f"PNG, {width} x {height} pixels"
        image = ImageContent(
            type="image", data=base64.b64encode(png).decode("ascii"), mime_type="image/png"
        )
        text = TextContent(type="text", text=json.dumps(out, ensure_ascii=False))
        return ToolResult(content=[text, image], structured_content=out)
