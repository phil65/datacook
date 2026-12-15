"""Plots: declarative plot records, data reduction, generated code (Qt-free).

`PlotRecord` (kind id + params) says what to draw; `PlotKind.prepare` turns a frame into
small `PlotData` for the current view (`reduce`: min / max per pixel, density, bins);
`PlotKind.to_code` gives the pandas / matplotlib code. Kinds come from the entry point
group `datacook.plots` (built-ins in `kinds`). Design: `docs/design/visualization.md`.
"""

import functools
from typing import TYPE_CHECKING

from datacook.engine.plots.base import (
    COLORS,
    MUTED,
    BinsLayer,
    BoxLayer,
    CategoryLayer,
    DensityLayer,
    GroupDensityLayer,
    GroupRows,
    Groups,
    Layer,
    MatrixLayer,
    PlotData,
    PlotKind,
    PlotParams,
    PlotRecord,
    PlotSource,
    View,
    XYLayer,
    dtype_kind,
)
from datacook.engine.registry import PLOTS_GROUP, Registry


if TYPE_CHECKING:
    from datacook.engine.codegen import Script


@functools.cache
def default_plots() -> Registry[type[PlotKind]]:
    """The registry of all installed plot kinds (built-ins included), from entry points."""
    return Registry[type[PlotKind]](PLOTS_GROUP)


def plot_code(
    record: PlotRecord, var: str, registry: Registry[type[PlotKind]] | None = None
) -> str:
    """The plot's code block (`# Plot: <title>` + statements) on the frame variable `var`."""
    kind = (registry if registry is not None else default_plots())[record.plot_id]
    return f"# Plot: {kind.title}\n{kind.to_code(record.params, var)}"


def plot_script(
    script: Script,
    node_id: str,
    record: PlotRecord,
    registry: Registry[type[PlotKind]] | None = None,
) -> str:
    """A runnable script: `script` (computing `node_id`) + the plot + `plt.show()`."""
    kind = (registry if registry is not None else default_plots())[record.plot_id]
    lines = script.text.rstrip("\n").split("\n")
    head = 0
    while head < len(lines) and lines[head].startswith(("import ", "from ")):
        head += 1
    imports = [i for i in kind.imports if i not in lines[:head]]
    body = "\n".join([*lines[:head], *imports, *lines[head:]])
    block = plot_code(record, script.variables[node_id], registry)
    return f"{body}\n\n{block}\n\nplt.show()\n"


__all__ = [
    "COLORS",
    "MUTED",
    "BinsLayer",
    "BoxLayer",
    "CategoryLayer",
    "DensityLayer",
    "GroupDensityLayer",
    "GroupRows",
    "Groups",
    "Layer",
    "MatrixLayer",
    "PlotData",
    "PlotKind",
    "PlotParams",
    "PlotRecord",
    "PlotSource",
    "View",
    "XYLayer",
    "default_plots",
    "dtype_kind",
    "plot_code",
    "plot_script",
]
