"""Generate a Python (pandas) script from op records.

Every step is a block `# <label>` + the op's code; the label is the node name, or the op
title. A linear chain reuses one variable (`df = df.sort_values(...)`); a node gets its
own variable when its parent feeds more than one step (branches), when it is not the
parent's first input (merge) or when the parent is named (named nodes keep their variable,
`df_<name>`), so the script is correct in plain top-to-bottom order.

`unique=True` gives every step its own variable instead (no reuse along a chain), so each
variable is assigned once: the cells of a notebook (`engine.notebooks`).

With `plots=True` each node's saved plots (`Node.plots`) follow its block as `# Plot: ...`
blocks (`plots.plot_code`, on the variable that holds the node's frame right there), and
the script ends with `plt.show()`. The parser skips these blocks.
"""

import ast
from collections import Counter
from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING
import unicodedata

lazy from datacook.engine.plots import default_plots as plot_kinds, plot_code


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from datacook.engine.node import Node
    from datacook.engine.ops import Op
    from datacook.engine.registry import Registry

MAIN_VAR = "df"


def _closure(nodes: Mapping[str, Node], targets: Iterable[str]) -> set[str]:
    keep: set[str] = set()
    stack = list(targets)
    while stack:
        nid = stack.pop()
        if nid not in keep:
            keep.add(nid)
            stack.extend(nodes[nid].parents)
    return keep


def _slug(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name)
    slug = re.sub(r"\W+", "_", normalized.strip().lower()).strip("_")
    if not slug or not slug.isidentifier() or slug[0].isdigit():
        return ""
    return slug if slug.startswith("df") else f"df_{slug}"


def _imported_names(lines: Iterable[str]) -> set[str]:
    """Top-level names bound by import statements (so custom code does not shadow them)."""
    names: set[str] = set()
    for line in lines:
        try:
            tree = ast.parse(line)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    names.add(alias.asname or alias.name.split(".")[0])
    return names


def label(node: Node, op: type[Op]) -> str:
    """The block's `# label` text, on one line (any kind of line break in a name: a space)."""
    return " ".join((node.name or str(op.title)).splitlines())


@dataclass(frozen=True, slots=True)
class Script:
    """A generated script plus where each node's block is in it."""

    text: str
    spans: dict[str, tuple[int, int]]
    """`{node_id: (first, last)}`: 1-based, inclusive line numbers of the node's block
    (its `# label` comment line through its last code line)."""
    variables: dict[str, str] = field(default_factory=dict)
    """`{node_id: variable}`: the variable holding each node's frame after its block."""


@dataclass(frozen=True, slots=True)
class Block:
    """One step's code (or a saved plot's, `node_id == ""`) in a generated script."""

    node_id: str
    label: str
    """The `# label` text (empty for plot blocks: their code starts with `# Plot: ...`)."""
    code: str
    output: str
    """The variable holding the node's frame after the block."""
    inputs: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return f"# {self.label}\n{self.code}" if self.label else self.code


def blocks(
    nodes: Mapping[str, Node],
    registry: Registry[type[Op]],
    targets: Iterable[str] | None = None,
    *,
    plots: bool = False,
    unique: bool = False,
) -> tuple[list[str], list[Block]]:
    """The import lines and the blocks of the script computing `targets` (see `render`).

    `unique`: every step gets its own variable (no `df` reused along a chain), so each
    variable is assigned exactly once (notebooks: `engine.notebooks`).
    """
    keep = set(nodes) if targets is None else _closure(nodes, targets)
    ordered = [n for n in nodes.values() if n.id in keep]
    consumers: Counter[str] = Counter(p for n in ordered for p in n.parents)
    variables: dict[str, str] = {}
    imports: dict[str, None] = {}
    for node in ordered:
        op = registry[node.record.op_id]
        imports.update(dict.fromkeys(op.imports_for(node.record.params)))
        if plots:
            for record in node.plots:
                imports.update(dict.fromkeys(plot_kinds()[record.plot_id].imports))
    used: set[str] = _imported_names(imports)

    def fresh(node: Node) -> str:
        for candidate in (_slug(node.name or ""), MAIN_VAR):
            if candidate and candidate not in used:
                return candidate
        i = 2
        while f"{MAIN_VAR}{i}" in used:
            i += 1
        return f"{MAIN_VAR}{i}"

    result: list[Block] = []
    for node in ordered:
        op = registry[node.record.op_id]
        first = nodes[node.parents[0]] if node.parents else None
        if not unique and first is not None and consumers[first.id] == 1 and not first.name:
            var = variables[node.parents[0]]
        else:
            var = fresh(node)
        variables[node.id] = var
        used.add(var)
        inputs = tuple(variables[p] for p in node.parents)
        code = op.to_code_block(node.record.params, inputs, var, used)
        result.append(Block(node.id, label(node, op), code, var, inputs))
        if plots:
            result.extend(
                Block("", "", plot_code(record, var), var, (var,)) for record in node.plots
            )
    if plots and any(block.node_id == "" for block in result):
        result.append(Block("", "", "plt.show()", ""))
    header = sorted(imports, key=lambda line: (line.startswith("from "), line))
    return header, result


def render(
    nodes: Mapping[str, Node],
    registry: Registry[type[Op]],
    targets: Iterable[str] | None = None,
    *,
    plots: bool = False,
    unique: bool = False,
) -> Script:
    """Script computing `targets` (default: every node), with per-node line spans.

    `nodes` must be in topological order (parents first), as `Session.nodes()` is.
    `plots`: add the nodes' saved plots (see the module docstring; not part of the spans).
    `unique`: one variable per step (see `blocks`).
    """
    header, parts_ = blocks(nodes, registry, targets, plots=plots, unique=unique)
    parts = ["\n".join(header)] if header else []
    spans: dict[str, tuple[int, int]] = {}
    variables: dict[str, str] = {}
    line = len(header) + 2 if header else 1  # first line of the next part
    for block in parts_:
        text = block.text
        n_lines = text.count("\n") + 1
        if block.node_id:
            spans[block.node_id] = (line, line + n_lines - 1)
            variables[block.node_id] = block.output
        line += n_lines + 1  # blank line between parts
        parts.append(text)
    return Script("\n\n".join(parts) + "\n", spans, variables)


def script(
    nodes: Mapping[str, Node],
    registry: Registry[type[Op]],
    targets: Iterable[str] | None = None,
) -> str:
    """Script computing `targets` (default: every node); see `render`."""
    return render(nodes, registry, targets).text


def script_spans(
    nodes: Mapping[str, Node],
    registry: Registry[type[Op]],
    targets: Iterable[str] | None = None,
) -> dict[str, tuple[int, int]]:
    """`{node_id: (first, last line)}` of each node's block in `script(...)` (1-based)."""
    return render(nodes, registry, targets).spans
