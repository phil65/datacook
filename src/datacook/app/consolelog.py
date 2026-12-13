"""What the user ran in the console, and the part of it that makes a step (Qt-free).

`CellLog` listens to the kernel's messages (Jupyter protocol, iopub channel), so it knows
which cells ran without an error and which only showed something. `step_code()` turns the
cells since the table was sent into the code of a "Custom code" step:

- cells that failed or were interrupted are left out, and so are cells that only show
  something (`df.head()`, `print(df)`), magics (`%timeit …`), shell commands and help;
- imports, functions and values defined *before* the table was sent are added if the code
  uses them, unless they depend on the table sent before.

It is a proposal: the user sees it in the step's form with a live preview before applying.
"""

import ast
from dataclasses import dataclass
import symtable
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


VAR = "df"
"""The variable a step works on (`engine.ops.code.VAR`)."""
PREDEFINED = frozenset({"pd", "np"})
"""Names the console and a custom code step both start with."""


@dataclass(slots=True)
class Cell:
    code: str
    done: bool = False
    failed: bool = False
    has_result: bool = False
    """The cell ended in an expression with a value (`Out[n]`)."""


class CellLog:
    """The cells of one kernel, in the order they ran."""

    def __init__(self) -> None:
        self._cells: list[Cell] = []
        self._by_request: dict[str, Cell] = {}
        self._positions: dict[str, int] = {}
        """Number of cells when a request started that is no cell (hidden ones)."""
        self._sent: str | None = None
        """The request that set `df`."""

    def clear(self) -> None:
        """The kernel restarted: its variables are gone."""
        self._cells.clear()
        self._by_request.clear()
        self._positions.clear()
        self._sent = None

    def feed(self, msg: Mapping[str, Any]) -> None:
        """Take one iopub message."""
        request = (msg.get("parent_header") or {}).get("msg_id")
        if request is None:
            return
        content = msg["content"]
        cell = self._by_request.get(request)
        match msg["msg_type"]:
            case "execute_input":
                cell = self._by_request[request] = Cell(content["code"])
                self._cells.append(cell)
                self._positions.pop(request, None)
            case "status" if content["execution_state"] == "busy":
                self._positions[request] = len(self._cells)
            case "status" if cell is not None and content["execution_state"] == "idle":
                cell.done = True
            case "execute_result" if cell is not None:
                cell.has_result = True
            case "error" if cell is not None:
                cell.failed = True

    def table_sent(self, request: str) -> None:
        """The hidden request that set `df` succeeded: steps start from here.

        Its reply comes on another channel than `feed()`'s messages, so it may be early.
        """
        self._positions.setdefault(request, len(self._cells))
        self._sent = request

    def step_code(self) -> str:
        """Code for a step on the sent table; empty if nothing ran that changes anything."""
        start = 0 if self._sent is None else self._positions[self._sent]
        before = [code for cell in self._cells[:start] if (code := _python(cell))]
        after = [
            code
            for cell in self._cells[start:]
            if (code := _python(cell)) and not _only_shows(cell, code)
        ]
        return "\n".join([*_definitions(before, after), *after])


def _python(cell: Cell) -> str:
    """The cell's plain Python code, empty if it failed or there is none."""
    if not cell.done or cell.failed:
        return ""
    code = cell.code.strip("\n")
    if not _is_python(code):  # IPython syntax: drop magics, shell commands and help requests
        lines = code.split("\n")
        kept = [x for x in lines if not x.lstrip().startswith(("%", "!", "?"))]
        code = "\n".join(x for x in kept if not x.rstrip().endswith("?")).strip("\n")
    return code if _is_python(code) else ""


def _is_python(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError, ValueError:
        return False
    return True


def _only_shows(cell: Cell, code: str) -> bool:
    """One expression that displayed its value (or printed) and cannot have changed `df`.

    An expression that changes the table returns nothing (`df.insert(…)`, `inplace=True`),
    except `df.pop(…)`.
    """
    body = ast.parse(code).body
    if not body:
        return True  # comments only
    if len(body) != 1 or not isinstance(body[0], ast.Expr):
        return False
    value = body[0].value
    for node in ast.walk(value):
        if isinstance(node, ast.NamedExpr) or (
            isinstance(node, ast.Attribute) and node.attr == "pop"
        ):
            return False
    prints = (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in {"print", "display"}
    )
    return cell.has_result or prints or isinstance(value, ast.Name | ast.Constant)


def _definitions(before: Iterable[str], after: Iterable[str]) -> list[str]:
    """Statements of the earlier cells that define names the later ones use, in order."""
    needed: set[str] = set()
    for code in reversed([x for cell in after for x in _statements(cell)]):
        bound, used = _names(code)
        needed = (needed - bound) | used
    needed -= {*PREDEFINED, VAR}
    result: list[str] = []
    for code in reversed([x for cell in before for x in _statements(cell)]):
        bound, used = _names(code)
        if bound & needed and VAR not in bound | used:
            result.append(code)
            needed = (needed - bound) | (used - PREDEFINED)
    return result[::-1]


def _statements(code: str) -> list[str]:
    """Source of each top-level statement (with decorators)."""
    lines = code.split("\n")
    result = []
    for node in ast.parse(code).body:
        source = ast.get_source_segment(code, node) or ""
        if decorators := getattr(node, "decorator_list", None):
            source = "\n".join([*lines[decorators[0].lineno - 1 : node.lineno - 1], source])
        result.append(source)
    return result


def _names(code: str) -> tuple[set[str], set[str]]:
    """Module-level names the code binds, and global names it reads (also in functions)."""
    bound: set[str] = set()
    used: set[str] = set()
    tables = [symtable.symtable(code, "<console>", "exec")]
    while tables:
        table = tables.pop()
        tables.extend(table.get_children())
        module = table.get_type() == "module"
        for symbol in table.get_symbols():
            if module and (symbol.is_assigned() or symbol.is_imported()):
                bound.add(symbol.get_name())
            if symbol.is_referenced() and (module or symbol.is_global()):
                used.add(symbol.get_name())
    return bound, used
