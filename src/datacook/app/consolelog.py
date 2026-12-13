"""What the user ran in the console, and the part of it that makes a step (Qt-free).

`CellLog` listens to the kernel's messages (Jupyter protocol, iopub channel), so it knows
which cells ran without an error and which only showed something. `step_code()` turns the
cells since the table was sent into the code of a "Custom code" step:

- cells that failed or were interrupted are left out, and so is what only shows something
  (`df.head()`, `print(df)`), magics (`%timeit …`), shell commands and help;
- imports, functions and values from *before* the table was sent are added if the code uses
  them, with the statements that changed them. A name that came from the table sent before
  stays undefined (the step then says so) rather than getting some other value.

It is a proposal: the user sees it in the step's form with a live preview before applying.
When in doubt, a line is kept: a superfluous one is harmless, a missing one is not.
"""

import ast
import builtins
from dataclasses import dataclass
import re
import symtable
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Mapping


VAR = "df"
"""The variable a step works on (`engine.ops.code.VAR`)."""
PREDEFINED = frozenset({"pd", "np"})
"""Names the console and a custom code step both start with."""
_MUTATORS = frozenset({"pop", "popitem", "setdefault"})
"""Methods that change their object and return a value."""
_SHOWING = frozenset({"info", "show"})
"""Methods that only print or draw, and return nothing."""
_READING = frozenset({*dir(builtins), "display"}) - {"exec", "eval", "setattr", "delattr"}
"""Functions that change nothing; one the user wrote might."""
_RUNNING_MAGICS = re.compile(r"%%(time|capture)\b.*\n")
"""Cell magics that run the cell as it is (others run it elsewhere or not at all)."""
_TIME = re.compile(r"^%time[ \t]+", re.MULTILINE)
_IPYTHON_LINE = re.compile(r"\s*([%!?]|[\w.*%]+\?{1,2}\s*$)")
"""A magic, a shell command or a help request (`df.merge?`)."""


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

        Its reply comes on another channel than `feed()`'s messages and may overtake them:
        until the request's own message is there, every known cell ran before it.
        """
        self._sent = request

    def step_code(self) -> str:
        """Code for a step on the sent table; empty if nothing ran that changes anything."""
        start = 0 if self._sent is None else self._positions.get(self._sent, len(self._cells))
        before = [x for cell in self._cells[:start] for x in _statements(_python(cell), cell)]
        after: list[str] = []
        texts: list[str] = []
        for cell in self._cells[start:]:
            code = _python(cell)
            statements = _statements(code, cell)
            after += statements
            # as typed, with its comments, unless something in it only showed a value
            whole = statements and len(statements) == len(ast.parse(code).body)
            texts += [code] if whole else statements
        return "\n".join([*_definitions(before, after), *texts])


def _python(cell: Cell) -> str:
    """The cell's plain Python code, empty if it failed or there is none."""
    if not cell.done or cell.failed:
        return ""
    code = cell.code.strip("\n")
    if _is_python(code):
        return code
    if code.startswith("%%"):
        code, n = _RUNNING_MAGICS.subn("", code, count=1)
        if not n:
            return ""
    code = _TIME.sub("", code)
    code = "\n".join(x for x in code.split("\n") if not _IPYTHON_LINE.match(x))
    return code if _is_python(code) else ""


def _is_python(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError, ValueError:
        return False
    return True


def _statements(code: str, cell: Cell) -> list[str]:
    """Source of the cell's top-level statements that did more than show something."""
    lines = code.split("\n")
    nodes = ast.parse(code).body
    result = []
    for node in nodes:
        # only the last expression of a cell is displayed, and only if it has a value
        if _only_shows(node, has_result=cell.has_result and node is nodes[-1]):
            continue
        source = ast.get_source_segment(code, node) or ""
        if decorators := getattr(node, "decorator_list", None):
            source = "\n".join([*lines[decorators[0].lineno - 1 : node.lineno - 1], source])
        result.append(source)
    return result


def _only_shows(node: ast.stmt, *, has_result: bool) -> bool:
    """Whether an expression displayed its value (or printed) and cannot have changed `df`.

    An expression that changes the table returns nothing (`df.insert(…)`, `inplace=True`);
    the exceptions are a few methods and functions of the user's own.
    """
    if not isinstance(node, ast.Expr):
        return False
    for child in ast.walk(node):
        match child:
            case ast.NamedExpr() | ast.Await():
                changes = True
            case ast.Attribute(attr=name):
                changes = name in _MUTATORS
            case ast.Call(func=ast.Name(id=name)):
                changes = name not in _READING
            case _:
                changes = False
        if changes:
            return False
    match node.value:
        case ast.Name() | ast.Constant() | ast.Call(func=ast.Name()):
            return True
        case ast.Call(func=ast.Attribute(attr=name)):
            return has_result or name in _SHOWING
        case _:
            return has_result


def _definitions(before: list[str], after: list[str]) -> list[str]:
    """The earlier statements that make the names `after` uses, in order."""
    needed: set[str] = set()
    for code in reversed(after):
        bound, used = _names(code)
        needed = (needed - bound) | used
    needed -= {*PREDEFINED, VAR}
    result: list[str] = []
    for code in reversed(before):
        bound, used = _names(code)
        names = (bound | _changed(code)) & needed
        if not names:
            continue
        if VAR in bound | used:  # made from the table sent before: leave it undefined
            needed -= names
            result = [x for x in result if not (names & _names(x)[0])]
            continue
        result.append(code)
        # `import a.b` adds to the package `a` that other imports may have loaded
        keeps = {x for x in bound if _is_submodule_import(code, x)}
        needed = (needed - (bound - keeps)) | (used - PREDEFINED)
    return result[::-1]


def _is_submodule_import(code: str, name: str) -> bool:
    node = ast.parse(code).body[0]
    return isinstance(node, ast.Import) and any(
        alias.asname is None and alias.name.startswith(f"{name}.") for alias in node.names
    )


def _changed(code: str) -> set[str]:
    """Names whose objects a statement may change in place (`x["a"] = 1`, `x.append(1)`)."""
    result = set()
    for node in ast.walk(ast.parse(code)):
        match node:
            case (
                ast.Subscript(ctx=ast.Store() | ast.Del())
                | ast.Attribute(ctx=ast.Store() | ast.Del())
            ):
                result.add(_root(node))
            case ast.Expr(value=ast.Call(func=ast.Attribute() as func)):
                result.add(_root(func))
    return result - {""}


def _root(node: ast.expr) -> str:
    """`x` of `x.a["b"].c`, empty if it does not start with a name."""
    while isinstance(node, ast.Subscript | ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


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
    # symtable does not count the `x` of `x += 1` as read
    used |= {
        node.target.id
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
    }
    return bound, used
