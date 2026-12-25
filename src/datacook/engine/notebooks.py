"""Notebooks: the step tree as a marimo or Jupyter notebook, and notebooks back to steps.

Notebooks are an export / import format (the tree stays the working model). Both formats
come from one cell list (`cells()`), built from `codegen.blocks(..., unique=True)`:

- an imports cell first, then one cell per step in tree order (parents first; sources
  are steps, so every file read is a cell of its own);
- every step assigns its own variable (`df_orders`, `df`, `df2`, ...; no `df` reused along
  a chain), so a cell defines exactly one variable and uses its parents' variables: the
  step DAG is the notebook's variable DAG (what marimo runs reactively by);
- a cell's code is the step's generated code; each ends with its variable on a line of its
  own, so the notebook shows the table.

**marimo** (`to_marimo`): a `.py` file of `@app.cell` functions (parameters = the names a
cell uses, return = the variable it defines). The code starts with `# <step name or op
title>` like a script block; a step's comment is a markdown cell (`mo.md(...)`) before
it. Names a step's code binds besides its variable (a loop's `name, column`, the
`custom_step` function of custom code, an estimator's `model`) would be defined by several
cells, which marimo refuses: they get marimo's cell-local `_` prefix.

**Jupyter** (`to_ipynb`): nbformat 4.5 JSON, per step a markdown cell (`## <name or
title>` + the comment) and a code cell; no outputs, kernel python3, `indent=1`.

**Import** (`read`, `parse`): marimo files (detected by `marimo.App(`), `.ipynb`, py:percent
scripts (`# %%` cells) and plain scripts. The cells are joined into one script (marimo's
`_` locals renamed back; leading imports, the expressions ending a cell that only show a
value (`df`, `df.head()`) and IPython `%` / `!` lines dropped) and read by the script
parser (`parser.parse`): recognised code becomes op steps, anything else "Custom code"
steps (on `df`, as in scripts). The label comment (marimo, percent cell titles) or a
markdown heading before a code cell names its step, the other markdown text is the step's
comment. Imported code is not approved: callers check `trust.code_steps` like for a
project file.
"""

import ast
import builtins
from dataclasses import dataclass
import keyword
import re
import textwrap
from typing import TYPE_CHECKING, Literal
lazy import json

from datacook.engine import codegen, edits, parser
from datacook.engine.ops.code import _string_lines, dedent_body, indent_body


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from datacook.engine.node import Node
    from datacook.engine.ops import Op, OpRecord
    from datacook.engine.registry import Registry


type Format = Literal["marimo", "ipynb", "percent", "script"]

MARIMO_IMPORT = "import marimo as mo"
MARIMO_VERSION = "0.26.1"
"""The marimo version the written format was checked with (`__generated_with`)."""
INDENT = "    "
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


class NotebookError(ValueError):
    """A notebook that cannot be read (invalid JSON / Python, or code the parser rejects)."""


# --- names ------------------------------------------------------------------------------


def _bindings(stmts: Iterable[ast.stmt]) -> set[str]:
    """Names the statements bind in their own scope (not inside functions, lambdas, ...)."""
    found: set[str] = set()

    def visit(node: ast.AST) -> None:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                found.add(node.name)
                return
            case (
                ast.Lambda() | ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp()
            ):
                return
            case ast.Import() | ast.ImportFrom():
                for alias in node.names:
                    found.add(alias.asname or alias.name.split(".")[0])
                return
            case ast.Name(ctx=ast.Store() | ast.Del()):
                found.add(node.id)
            case ast.ExceptHandler(name=str() as name) | ast.MatchAs(name=str() as name):
                found.add(name)
            case ast.MatchStar(name=str() as name):
                found.add(name)
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in stmts:
        visit(stmt)
    return found


def _all_names(tree: ast.AST) -> set[str]:
    """Every identifier used as a name anywhere (loads, stores, defs, parameters)."""
    names: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case ast.Name():
                names.add(node.id)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                names.add(node.name)
            case ast.arg():
                names.add(node.arg)
    return names


def _scope_binds(node: ast.AST, name: str) -> bool:
    """Whether the function / lambda / class / comprehension `node` binds `name` locally."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
            args = node.args
            params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
            if any(a is not None and a.arg == name for a in params):
                return True
            if isinstance(node, ast.Lambda):
                return False
            declared = {
                n
                for s in ast.walk(node)
                if isinstance(s, (ast.Global, ast.Nonlocal))
                for n in s.names
            }
            return name in _bindings(node.body) and name not in declared
        case ast.ClassDef():
            return name in _bindings(node.body)
        case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
            return any(name in _bindings([ast.Expr(g.target)]) for g in node.generators)
    return False


def _other_bindings(tree: ast.AST) -> set[str]:
    """Names bound by imports, `except ... as`, `match` or `global` / `nonlocal`.

    `_rename` leaves them alone (it only rewrites names and `def` / `class` statements).
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case ast.Import() | ast.ImportFrom():
                names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
            case ast.ExceptHandler(name=str() as name) | ast.MatchAs(name=str() as name):
                names.add(name)
            case ast.MatchStar(name=str() as name) | ast.MatchMapping(rest=str() as name):
                names.add(name)
            case ast.Global() | ast.Nonlocal():
                names.update(node.names)
    return names


type Occurrence = tuple[int, int, int, str, bool]
"""(line index, start, end column in characters, name, is a load)."""


def _occurrences(code: str, names: Iterable[str]) -> list[Occurrence]:
    """Where the module-level `names` occur in `code` (not where a nested scope rebinds them).

    Names, and the names of `def` / `class` statements; a function, lambda, class or
    comprehension that binds the same name hides it inside (its defaults, decorators and
    annotations, and a comprehension's first iterable, belong to the enclosing scope).
    """
    wanted = set(names)
    tree = ast.parse(code)
    lines = code.split("\n")
    found: list[Occurrence] = []

    def char_col(lineno: int, byte_col: int) -> int:
        return len(lines[lineno - 1].encode()[:byte_col].decode())

    def visit(node: ast.AST, shadowed: frozenset[str]) -> None:
        if isinstance(node, ast.Name):
            if node.id in wanted and node.id not in shadowed:
                start = char_col(node.lineno, node.col_offset)
                load = isinstance(node.ctx, ast.Load)
                found.append((node.lineno - 1, start, start + len(node.id), node.id, load))
            return
        if not isinstance(node, (*_SCOPES, *_COMPREHENSIONS)):
            for child in ast.iter_child_nodes(node):
                visit(child, shadowed)
            return
        inner = shadowed | {n for n in wanted if _scope_binds(node, n)}
        outer: list[ast.AST] = []
        body: list[ast.AST] = []
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                if node.name in wanted and node.name not in shadowed:
                    line = lines[node.lineno - 1]
                    start = char_col(node.lineno, node.col_offset)
                    pattern = rf"(?:async\s+)?(?:def|class)\s+({re.escape(node.name)})\b"
                    if match_ := re.compile(pattern).search(line, start):
                        span = match_.span(1)
                        found.append((node.lineno - 1, *span, node.name, False))
                outer += node.decorator_list
                if isinstance(node, ast.ClassDef):
                    outer += [*node.bases, *node.keywords]
                else:
                    outer += _signature_parts(node.args)
                    if node.returns is not None:
                        outer.append(node.returns)
                body = list(node.body)
            case ast.Lambda():
                outer = _signature_parts(node.args)
                body = [node.body]
            case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                first, *rest = node.generators
                outer = [first.iter]
                body = [first.target, *first.ifs]
                for gen in rest:
                    body += [gen.target, gen.iter, *gen.ifs]
                if isinstance(node, ast.DictComp):
                    body += [v for v in (node.key, node.value) if v is not None]
                else:
                    body.append(node.elt)
        for child in outer:
            visit(child, shadowed)
        for child in body:
            visit(child, inner)

    visit(tree, frozenset())
    return found


def _signature_parts(args: ast.arguments) -> list[ast.AST]:
    """Defaults and annotations of a signature (evaluated in the enclosing scope)."""
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    annotations = [a.annotation for a in params if a is not None and a.annotation is not None]
    return [*args.defaults, *(d for d in args.kw_defaults if d is not None), *annotations]


def _rename(code: str, renames: Mapping[str, str]) -> str:
    """`code` with the module-level names in `renames` renamed (see `_occurrences`).

    Token-exact: only the names change, formatting and comments stay. Names some
    statement binds other than by assignment or `def` (`_other_bindings`) stay as they are.
    """
    if not renames:
        return code
    skip = _other_bindings(ast.parse(code))
    wanted = {old: new for old, new in renames.items() if old not in skip}
    lines = code.split("\n")
    for index, start, end, name, _load in sorted(_occurrences(code, wanted), reverse=True):
        line = lines[index]
        lines[index] = line[:start] + wanted[name] + line[end:]
    return "\n".join(lines)


# --- cells ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Cell:
    """One notebook cell: the imports, or one step."""

    kind: Literal["imports", "step"]
    code: str
    """The code without the `# label` line (imports: the import lines)."""
    node_id: str = ""
    label: str = ""
    """The step's name, else its op's title (one line)."""
    comment: str | None = None
    defines: tuple[str, ...] = ()
    """The variable the step assigns (imports: the imported names)."""
    uses: tuple[str, ...] = ()
    """Its parents' variables and the imported names it reads."""
    locals: tuple[str, ...] = ()
    """Other names its code binds at the top level (loop variables, helper functions)."""


def cells(
    nodes: Mapping[str, Node], registry: Registry[type[Op]], targets: Iterable[str] | None = None
) -> list[Cell]:
    """The notebook cells computing `targets` (default: every node; parents first)."""
    header, blocks = codegen.blocks(nodes, registry, targets, unique=True)
    imports = "\n".join(header)
    imported = _bindings(ast.parse(imports).body)
    result = [Cell("imports", imports, defines=tuple(sorted(imported)))]
    for block in blocks:
        node = nodes[block.node_id]
        bound = _bindings(ast.parse(block.code).body)
        reads = {name for *_, name, load in _occurrences(block.code, imported) if load}
        uses = dict.fromkeys(block.inputs) | dict.fromkeys(sorted(reads - bound))
        result.append(
            Cell(
                "step",
                block.code,
                node.id,
                block.label,
                node.comment or None,
                (block.output,),
                tuple(uses),
                tuple(sorted(bound - {block.output})),
            )
        )
    return result


# --- marimo -----------------------------------------------------------------------------


def _returns(names: Sequence[str]) -> str:
    if not names:
        return "return"
    if len(names) == 1:
        return f"return ({names[0]},)"
    return f"return {', '.join(names)}"


def _marimo_cell(code: str, uses: Iterable[str], defines: Sequence[str]) -> str:
    params = ", ".join(sorted(uses))
    return f"@app.cell\ndef _({params}):\n{indent_body(code)}\n{INDENT}{_returns(defines)}"


def _md_cell(text: str) -> str:
    """A marimo markdown cell (written like marimo does: the text on its own lines)."""
    if '"""' not in text:
        literal = f'r"""\n{text}\n"""'
    elif "'''" not in text:
        literal = f"r'''\n{text}\n'''"
    else:  # both kinds of triple quotes: escapes
        escaped = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
        literal = f'"""\n{escaped}\n"""'
    body = textwrap.indent(f"mo.md({literal})", INDENT)
    return f"@app.cell\ndef _(mo):\n{body}\n{INDENT}return"


def to_marimo(cell_list: Sequence[Cell]) -> str:
    """A marimo notebook (`.py`) of the cells (see the module docstring)."""
    with_md = any(c.kind == "step" and c.comment for c in cell_list)
    parts: list[str] = []
    for cell in cell_list:
        if cell.kind == "imports":
            imports = [line for line in cell.code.split("\n") if line]
            defines = list(cell.defines)
            if with_md:
                imports.insert(0, MARIMO_IMPORT)
                defines = sorted({*defines, "mo"})
            if imports:
                parts.append(_marimo_cell("\n".join(imports), (), defines))
            continue
        if cell.comment:
            parts.append(_md_cell(cell.comment))
        local = {name: f"_{name}" for name in cell.locals if not name.startswith("_")}
        code = _rename(cell.code, local)
        var = cell.defines[0]
        parts.append(_marimo_cell(f"# {cell.label}\n{code}\n{var}", cell.uses, cell.defines))
    body = "\n\n\n".join(parts)
    return (
        f'import marimo\n\n__generated_with = "{MARIMO_VERSION}"\napp = marimo.App()\n\n\n'
        f"{body}\n\n\n"
        'if __name__ == "__main__":\n    app.run()\n'
    )


# --- Jupyter ----------------------------------------------------------------------------


def _source(text: str) -> list[str]:
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def to_ipynb(cell_list: Sequence[Cell]) -> str:
    """A Jupyter notebook (nbformat 4.5 JSON) of the cells (see the module docstring)."""
    out: list[dict[str, object]] = []

    def code_cell(cell_id: str, text: str) -> None:
        out.append({
            "cell_type": "code",
            "execution_count": None,
            "id": cell_id,
            "metadata": {},
            "outputs": [],
            "source": _source(text),
        })

    for cell in cell_list:
        if cell.kind == "imports":
            if cell.code:
                code_cell("imports", cell.code)
            continue
        md = f"## {cell.label}" + (f"\n\n{cell.comment}" if cell.comment else "")
        out.append({
            "cell_type": "markdown",
            "id": f"{cell.node_id}-md",
            "metadata": {},
            "source": _source(md),
        })
        code_cell(cell.node_id, f"{cell.code}\n{cell.defines[0]}")
    notebook = {
        "cells": out,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


# --- reading ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceCell:
    """A cell read from a notebook file."""

    kind: Literal["code", "markdown"]
    text: str
    number: int
    """Position in the file (1-based, markdown cells counted)."""
    label: str | None = None
    """A title the file gives the cell (py:percent `# %% title`)."""


_MARIMO_RE = re.compile(r"^\w+\s*=\s*marimo\.App\(", re.MULTILINE)
_PERCENT_RE = re.compile(r"^# %%(.*)$", re.MULTILINE)
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
_MAGIC_RE = re.compile(r"^[%!].*$", re.MULTILINE)


def _percent_starts(text: str) -> list[int]:
    """0-based line indices of `# %%` markers outside multi-line strings."""
    lines = text.split("\n")
    inside = _string_lines(text)
    return [i for i, line in enumerate(lines) if (i + 1) not in inside and _PERCENT_RE.match(line)]


def detect(text: str, suffix: str = ".py") -> Format:
    """The notebook format of a file's text (`suffix`: its extension)."""
    if suffix.lower() == ".ipynb":
        return "ipynb"
    if _MARIMO_RE.search(text):
        return "marimo"
    if _percent_starts(text):
        return "percent"
    return "script"


def _is_cell_decorator(node: ast.expr, names: Iterable[str]) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    return (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "app"
        and target.attr in names
    )


def _md_text(stmts: Sequence[ast.stmt]) -> str | None:
    """The text of a marimo markdown cell (`mo.md("...")`), else None."""
    if not (len(stmts) == 1 and isinstance(expr := stmts[0], ast.Expr)):
        return None
    call = expr.value
    if (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "md"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "mo"
        and len(call.args) == 1
        and not call.keywords
        and isinstance(arg := call.args[0], ast.Constant)
        and isinstance(arg.value, str)
    ):
        return textwrap.dedent(arg.value).strip("\n")
    return None


def _body_text(
    text: str, lines: Sequence[str], func: ast.FunctionDef | ast.AsyncFunctionDef
) -> str:
    """The cell code of a marimo cell function: its body without the final `return`."""
    body = list(func.body)
    if isinstance(body[-1], ast.Return):
        body.pop()
    if not body:
        return ""
    first = min([body[0].lineno, *(d.lineno for d in getattr(body[0], "decorator_list", ()))])
    if first == func.lineno:  # `def _(df): df2 = df.head(); return (df2,)` on one line
        return "\n".join(ast.get_source_segment(text, stmt) or "" for stmt in body)
    end = body[-1].end_lineno or body[-1].lineno
    margin = body[0].col_offset
    start = first
    while start - 1 > func.lineno:  # comment lines at the top of the body
        line = lines[start - 2]
        stripped = line.lstrip()
        if stripped and not (stripped.startswith("#") and len(line) - len(stripped) >= margin):
            break
        start -= 1
    return dedent_body("\n".join(lines[start - 1 : end])).strip("\n")


BUILTINS = frozenset(dir(builtins))


def _try_parse(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def read_marimo(text: str) -> list[SourceCell]:
    """The cells of a marimo notebook, its `_` locals renamed back where that is safe.

    `_x` becomes `x` unless a cell defines `x` at its top level, the cell itself uses `x`
    anywhere, or `x` is a builtin.
    """
    try:
        module = ast.parse(text)
    except SyntaxError as e:
        raise NotebookError(f"line {e.lineno}: {e.msg}") from e
    lines = text.split("\n")
    raw: list[tuple[str, str]] = []
    for stmt in module.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            _is_cell_decorator(d, ("cell",)) for d in stmt.decorator_list
        ):
            body = stmt.body[:-1] if isinstance(stmt.body[-1], ast.Return) else stmt.body
            md = _md_text(body)
            raw.append(
                ("markdown", md) if md is not None else ("code", _body_text(text, lines, stmt))
            )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and any(
            _is_cell_decorator(d, ("function", "class_definition")) for d in stmt.decorator_list
        ):
            start = stmt.lineno  # without the decorator
            raw.append(("code", "\n".join(lines[start - 1 : stmt.end_lineno])))
    # marimo's cell-local names (`_name`): back to `name` unless that name is used anywhere
    # (a cell with `await` or an early `return` is no module: the parser reports it)
    trees = [_try_parse(code) if kind == "code" else None for kind, code in raw]
    globals_ = set().union(*(_bindings(t.body) for t in trees if t is not None))
    result = []
    for number, ((kind, code), tree) in enumerate(zip(raw, trees, strict=True), 1):
        if tree is not None:
            taken = globals_ | _all_names(tree) | BUILTINS
            renames = {
                name: name[1:]
                for name in _bindings(tree.body)
                if name.startswith("_")
                and not name.startswith("__")
                and name[1:].isidentifier()
                and not keyword.iskeyword(name[1:])
                and name[1:] not in taken
            }
            code = _rename(code, renames)
        result.append(SourceCell(kind, code, number))  # ty: ignore[invalid-argument-type]
    return result


def _drop_magics(code: str) -> str:
    """`code` without IPython `%` / `!` lines (lines inside multi-line strings stay)."""
    lines = code.split("\n")
    magic = [i for i, line in enumerate(lines, 1) if _MAGIC_RE.match(line)]
    if not magic:
        return code
    inside = _string_lines(code)  # tokenize reads `!` / `%` lines as operators
    if not inside:  # it did not: without them
        inside = _string_lines("\n".join("" if i in magic else ln for i, ln in enumerate(lines, 1)))
    return "\n".join(line for i, line in enumerate(lines, 1) if i not in magic or i in inside)


def read_ipynb(text: str) -> list[SourceCell]:
    """The code and markdown cells of a Jupyter notebook (IPython `%` / `!` lines dropped)."""
    try:
        data = json.loads(text)
        notebook_cells = data["cells"]
        if not isinstance(notebook_cells, list):
            raise TypeError("'cells' must be a list")  # noqa: TRY301
    except (ValueError, KeyError, TypeError) as e:
        raise NotebookError(f"not a Jupyter notebook: {e}") from e
    result = []
    for number, cell in enumerate(notebook_cells, 1):
        if not isinstance(cell, dict):
            continue
        source = cell.get("source", "")
        text_ = "".join(source) if isinstance(source, list) else str(source)
        match cell.get("cell_type"):
            case "code":
                result.append(SourceCell("code", _drop_magics(text_), number))
            case "markdown":
                result.append(SourceCell("markdown", text_, number))
    return result


def read_percent(text: str) -> list[SourceCell]:
    """The cells of a py:percent script (`# %%` / `# %% [markdown]`; a title names the cell)."""
    result: list[SourceCell] = []
    lines = text.split("\n")
    starts = _percent_starts(text)
    if not starts or starts[0] > 0:
        starts.insert(0, -1)  # code before the first marker
    for number, (begin, end) in enumerate(zip(starts, [*starts[1:], len(lines)], strict=True), 1):
        header = lines[begin] if begin >= 0 else "# %%"
        body = lines[begin + 1 : end]
        title = header[4:].strip()
        if re.search(r"\[(markdown|md)\]", title):
            md = [re.sub(r"^# ?", "", line) if line.startswith("#") else line for line in body]
            result.append(SourceCell("markdown", "\n".join(md).strip("\n"), number))
            continue
        label = re.sub(r"\[[^\]]*\]", "", title).strip() or None
        result.append(SourceCell("code", "\n".join(body), number, label))
    return result


def read(text: str, suffix: str = ".py", fmt: Format | None = None) -> list[SourceCell]:
    """The cells of a notebook file (format detected unless given; a plain script: one cell)."""
    match fmt or detect(text, suffix):
        case "marimo":
            return read_marimo(text)
        case "ipynb":
            return read_ipynb(text)
        case "percent":
            return read_percent(text)
        case _:
            return [SourceCell("code", text, 1)]


@dataclass(frozen=True, slots=True)
class ImportedStep:
    record: OpRecord
    parents: tuple[int, ...]
    """Indexes into the list of imported steps."""
    name: str | None
    comment: str | None


DISPLAY_METHODS = frozenset({
    "head", "tail", "sample", "describe", "info", "plot", "hist", "boxplot", "value_counts",
    "nunique", "count", "corr", "cov", "isna", "isnull", "memory_usage", "show",
})  # fmt: skip


def _shows_value(stmt: ast.stmt) -> bool:
    """Whether `stmt` is an expression that only shows a value at the end of a cell.

    A name, attribute or subscript (`df`, `df.shape`), `display(...)`, or a call of a
    method that only looks at a table (`df.head()`, `df.describe()`: `DISPLAY_METHODS`).
    Other calls (`df.insert(...)`, `print(df)`, `df.to_csv(...)`) stay code.
    """
    if not isinstance(stmt, ast.Expr):
        return False
    value = stmt.value
    if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript)):
        return True
    if not isinstance(value, ast.Call):
        return False
    func = value.func
    if isinstance(func, ast.Name):
        return func.id == "display"
    return (
        isinstance(func, ast.Attribute)
        and func.attr in DISPLAY_METHODS
        and not any(kw.arg == "inplace" for kw in value.keywords)
    )


def _clean_code(text: str) -> str:
    """A code cell's statements: leading imports and final `_shows_value` expressions dropped.

    Only those statements are cut (not their whole lines: `df = df.head(); df`); a cell left
    with comments only is empty.
    """
    text = text.strip("\n")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text  # the parser reports it with the cell's line number
    body = list(tree.body)
    drop: list[ast.stmt] = []
    while body and isinstance(body[0], (ast.Import, ast.ImportFrom)):
        drop.append(body.pop(0))
    while body and _shows_value(body[-1]):
        drop.append(body.pop())  # no step
    if not body:
        return ""
    lines = text.split("\n")
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode()) + 1)
    data = text.encode()
    for stmt in sorted(drop, key=lambda s: (s.lineno, s.col_offset), reverse=True):
        begin = offsets[stmt.lineno - 1] + stmt.col_offset
        stop = offsets[(stmt.end_lineno or stmt.lineno) - 1] + (stmt.end_col_offset or 0)
        rest = data[stop:]
        stripped = rest.lstrip(b" \t")  # a `;` after the statement goes with it
        if stripped.startswith(b";"):
            rest = stripped[1:].lstrip(b" \t")
        head = data[:begin]
        if head.rstrip(b" \t").endswith(b";"):  # `x = 1; df`: the `;` before it too
            head = head.rstrip(b" \t")[:-1]
        data = head + rest
    kept = [line.rstrip() for line in data.decode().split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip("\n")


def _markdown_parts(text: str) -> tuple[str | None, str | None]:
    """(heading, other text) of a markdown cell; a heading only on its first line."""
    lines = text.strip("\n").split("\n")
    if lines and (found := _HEADING_RE.match(lines[0].strip())):
        rest = "\n".join(lines[1:]).strip("\n")
        return found.group(1), rest or None
    return None, text.strip("\n") or None


def parse(
    text: str, registry: Registry[type[Op]], suffix: str = ".py", fmt: Format | None = None
) -> list[ImportedStep]:
    """The steps of a notebook (or script) file's text; see the module docstring.

    Raises `NotebookError` (with the cell number) for code the parser rejects.
    """
    fmt = fmt or detect(text, suffix)
    source = read(text, suffix, fmt)
    parts: list[str] = []
    ranges: list[tuple[int, int, SourceCell, str | None]] = []
    line = 1
    label: str | None = None
    comments: list[str] = []
    for cell in source:
        if cell.kind == "markdown":
            if fmt == "marimo":  # marimo: the label is in the code, markdown = the comment
                heading, rest = None, cell.text.strip("\n") or None
            else:
                heading, rest = _markdown_parts(cell.text)
            label = heading or label
            comments += [rest] if rest else []
            continue
        code = _clean_code(cell.text)
        if not code.strip():
            continue
        title = cell.label or label
        if title:
            code = f"# {' '.join(title.splitlines())}\n{code}"
        n_lines = code.count("\n") + 1
        ranges.append((line, line + n_lines - 1, cell, "\n\n".join(comments) or None))
        parts.append(code)
        line += n_lines + 1
        label, comments = None, []
    script = "\n\n".join(parts) + "\n"
    try:
        parsed = parser.parse(script, registry)
    except parser.ParseError as e:
        for first, last, cell, _comment in ranges:
            if e.lineno is not None and first <= e.lineno <= last:
                msg = f"cell {cell.number}, line {e.lineno - first + 1}: {e.message}"
                raise NotebookError(msg) from e
        raise NotebookError(e.message) from e
    result: list[ImportedStep] = []
    seen: set[int] = set()
    for step in parsed.steps:
        comment = None
        for index, (first, last, _cell, cell_comment) in enumerate(ranges):
            if first <= step.lineno <= last:
                if index not in seen:
                    seen.add(index)
                    comment = cell_comment
                break
        result.append(ImportedStep(step.record, step.parents, step.name, comment))
    return result


def add_steps(steps: Sequence[ImportedStep]) -> list[edits.AddStep]:
    """The edits adding imported steps (new ids; `edits.apply_all` them)."""
    from datacook.engine.node import new_id

    ids = [new_id() for _ in steps]
    return [
        edits.AddStep(
            step.record, tuple(ids[i] for i in step.parents), ids[n], step.name, step.comment
        )
        for n, step in enumerate(steps)
    ]
