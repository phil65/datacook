"""Parse a script back into op records (the code view's edit path).

Statements produced by `codegen` are recognised by the ops' `from_code`. The script is read
in blocks separated by blank lines (codegen writes one step per block). A block whose
statements are all recognised becomes one step per statement; any other block becomes one
`CustomCode` step working on the variable `df` (with the comment lines in and right after
the block; the first comment line of a block is the step's label). Plain aliases (`a = b`,
`a = b.copy(deep=False)`) only rebind names. Custom code on a branch variable (or with blank
lines, or only comments) is generated as `def custom_step(df): ...` +
`out = custom_step(var.copy(deep=False))` and parsed back. Leading imports are skipped, and so
are the plot blocks of an exported script (`# Plot: ...` blocks and the final `plt.show()`;
the plots themselves are not read back).
"""

import ast
from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING

import pydantic

from datacook import i18n
from datacook.engine.ops import Match, OpRecord, base
from datacook.engine.ops.code import FUNCTION, VAR, CustomCode, dedent_body


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from datacook.engine.ops import Op
    from datacook.engine.registry import Registry


_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_MUTATING_METHODS = frozenset({"insert", "pop", "update"})


def _split_lines(text: str) -> list[str]:
    """Split `text` on Python line endings only (not U+2028, form feed, ...)."""
    if not text:
        return []
    lines = _LINE_BREAK.split(text)
    if lines[-1] == "":
        lines.pop()
    return lines


def _target_root(node: ast.expr) -> str | None:
    """Root variable name of a subscript or attribute target (`x[...]` / `x.loc[...]`)."""
    if not isinstance(node, (ast.Subscript, ast.Attribute)):
        return None
    cur: ast.expr = node.value
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _stmt_bindings(stmt: ast.stmt) -> set[str]:
    """Names bound at module level by `stmt`."""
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
            case ast.MatchStar(name=str() as name) | ast.MatchMapping(rest=str() as name):
                found.add(name)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(stmt)
    return found


def _stmt_loads(stmt: ast.stmt) -> list[str]:
    """Names loaded in `stmt` (in order, skipping names bound locally in nested scopes)."""
    loaded: list[str] = []

    def visit(node: ast.AST, shadowed: frozenset[str]) -> None:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in shadowed:
                loaded.append(node.id)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            params = [
                a.arg
                for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
                if a is not None
            ]
            for d in (*args.defaults, *(x for x in args.kw_defaults if x is not None)):
                visit(d, shadowed)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    visit(dec, shadowed)
                local = set(params)
                for s in node.body:
                    local |= _stmt_bindings(s)
                inner = shadowed | local
                for s in node.body:
                    visit(s, inner)
            else:
                visit(node.body, shadowed | set(params))
            return
        if isinstance(node, ast.ClassDef):
            for base_expr in (*node.bases, *node.decorator_list):
                visit(base_expr, shadowed)
            for kw in node.keywords:
                visit(kw.value, shadowed)
            local = set().union(*(_stmt_bindings(s) for s in node.body))
            inner = shadowed | local
            for s in node.body:
                visit(s, inner)
            return
        if isinstance(node, _COMPREHENSIONS):
            inner = set(shadowed)
            for gen in node.generators:
                visit(gen.iter, frozenset(inner))
                inner |= _stmt_bindings(ast.Expr(gen.target))
                for cond in gen.ifs:
                    visit(cond, frozenset(inner))
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, ast.comprehension):
                    visit(child, frozenset(inner))
            return
        for child in ast.iter_child_nodes(node):
            visit(child, shadowed)

    visit(stmt, frozenset())
    return loaded


def _stmt_mutations(stmt: ast.stmt) -> set[str]:
    """Variables modified in place by `stmt` (outside nested scopes)."""
    mutated: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, _SCOPES):
            return
        match node:
            case ast.Assign(targets=targets):
                for t in targets:
                    if (root := _target_root(t)) is not None:
                        mutated.add(root)
            case ast.AugAssign(target=target) | ast.AnnAssign(target=target):
                if (root := _target_root(target)) is not None:
                    mutated.add(root)
            case ast.Delete(targets=targets):
                for t in targets:
                    if (root := _target_root(t)) is not None:
                        mutated.add(root)
            case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr=attr), keywords=kws):
                if attr in _MUTATING_METHODS or any(
                    kw.arg == "inplace"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in kws
                ):
                    mutated.add(name)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(stmt)
    return mutated


def _block_io(
    block: Sequence[ast.stmt], bound: Mapping[str, int]
) -> tuple[list[str], set[str], list[str]]:
    """Analyze a custom block: `(reads_from_bound, mutated_in_place, assigned_names)`."""
    reads: list[str] = []
    mutated: set[str] = set()
    assigned: list[str] = []
    assigned_so_far: set[str] = set()
    for stmt in block:
        for name in _stmt_loads(stmt):
            if name in bound and name not in assigned_so_far and name not in reads:
                reads.append(name)
        for name in _stmt_mutations(stmt):
            if name in bound and name not in assigned_so_far:
                if name not in reads:
                    reads.append(name)
                mutated.add(name)
        # Plain top-level variable assignments (in order of last assignment)
        plain_targets: list[str] = []
        match stmt:
            case ast.Assign(targets=targets):
                plain_targets = [t.id for t in targets if isinstance(t, ast.Name)]
            case ast.AugAssign(target=ast.Name(id=name)) | ast.AnnAssign(target=ast.Name(id=name)):
                plain_targets = [name]
        for name in plain_targets:
            if name in assigned:
                assigned.remove(name)
            assigned.append(name)
        assigned_so_far |= _stmt_bindings(stmt)
    return reads, mutated, assigned


class ParseError(ValueError):
    def __init__(self, message: str, lineno: int | None = None) -> None:
        self.message = message
        self.lineno = lineno
        super().__init__(f"line {lineno}: {message}" if lineno else message)


@dataclass(frozen=True, slots=True)
class Step:
    record: OpRecord
    parents: tuple[int, ...]
    """Indexes into `ParsedScript.steps`; negative: `-1 - i` = the i-th pre-bound input."""
    output: str
    name: str | None
    lineno: int
    end_lineno: int


@dataclass(slots=True)
class ParsedScript:
    steps: list[Step] = field(default_factory=list)
    variables: dict[str, int] = field(default_factory=dict)
    """Variable name -> step index at the end of the script."""

    @property
    def records(self) -> list[OpRecord]:
        return [s.record for s in self.steps]


def _start(stmt: ast.stmt) -> int:
    """First line of `stmt`, including its decorators."""
    decorators = getattr(stmt, "decorator_list", ())
    return min([stmt.lineno, *(d.lineno for d in decorators)])


def _uncopy(value: ast.expr) -> ast.expr:
    """`x` for `x.copy(deep=...)`, else `value`."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "copy"
        and not value.args
        and all(kw.arg == "deep" for kw in value.keywords)
    ):
        return value.func.value
    return value


def _alias(stmt: ast.stmt, bound: dict[str, int]) -> tuple[str, str] | None:
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return None
    value = _uncopy(stmt.value)
    if isinstance(value, ast.Name) and value.id in bound:
        return stmt.targets[0].id, value.id
    return None


def parse(
    text: str,
    registry: Registry[type[Op]],
    inputs: Sequence[str] = (),
) -> ParsedScript:
    """Parse `text`; `inputs` are variable names bound before the script starts."""
    try:
        module = ast.parse(text)
    except SyntaxError as e:
        raise ParseError(e.msg, e.lineno) from e
    lines = _split_lines(text)
    ops = list(registry)
    result = ParsedScript()
    bound: dict[str, int] = {name: -1 - i for i, name in enumerate(inputs)}

    def comment_above(lineno: int) -> str | None:
        """`label` if line lineno-1 is `# label` and starts a block (blank line before)."""
        idx = lineno - 2
        if idx < 0 or not lines[idx].lstrip().startswith("#"):
            return None
        if idx > 0 and lines[idx - 1].strip():
            return None
        return lines[idx].lstrip()[1:].strip() or None

    def step_name(label: str | None, op: type[Op]) -> str | None:
        if (
            label is None
            or label == str(op.title)
            or label in i18n.all_translations(op.title.msgid)
        ):
            return None
        return label

    def is_comment(lineno: int) -> bool:
        return lines[lineno - 1].lstrip().startswith("#")

    def custom(block: list[ast.stmt]) -> None:
        first, last = block[0], block[-1]
        reads, mutated, assigned = _block_io(block, bound)
        if len(reads) > 1:
            names = ", ".join(repr(n) for n in reads)
            msg = f"cannot import custom code using multiple tables ({names})"
            raise ParseError(msg, first.lineno)
        if len(reads) == 1:
            input_var = reads[0]
            if input_var in assigned or input_var in mutated:
                output = input_var
            elif assigned:
                output = assigned[-1]
            else:
                output = input_var
        elif VAR in bound:
            input_var = VAR
            output = VAR
        else:
            msg = f"statement not understood, and there is no {VAR!r} to run it on as custom code"
            raise ParseError(msg, first.lineno)
        # the code: the block with the comment lines right above it (but the first one after
        # a blank line, the label) and right after it (up to a blank line)
        start, end = _start(first), last.end_lineno or last.lineno
        while start > 1 and is_comment(start - 1):
            start -= 1
        label = None
        if start < _start(first) and (start == 1 or not lines[start - 2].strip()):
            label = lines[start - 1].lstrip()[1:].strip() or None
            start += 1
        while end < len(lines) and is_comment(end + 1):
            end += 1
        code = "\n".join(lines[start - 1 : end])
        if input_var != VAR or output != VAR:
            parts = []
            if input_var != VAR:
                parts.append(f"{input_var} = {VAR}")
            parts.append(code)
            if output == input_var and input_var != VAR:
                parts.append(f"{VAR} = {input_var}")
            elif output != input_var:
                fallback = input_var if input_var != VAR else VAR
                parts.append(
                    f"{VAR} = {output} if isinstance({output}, pd.DataFrame) else {fallback}"
                )
            code = "\n".join(parts)
        record = OpRecord(CustomCode.id, CustomCode.Params(code=code))
        name = step_name(label, CustomCode)
        result.steps.append(Step(record, (bound[input_var],), output, name, start, end))
        for stale in assigned:
            if stale != output and stale in bound:
                del bound[stale]
        bound[output] = len(result.steps) - 1

    def recognise(stmt: ast.stmt, scope: dict[str, int]) -> tuple[type[Op], Match] | None:
        # an op rejecting the arguments may just be the wrong op for a call that several
        # ops generate (`df.sort_values(...)`): report the error only if no op matches
        error: ParseError | None = None
        for op in ops:
            try:
                found = op.from_code(stmt, scope)
            except (ValueError, TypeError, pydantic.ValidationError) as e:
                if error is None:
                    error = ParseError(f"{op.id}: {e}", stmt.lineno)
                    error.__cause__ = e
                continue
            if found is not None:
                if not op.takes(len(found.inputs)):
                    raise ParseError(f"{op.id} needs {op.inputs_text()} input(s)", stmt.lineno)
                return op, found
        if error is not None:
            raise error
        return None

    def recognise_block(
        block: list[ast.stmt], scope: dict[str, int]
    ) -> tuple[type[Op], Match] | None:
        error: ParseError | None = None
        for op in ops:
            try:
                found = op.from_block(block, scope)
            except (ValueError, TypeError, pydantic.ValidationError) as e:
                if error is None:
                    error = ParseError(f"{op.id}: {e}", block[0].lineno)
                    error.__cause__ = e
                continue
            if found is not None:
                if not op.takes(len(found.inputs)):
                    raise ParseError(f"{op.id} needs {op.inputs_text()} input(s)", block[0].lineno)
                return op, found
        if error is not None:
            raise error
        return None

    def custom_function(block: list[ast.stmt]) -> bool:
        """`def custom_step(df): ... return df` + `out = custom_step(var.copy(deep=False))`.

        The codegen form (`CustomCode.to_code`); the body is every line between the `def`
        line and the final `return df`, comments included.
        """
        if len(block) != 2:  # noqa: PLR2004
            return False
        func, call = block
        assign = base.assignment(call)
        if not (
            isinstance(func, ast.FunctionDef)
            and func.name == FUNCTION
            and not func.decorator_list
            and lines[func.lineno - 1].strip() == f"def {FUNCTION}({VAR}):"
            and isinstance(ret := func.body[-1], ast.Return)
            and isinstance(ret.value, ast.Name)
            and ret.value.id == VAR
            and assign is not None
            and isinstance(value := assign[1], ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == FUNCTION
            and len(value.args) == 1
            and not value.keywords
            and isinstance(arg := _uncopy(value.args[0]), ast.Name)
            and arg.id in bound
        ):
            return False
        code = dedent_body("\n".join(lines[func.lineno : ret.lineno - 1])).strip("\n")
        if not code.strip():
            return False
        record = OpRecord(CustomCode.id, CustomCode.Params(code=code))
        name = step_name(comment_above(func.lineno), CustomCode)
        lineno, end_lineno = func.lineno, call.end_lineno or call.lineno
        result.steps.append(Step(record, (bound[arg.id],), assign[0], name, lineno, end_lineno))
        bound[assign[0]] = len(result.steps) - 1
        return True

    def is_plot(block: list[ast.stmt]) -> bool:
        """A `# Plot: <title>` block or the final `plt.show()` (codegen with plots)."""
        first = ast.unparse(block[0])
        label = comment_above(block[0].lineno)
        if label is not None and label.startswith("Plot: ") and "plt." in first:
            return True
        return len(block) == 1 and first == "plt.show()"

    def process(block: list[ast.stmt]) -> None:
        if is_plot(block):
            return
        if custom_function(block):
            return
        if len(block) > 1 and (block_match := recognise_block(block, bound)) is not None:
            op, found = block_match
            first, last = block[0], block[-1]
            step = Step(
                OpRecord(op.id, found.params),
                tuple(bound[v] for v in found.inputs),
                found.output,
                step_name(comment_above(first.lineno), op),
                first.lineno,
                last.end_lineno or last.lineno,
            )
            result.steps.append(step)
            bound[found.output] = len(result.steps) - 1
            return
        # dry run: are all statements aliases or recognised ops?
        scope = dict(bound)
        plan: list[tuple[ast.stmt, tuple[type[Op], Match] | None]] = []
        for stmt in block:
            alias = _alias(stmt, scope)
            if alias is not None:
                scope[alias[0]] = scope[alias[1]]
                plan.append((stmt, None))
                continue
            match = recognise(stmt, scope)
            if match is None:
                custom(block)
                return
            scope[match[1].output] = 0
            plan.append((stmt, match))
        for stmt, match in plan:
            if match is None:
                alias = _alias(stmt, bound)
                assert alias is not None
                bound[alias[0]] = bound[alias[1]]
                continue
            op, found = match
            step = Step(
                OpRecord(op.id, found.params),
                tuple(bound[v] for v in found.inputs),
                found.output,
                step_name(comment_above(stmt.lineno), op),
                stmt.lineno,
                stmt.end_lineno or stmt.lineno,
            )
            result.steps.append(step)
            bound[found.output] = len(result.steps) - 1

    body = list(module.body)
    while body and isinstance(body[0], (ast.Import, ast.ImportFrom)):
        body.pop(0)
    # blocks: separated by blank lines (codegen writes one step per block)
    block: list[ast.stmt] = []
    for stmt in body:
        if block:
            prev_end = block[-1].end_lineno or block[-1].lineno
            start = _start(stmt)
            first_line = start - 1 if comment_above(start) else start
            gap = lines[prev_end : first_line - 1]
            if any(not line.strip() for line in gap):
                process(block)
                block = []
        block.append(stmt)
    if block:
        process(block)
    result.variables = {k: v for k, v in bound.items() if v >= 0}
    return result
