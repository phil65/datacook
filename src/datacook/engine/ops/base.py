"""Op base classes and op records.

An `Op` subclass is the behaviour (apply, code generation, code recognition) plus metadata;
an `OpRecord` (op id + frozen `Params` instance) is what a tree node stores and what project
files contain. Ops are stateless: all methods are classmethods taking the params.

Most ops are a single pandas call; `CallOp` derives `apply`, `to_code` and `from_call` from
one declaration (`method` / `function`, positional params), so execution and generated code
cannot drift. Ops working on selected columns derive from `ops.series.ColumnOp`.
"""

import ast
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar
lazy import copy
lazy import importlib
lazy import importlib.util
lazy import keyword
lazy import math

import pydantic
lazy import pandas as pd

from datacook.engine import categories
from datacook.i18n import N_, LazyText
lazy from datacook.engine import frames


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from datacook.engine.categories import Category
    from datacook.engine.frames import Backend, DtypeKind, Frame


MORE_OPTIONS = N_("More options")
"""`"section"` hint of the less used fields: the form folds them into one collapsible section
with this (translated) title."""


def _same_value(a: Any, b: Any) -> bool:
    """Typed equality so `0` / `False` and `1` / `True` (and `0` / `0.0`) are distinct."""
    if isinstance(a, (bool, int, float)) and isinstance(b, (bool, int, float)):
        return type(a) is type(b) and (a is b or a == b)  # the same nan is equal
    if isinstance(a, pydantic.BaseModel) and isinstance(b, pydantic.BaseModel):
        return type(a) is type(b) and all(
            _same_value(getattr(a, k), getattr(b, k)) for k in type(a).model_fields
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_same_value(x, y) for x, y in zip(a, b, strict=True))
        )
    return bool(a == b)


class Params(pydantic.BaseModel):
    """Base for op parameters: immutable, unknown keys rejected.

    Equal only with the same types: an edit from `0` to `False` is a change.
    """

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, pydantic.BaseModel):
            return NotImplemented
        return _same_value(self, other)


class NoParams(Params):
    pass


class OpError(Exception):
    """An op failed to apply (wraps the backend's exception)."""


class Op:
    """Base class for operations. Subclasses set the metadata class variables."""

    id: ClassVar[str]
    title: ClassVar[LazyText]
    description: ClassVar[LazyText] = LazyText("")  # no msgid: not in the catalog
    category: ClassVar[Category] = categories.GENERAL
    icon: ClassVar[str] = "mdi.function"
    Params: ClassVar[type[Params]] = NoParams
    n_inputs: ClassVar[int] = 1
    """Number of parent frames: 0 = source (reader), 2 = merge, ..."""
    variadic: ClassVar[bool] = False
    """`n_inputs` or more parent frames (concat)."""
    backend: ClassVar[Backend] = "pandas"
    imports: ClassVar[tuple[str, ...]] = ("import pandas as pd",)
    """Import lines the generated code needs."""
    requires: ClassVar[tuple[str, ...]] = ()
    """Importable modules needed at runtime (optional dependencies)."""
    extra: ClassVar[str | None] = None
    """The package extra that installs `requires`."""
    column_kinds: ClassVar[tuple[DtypeKind, ...] | None] = None
    """Kinds of columns (`frames.kind_of_dtype`) its column param takes; None: any (or
    derived: `SeriesOp.accessor`, a time column). See `column_target()`."""
    column_menu: ClassVar[bool] = True
    """Offer the op for one column (the app's column menu); False if one column makes no
    sense (correlations, combining columns)."""
    expression_param: ClassVar[str | None] = None
    """The param holding a pandas expression that `ops.expressions` checks (`query` /
    `eval`); a file's step whose expression fails the check loads as custom code
    (`engine.trust.record_from_file`)."""

    # --- execution -------------------------------------------------------------------
    @classmethod
    def apply(cls, params: Any, *inputs: Frame) -> Frame:
        raise NotImplementedError

    @classmethod
    def apply_head(cls, params: Any, n: int, *inputs: Frame) -> Frame | None:
        """The first `n` rows of `apply(params, *inputs)` without computing the rest, or None.

        For previews (`Session.evaluate(..., head=n)`), which show only the first rows. An
        implementation must be exact: the same values, dtypes, columns and index labels as
        `apply(...).head(n)`, and it may only skip work that cannot fail (an op that raises
        on a row after the head must raise here too, or return None). None (the default):
        the full op runs and its head is shown. The result is a head only: it is never a
        node's frame.

        Readers (no inputs) read only the start of their source (Parquet / Feather record
        batches, the first rows of a CSV / JSON lines / Excel file, the first chunk of an
        SQLite query): the values are those of the full read; types a reader infers from the
        data (CSV, JSON, SQLite) come from the rows read, and errors further on in the file
        show when the node is computed.
        """
        return None

    @classmethod
    def user_code(cls, params: Any) -> str | None:
        """Python code from `params` that the step runs; None: only the op's own code.

        `engine.trust` lists it before steps from a file run (`CustomCode`: its code). An op
        that runs code or expressions it does not check itself must return them.
        """
        return None

    @classmethod
    def value_columns(cls, field: str, values: Mapping[str, Any]) -> Sequence[str] | None:
        """The columns the value in the param `field` is compared with or written to.

        `values`: the other params as the form shows them. Empty: all columns; None: `field`
        is no such value. The form reads what is typed for text columns as text (`10115`).
        """
        return None

    @classmethod
    def upgrade_params(cls, params: Mapping[str, Any]) -> Mapping[str, Any]:
        """The params of a step in a project or recipe file, as this version takes them.

        For params that an older version accepted and saved: the step must open and give the
        same result. Everything else is left as it is (and refused if it is invalid).
        """
        return params

    # --- code ------------------------------------------------------------------------
    @classmethod
    def to_code(cls, params: Any, inputs: Sequence[str], output: str) -> str:
        """Python statement(s) computing `output` from the input variables."""
        raise NotImplementedError

    @classmethod
    def to_code_block(cls, params: Any, inputs: Sequence[str], output: str, used: set[str]) -> str:
        """Like `to_code`, with the script's already-used variable names (for unique locals)."""
        return cls.to_code(params, inputs, output)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> Match | None:
        """Recognise one statement produced by `to_code`; `bound` = known variable names.

        Return None if the statement is not this op. Raise `ValueError` for a recognised
        statement with invalid params.
        """
        return None

    @classmethod
    def from_block(cls, stmts: Sequence[ast.stmt], bound: Mapping[str, Any]) -> Match | None:
        """Recognise a multi-statement block produced by `to_code`.

        Default: the `assign_block()` form of an `assign` (a column named "self"), read as
        that `assign` by `from_code`, and only if the op generates exactly this block.
        """
        stmt = unblock(stmts, bound)
        if stmt is None:
            return None
        found = cls.from_code(stmt, bound)
        if found is None or not same_block(
            stmts, cls.to_code(found.params, found.inputs, found.output)
        ):
            return None
        return found

    # --- helpers ---------------------------------------------------------------------
    @classmethod
    def record(cls, params: Params | None = None, /, **kwargs: Any) -> OpRecord:
        return OpRecord(cls.id, params if params is not None else cls.Params(**kwargs))

    @classmethod
    def takes(cls, n: int) -> bool:
        """Whether the op takes `n` input frames."""
        return n == cls.n_inputs or (cls.variadic and n > cls.n_inputs)

    @classmethod
    def inputs_text(cls) -> str:
        """`"2"` or `"2 or more"` (error messages)."""
        return f"{cls.n_inputs} or more" if cls.variadic else str(cls.n_inputs)

    @classmethod
    def imports_for(cls, params: Any) -> tuple[str, ...]:
        """Import lines the generated code needs for `params` (default: `cls.imports`)."""
        return cls.imports

    @classmethod
    def available(cls) -> bool:
        return all(importlib.util.find_spec(mod) is not None for mod in cls.requires)


@dataclass(frozen=True, slots=True)
class Match:
    """A recognised statement: the op's params, input variables and output variable."""

    params: Params
    inputs: tuple[str, ...]
    output: str


@dataclass(frozen=True, slots=True)
class OpRecord:
    """What a node stores: the op id plus its (immutable) params."""

    op_id: str
    params: Params

    def to_json(self) -> dict[str, Any]:
        return {"op": self.op_id, "params": self.params.model_dump(mode="json")}


# --- column references -------------------------------------------------------------------

COLUMN_WIDGETS = frozenset({"column", "columns", "column_map"})
ACCESSOR_KINDS: Mapping[str, tuple[DtypeKind, ...]] = MappingProxyType({
    "str": ("text",),
    "dt": ("datetime",),
    "cat": ("category",),
})
"""Column kinds of a `SeriesOp` accessor (when the op sets no `column_kinds`)."""


@dataclass(frozen=True, slots=True)
class ColumnTarget:
    """The param one column of the input goes into, to start an op from that column."""

    field: str
    many: bool
    """A list param (`"columns"` widget) or one name (`"column"`)."""
    kinds: frozenset[str] | None
    """Column kinds the op takes (None: any)."""

    def accepts(self, kind: str) -> bool:
        """Can a column of this kind (`frames.kind_of_dtype`) go in? Unknown kinds can."""
        return self.kinds is None or kind == "other" or kind in self.kinds

    def value(self, column: str) -> str | list[str]:
        return [column] if self.many else column


def column_target(op: type[Op]) -> ColumnTarget | None:
    """Where one column goes when starting `op` from it; None if that is ambiguous.

    Ops on one input with exactly one required column param (`"column"` / `"columns"`
    widget on input 0), or without required ones exactly one optional column param.
    `column_map` params do not count (they need a value per column).
    """
    if op.n_inputs != 1 or op.variadic or not op.column_menu:
        return None
    fields: list[tuple[str, bool, bool, object]] = []
    for name, info in op.Params.model_fields.items():
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
        widget = extra.get("widget")
        if widget in ("column", "columns") and extra.get("input", 0) == 0:
            if "inputs" in extra:
                return None
            fields.append((name, widget == "columns", info.is_required(), extra.get("role")))
    required = [f for f in fields if f[2]]
    chosen = required or fields
    if len(chosen) != 1:
        return None
    name, many, _required, _role = chosen[0]
    return ColumnTarget(name, many, field_kinds(op, name))


def field_kinds(op: type[Op], name: str) -> frozenset[DtypeKind] | None:
    """Column kinds (`frames.kind_of_dtype`) the column param `name` takes; None: any.

    A time column (`"role": "time"`) takes date / time columns. The op's other `"column"` /
    `"columns"` params on its first input take `Op.column_kinds` (or the kinds of a
    `SeriesOp` accessor). `"column_map"` params, other inputs and nested models: any.
    """
    info = op.Params.model_fields.get(name)
    extra = info.json_schema_extra if info is not None else None
    if not isinstance(extra, dict) or extra.get("widget") not in ("column", "columns"):
        return None
    if extra.get("role") == "time":
        return frozenset(("datetime",))
    if extra.get("input", 0) != 0:
        return None
    kinds = op.column_kinds
    if kinds is None:
        kinds = ACCESSOR_KINDS.get(getattr(op, "accessor", None) or "")
    return frozenset(kinds) if kinds else None


def column_refs(params: pydantic.BaseModel) -> dict[int, list[str]]:
    """Column names the params refer to, per input index (`{0: ["a", "b"], 1: [...]}`).

    Read from the fields' UI hints (`json_schema_extra={"widget": "column" | "columns" |
    "column_map", "input": n}`), also in nested models (e.g. `Aggregation.column`).
    `"inputs": [0, 1]` lists the names under each of these inputs (columns every input must
    have, e.g. merge keys; the chooser offers those of `input`). `column_map` refers to its
    keys. Order of first appearance, no duplicates.
    """
    refs: dict[int, dict[str, None]] = {}
    _collect_refs(params, 0, refs)
    return {index: list(names) for index, names in refs.items()}


def _collect_refs(model: pydantic.BaseModel, index: int, refs: dict[int, dict[str, None]]) -> None:
    for name, info in type(model).model_fields.items():
        value = getattr(model, name)
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
        widget = extra.get("widget")
        field_index = extra.get("input", index)
        if not isinstance(field_index, int):
            field_index = index
        if widget in COLUMN_WIDGETS:
            match value:
                case str():
                    found = [value]
                case dict():
                    found = [str(k) for k in value]
                case list() | tuple():
                    found = [str(v) for v in value]
                case _:
                    found = []
            inputs = extra.get("inputs")
            indexes = [i for i in inputs if isinstance(i, int)] if isinstance(inputs, list) else []
            for i in indexes or [field_index]:
                refs.setdefault(i, {}).update(dict.fromkeys(found))
            continue
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            if isinstance(item, pydantic.BaseModel):
                _collect_refs(item, field_index, refs)


def string_values(params: pydantic.BaseModel) -> set[str]:
    """Every string anywhere in the params (keys included): names a step may create."""
    found: set[str] = set()

    def visit(value: Any) -> None:
        match value:
            case str():
                found.add(value)
            case dict():
                for k, v in value.items():
                    visit(k)
                    visit(v)
            case list() | tuple():
                for v in value:
                    visit(v)

    visit(params.model_dump(mode="json"))
    return found


# --- code helpers ------------------------------------------------------------------------


def literal(value: Any) -> str:  # noqa: PLR0911
    """Python source of a literal value (str/int/float/bool/None, lists, tuples, dicts).

    Strings use double quotes where possible (ruff / black style).
    """
    match value:
        case str():
            r = repr(value)
            if r.startswith("'") and '"' not in value:
                return '"' + r[1:-1].replace("\\'", "'") + '"'
            return r
        case list():
            return "[" + ", ".join(literal(v) for v in value) + "]"
        case tuple():
            inner = ", ".join(literal(v) for v in value)
            return f"({inner},)" if len(value) == 1 else f"({inner})"
        case dict():
            return "{" + ", ".join(f"{literal(k)}: {literal(v)}" for k, v in value.items()) + "}"
        case float() if math.isnan(value) or math.isinf(value):
            return f'float("{value}")'
        case _:
            return repr(value)


LINE_LENGTH = 88


def format_call(func: str, args: Sequence[str], kwargs: Mapping[str, Any], indent: int = 0) -> str:
    """`func(a, b, key=value)`, wrapped one argument per line when longer than 88 chars."""
    parts = [*args, *(f"{k}={literal(v)}" for k, v in kwargs.items())]
    line = f"{func}({', '.join(parts)})"
    if indent + len(line) <= LINE_LENGTH or not parts:
        return line
    inner = "".join(f"    {p},\n" for p in parts)
    return f"{func}(\n{inner})"


def dotted_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted_name(node.value)
        return None if base is None else f"{base}.{node.attr}"
    return None


def assignment(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    """`(target, value)` of `name = value`, else None."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id, stmt.value
    return None


class _FloatSpecials(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.AST:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "float"
            and len(node.args) == 1
            and not node.keywords
            and isinstance(arg := node.args[0], ast.Constant)
            and arg.value in ("nan", "inf", "-inf")
        ):
            return ast.Constant(float(str(arg.value)))
        return node


def literal_value(node: ast.expr) -> Any:
    """Evaluate a literal expression (plus `float("nan")` / `float("inf")`).

    Raises ValueError for anything else. `node` is not changed (the transformer works on a
    copy: the parser's statement is compared with regenerated code afterwards).
    """
    try:
        return ast.literal_eval(_FloatSpecials().visit(copy.deepcopy(node)))
    except (TypeError, SyntaxError, MemoryError, RecursionError) as e:
        raise ValueError(str(e)) from e


def strip_tail(value: ast.expr, tail: str) -> ast.expr | None:
    """`value` without the trailing code `tail` (`".reset_index()"`); None if it has none."""
    text = ast.unparse(value)
    tail = ast.unparse(ast.parse(f"x{tail}", mode="eval").body)[1:]
    if not text.endswith(tail) or len(text) == len(tail):
        return None
    try:
        return ast.parse(text[: -len(tail)], mode="eval").body
    except SyntaxError:
        return None


def call_arguments(
    params: Params,
    positional: Sequence[str] = (),
    always: Sequence[str] = (),
    skip: Sequence[str] = (),
) -> tuple[list[Any], dict[str, Any]]:
    """Call arguments of params: `positional` ones in order, the others as keywords.

    A keyword is passed when it is required, listed in `always` or differs from its
    default; `skip`: params that are not call arguments (e.g. the selected columns).
    """
    values = params.model_dump(mode="python")
    for name in skip:
        values.pop(name, None)
    args = [values.pop(name) for name in positional]
    fields = type(params).model_fields
    kwargs = {
        k: v
        for k, v in values.items()
        if k in always
        or fields[k].is_required()
        or v != fields[k].get_default(call_default_factory=True)
    }
    return args, kwargs


class CallOp(Op):
    """An op that is one pandas call.

    Either `method` (called on the first input, remaining inputs as leading positional
    arguments: `out = a.merge(b, how="left")`) or `function` (a dotted name in the generated
    code, all inputs as leading positional arguments: `out = pd.read_csv("x.csv")`).
    Params named in `positional` are passed positionally; the other params are passed as
    keywords when they differ from their default.
    """

    method: ClassVar[str | None] = None
    function: ClassVar[str | None] = None
    positional: ClassVar[tuple[str, ...]] = ()
    always: ClassVar[tuple[str, ...]] = ()
    """Params passed even when they equal their default (defaults that differ from pandas)."""
    fixed: ClassVar[Mapping[str, Any]] = MappingProxyType({})
    """Keyword arguments that are not params, always passed first (e.g. `axis="columns"`)."""
    then: ClassVar[str] = ""
    """Code appended to the call (`".reset_index()"`); `finish()` does the same in `apply`."""

    @classmethod
    def finish(cls, params: Any, result: Any) -> Any:
        """What `then` does, applied to the call's result."""
        return result

    @classmethod
    def call_args(cls, params: Params) -> tuple[list[Any], dict[str, Any]]:
        args, kwargs = call_arguments(params, cls.positional, cls.always)
        return args, {**cls.fixed, **kwargs}

    @classmethod
    def params_from_call(cls, args: list[Any], kwargs: dict[str, Any]) -> Params | None:
        """The params of a call; None if not this op (arguments its params cannot express).

        Raises (pydantic `ValidationError`) for this op's call with an invalid value.
        """
        if len(args) > len(cls.positional):
            return None  # e.g. `sort_values("a")`: user code, not the op's keyword form
        for key, value in cls.fixed.items():
            if key not in kwargs or kwargs.pop(key) != value:
                return None
        fields = cls.Params.model_fields
        if not set(kwargs) <= set(fields):
            return None  # e.g. `dropna(axis="columns")` is not "drop rows with missing values"
        for key, value in kwargs.items():  # one column name for a list: pandas takes both
            extra = fields[key].json_schema_extra
            if (
                isinstance(value, str)
                and isinstance(extra, dict)
                and extra.get("widget") == "columns"
            ):
                kwargs[key] = [value]
        return cls.Params(**dict(zip(cls.positional, args)), **kwargs)

    @classmethod
    def _callable(cls, inputs: Sequence[Frame]) -> Any:
        if cls.method is not None:
            return getattr(inputs[0], cls.method)
        assert cls.function is not None
        module, _sep, name = cls.function.rpartition(".")
        namespace = {"pd": "pandas"}
        obj: Any = importlib.import_module(namespace.get(module, module))
        return getattr(obj, name)

    @classmethod
    def apply_kwargs(cls, params: Any) -> dict[str, Any]:
        """Keywords `apply` passes but the generated code leaves out.

        Only for keywords that cannot change the result for valid params, e.g. an empty
        variable scope for `query` / `eval` (their expressions cannot use variables anyway).
        """
        return {}

    @classmethod
    def apply(cls, params: Any, *inputs: Frame) -> Frame:
        args, kwargs = cls.call_args(params)
        kwargs |= cls.apply_kwargs(params)
        frame_args = inputs[1:] if cls.method is not None else inputs
        result = cls.finish(params, cls._callable(inputs)(*frame_args, *args, **kwargs))
        if not frames.is_frame(result):
            msg = f"{cls.id} returned {type(result).__name__}, not a frame"
            raise OpError(msg)
        return result

    @classmethod
    def to_code(cls, params: Any, inputs: Sequence[str], output: str) -> str:
        args, kwargs = cls.call_args(params)
        if cls.method is not None:
            func = f"{inputs[0]}.{cls.method}"
            frame_args = list(inputs[1:])
        else:
            assert cls.function is not None
            func = cls.function
            frame_args = list(inputs)
        width = len(output) + 3 + len(cls.then)  # the tail goes on the last line
        call = format_call(func, [*frame_args, *map(literal, args)], kwargs, width)
        return f"{output} = {call}{cls.then}"

    @classmethod
    def literal_args(cls, call: ast.Call, skip: int = 0) -> tuple[list[Any], dict[str, Any]] | None:
        """Literal positional (after `skip`) and keyword arguments of a call, else None."""
        if any(kw.arg is None for kw in call.keywords):
            return None
        try:
            args = [literal_value(a) for a in call.args[skip:]]
            kwargs = {kw.arg: literal_value(kw.value) for kw in call.keywords if kw.arg}
        except ValueError:  # not literal: user code, kept as custom code
            return None
        return args, kwargs

    @classmethod
    def from_code(  # noqa: PLR0911
        cls, stmt: ast.stmt, bound: Mapping[str, Any]
    ) -> Match | None:
        assign = assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if cls.then:
            value = strip_tail(value, cls.then)
        if not isinstance(value, ast.Call):
            return None
        func = dotted_name(value.func)
        if func is None:
            return None
        n_frames = cls.n_inputs
        if cls.method is not None:
            base, _sep, attr = func.rpartition(".")
            if attr != cls.method or base not in bound:
                return None
            inputs = [base]
            n_frames -= 1
        elif func == cls.function:
            inputs = []
        else:
            return None
        frame_nodes = value.args[:n_frames]
        if len(frame_nodes) < n_frames or not all(
            isinstance(a, ast.Name) and a.id in bound for a in frame_nodes
        ):
            return None
        inputs += [a.id for a in frame_nodes if isinstance(a, ast.Name)]
        found = cls.literal_args(value, n_frames)
        if found is None:
            return None
        params = cls.params_from_call(*found)
        return None if params is None else Match(params, tuple(inputs), output)


def assign_target(value: ast.expr, bound: Mapping[str, Any]) -> tuple[str, ast.keyword] | None:
    """`(frame, keyword)` of `frame.assign(<one keyword>)` on a bound frame variable."""
    if not (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "assign"
        and isinstance(value.func.value, ast.Name)
        and value.func.value.id in bound
        and not value.args
        and len(value.keywords) == 1
    ):
        return None
    return value.func.value.id, value.keywords[0]


def assign_item(kw: ast.keyword) -> tuple[str, ast.expr] | None:
    """`(name, value)` of an `assign` argument `name=value` or `**{"name": value}`."""
    if kw.arg is not None:
        return kw.arg, kw.value
    value = kw.value
    if (
        isinstance(value, ast.Dict)
        and len(value.keys) == 1
        and isinstance(key := value.keys[0], ast.Constant)
        and isinstance(key.value, str)
    ):
        return key.value, value.values[0]
    return None


def assign_kwarg(name: str, expr: str) -> str:
    """`name=expr` for `DataFrame.assign`, or `**{"name": expr}` if not a plain identifier.

    Not for `SELF` (no form of `assign` takes it): use `assign_block()`.
    """
    if name.isidentifier() and not keyword.iskeyword(name):
        return f"{name}={expr}"
    return f"**{{{literal(name)}: {expr}}}"


# --- assign: a column named "self", many new columns ------------------------------------

SELF = "self"
"""The column name `DataFrame.assign` cannot take: its own first parameter is `self`, so
`df.assign(**{"self": ...})` raises TypeError (also via `**frame` with such a column)."""


def assign_columns(frame: Frame, values: Mapping[Any, Any] | Frame) -> Frame:
    """`frame.assign(**values)` (a mapping of series / arrays, or a frame), also for `SELF`.

    The same steps as `assign` (a shallow copy, then one item assignment per column), but
    new columns that are all series (or a frame) on the frame's index are added in one
    `pd.concat`: `assign` inserts them one by one, quadratic in their number and leaving a
    fragmented frame.

    A frame with two columns of one name (`df[["n"]]` of a table that has two) is refused, as
    `assign(**frame)` does: by name, both would get the values of the last one.
    """
    if isinstance(values, pd.DataFrame):
        check_unique(frame, values.columns)
    if _concat_new(frame, values):
        parts = [values] if isinstance(values, pd.DataFrame) else _named(values)
        return pd.concat([frame, *parts], axis=1)
    out = frame.copy(deep=False)
    for name, value in values.items():
        out[name] = value
    return out


def check_unique(frame: Frame, names: Iterable[Any]) -> None:
    """Refuse names that several columns of `frame` have (an op writes results by name)."""
    columns = frame.columns
    if columns.is_unique:
        return
    repeated = set(columns[columns.duplicated()])
    for name in names:
        if name in repeated:
            msg = (
                f"the table has several columns named {name!r}, and the results are written"
                " back by name: give them different names where the tables are joined or read"
            )
            raise OpError(msg)


def _named(values: Mapping[Any, Any]) -> list[pd.Series]:
    return [value.rename(name) for name, value in values.items()]


def _concat_new(frame: Frame, values: Mapping[Any, Any] | Frame) -> bool:
    """Whether `pd.concat` gives exactly `frame.assign(**values)`.

    Only new columns, all on the frame's index (no alignment), and no column index name or
    attrs (concat drops them).
    """
    columns = frame.columns
    if not (
        len(values) > 1
        and not isinstance(columns, pd.MultiIndex)
        and columns.name is None
        and not frame.attrs
        and frame.flags.allows_duplicate_labels
        and not any(name in columns for name in values)
    ):
        return False
    if isinstance(values, pd.DataFrame):
        return values.columns.is_unique and _same_index(values.index, frame.index)
    return all(
        isinstance(value, pd.Series) and _same_index(value.index, frame.index)
        for value in values.values()
    )


def _same_index(index: pd.Index, other: pd.Index) -> bool:
    return index is other or (
        type(index) is type(other)
        and index.names == other.names
        and index.dtype == other.dtype
        and index.equals(other)
    )


def assign_block(var: str, output: str, values: Mapping[str, str]) -> str:
    """`assign` code for `SELF`: `out = var.copy(deep=False)` + one item assignment.

    `out["self"] = e` for one column; `out["self"], out["b"] = e, f` for several, so all
    values are computed before any column is set, like `assign` does.
    """
    first = f"{output} = {var}.copy(deep=False)"
    targets = [f"{output}[{literal(name)}]" for name in values]
    exprs = list(values.values())
    line = f"{', '.join(targets)} = {', '.join(exprs)}"
    if len(line) <= LINE_LENGTH or (len(values) == 1 and "\n" in exprs[0]):
        return f"{first}\n{line}"
    sep = "\n" if len(values) == 1 else ",\n"
    inner = "".join("    " + expr.replace("\n", "\n    ") + sep for expr in exprs)
    return f"{first}\n{', '.join(targets)} = (\n{inner})"


def assign_frame_block(var: str, output: str, columns: Sequence[str], expr: str) -> str:
    """`assign` code of a frame `expr` with the columns `columns`, if one is `SELF`.

    `out = var.copy(deep=False)` + `out[[...]] = expr` instead of `out = var.assign(**expr)`.
    """
    return f"{output} = {var}.copy(deep=False)\n{output}[{literal(list(columns))}] = {expr}"


def unblock(  # noqa: PLR0911
    stmts: Sequence[ast.stmt], bound: Mapping[str, Any] | None
) -> ast.Assign | None:
    """The `assign` statement an `assign_block()` / `assign_frame_block()` stands for.

    `out = var.copy(deep=False)` + `out["a"] = e` (or `out["a"], out["b"] = e, f`) ->
    `out = var.assign(**{"a": e, "b": f})`; + `out[[...]] = e` -> `out = var.assign(**e)`.
    None if the block is not of that form (or `var` is not in `bound`, if given).
    """
    if len(stmts) != 2:  # noqa: PLR2004
        return None
    first, second = stmts
    copy = assignment(first)
    if copy is None:
        return None
    output, value = copy
    if not (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "copy"
        and isinstance(frame := value.func.value, ast.Name)
        and (bound is None or frame.id in bound)
        and not value.args
        and len(value.keywords) == 1
        and value.keywords[0].arg == "deep"
        and isinstance(deep := value.keywords[0].value, ast.Constant)
        and deep.value is False
        and isinstance(second, ast.Assign)
        and len(second.targets) == 1
    ):
        return None
    target, expr = second.targets[0], second.value
    if isinstance(target, ast.Tuple):
        if not (isinstance(expr, ast.Tuple) and len(expr.elts) == len(target.elts) > 1):
            return None
        targets, exprs = target.elts, expr.elts
    else:
        targets, exprs = [target], [expr]
    keys: list[ast.expr] = []
    for item in targets:
        if not (
            isinstance(item, ast.Subscript)
            and isinstance(item.value, ast.Name)
            and item.value.id == output
        ):
            return None
        keys.append(item.slice)
    if all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in keys):
        kwarg = ast.keyword(None, ast.Dict(keys=list(keys), values=list(exprs)))
    elif len(keys) == 1 and isinstance(keys[0], ast.List):
        kwarg = ast.keyword(None, exprs[0])
    else:
        return None
    call = ast.Call(
        ast.Attribute(ast.Name(frame.id, ast.Load()), "assign", ast.Load()), [], [kwarg]
    )
    stmt = ast.Assign(targets=[ast.Name(output, ast.Store())], value=call)
    return ast.fix_missing_locations(ast.copy_location(stmt, first))


def same_block(stmts: Sequence[ast.stmt], code: str) -> bool:
    """Whether `code` has the same sequence of statement syntax trees as `stmts`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return len(tree.body) == len(stmts) and all(
        ast.dump(a) == ast.dump(b) for a, b in zip(tree.body, stmts)
    )
