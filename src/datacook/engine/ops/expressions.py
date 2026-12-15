"""Safety check for pandas expressions (`DataFrame.query` / `DataFrame.eval` strings).

pandas' expression evaluator is not a sandbox: `@name` reads any variable of the calling
frame and its module, and attribute access plus calls reach any method of a column
(`a.to_csv("/some/file")`, `a.to_csv.__globals__[...]`). A filter or formula from a project
or recipe file must only compute on the table, so `check()` parses the expression exactly
as pandas does (pandas' own tokenizer rewrite of `@` and backtick names, then `ast`) and
allows:

- names (columns, index levels), but no `@name` (variables of the caller) and no name
  starting with `__`,
- literals, arithmetic, comparisons, boolean operators, `in` / `not in`, subscripts and
  slices, `name = ...` (eval formulas),
- calls of functions pandas offers by name (`sin`, `log`, ...) and of the methods in
  `ALLOWED_ATTRIBUTES`: the `str` / `dt` / `cat` accessors and column methods that only
  compute values (`isna`, `between`, `round`, `rolling`, ...). Every attribute in a chain
  must be listed, so no I/O (`to_*`), no callables (`apply`, `map`, `pipe`) and no dunders.

Without `@`, a plain name in `DataFrame.query` / `eval` resolves only to a column, an index
level or one of pandas' constants (`True`, `False`, `inf`), never to a variable of the
caller (pandas looks up names in its column resolvers when it has them, and a data frame
always does). So the check holds both in `Op.apply` and in a generated script that calls
`df.query(...)` next to other variables. `apply` passes an empty scope as well
(`empty_scope()`), in case a record skipped validation.

An expression that does not tokenize or parse is rejected too (pandas would fail on it the
same way, but the check fails closed).
"""

import ast
from typing import TYPE_CHECKING, Any
lazy import tokenize


if TYPE_CHECKING:
    from collections.abc import Iterator


_ACCESSORS = frozenset({"str", "dt", "cat"})

_STRING_METHODS = frozenset({
    "capitalize", "casefold", "cat", "center", "contains", "count", "decode", "encode",
    "endswith", "extract", "extractall", "find", "findall", "fullmatch", "get",
    "get_dummies", "index", "isalnum", "isalpha", "isascii", "isdecimal", "isdigit",
    "islower", "isnumeric", "isspace", "istitle", "isupper", "join", "len", "ljust", "lower",
    "lstrip", "match", "normalize", "pad", "partition", "removeprefix", "removesuffix",
    "repeat", "replace", "rfind", "rindex", "rjust", "rpartition", "rsplit", "rstrip",
    "slice", "slice_replace", "split", "startswith", "strip", "swapcase", "title",
    "translate", "upper", "wrap", "zfill",
})  # fmt: skip

_DATETIME_PROPERTIES = frozenset({
    "as_unit", "ceil", "components", "date", "day", "day_name", "day_of_week",
    "day_of_year", "dayofweek", "dayofyear", "days", "days_in_month", "daysinmonth", "floor",
    "hour", "is_leap_year", "is_month_end", "is_month_start", "is_quarter_end",
    "is_quarter_start", "is_year_end", "is_year_start", "isocalendar", "microsecond",
    "microseconds", "minute", "month", "month_name", "nanosecond", "nanoseconds", "quarter",
    "round", "second", "seconds", "strftime", "time", "total_seconds", "tz", "tz_convert",
    "tz_localize", "unit", "weekday", "year",
})  # fmt: skip

_CATEGORY_METHODS = frozenset({"categories", "codes", "ordered"})

_COLUMN_METHODS = frozenset({
    "abs", "add", "all", "any", "astype", "between", "bfill", "clip", "count", "cummax",
    "cummin", "cumprod", "cumsum", "diff", "div", "duplicated", "eq", "ewm", "expanding",
    "ffill", "fillna", "floordiv", "ge", "gt", "idxmax", "idxmin", "interpolate", "isin",
    "isna", "isnull", "kurt", "le", "lt", "mask", "max", "mean", "median", "min", "mod",
    "mul", "ne", "notna", "notnull", "nunique", "pct_change", "pow", "prod", "quantile",
    "rank", "round", "rolling", "sem", "shift", "skew", "std", "sub", "sum", "truediv",
    "var", "where",
})  # fmt: skip

ALLOWED_ATTRIBUTES = (
    _ACCESSORS | _STRING_METHODS | _DATETIME_PROPERTIES | _CATEGORY_METHODS | _COLUMN_METHODS
)
"""Attribute names an expression may use (on anything: they compute values only)."""

_ALLOWED_NODES = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.BoolOp,
    ast.boolop,
    ast.BinOp,
    ast.operator,
    ast.UnaryOp,
    ast.unaryop,
    ast.Compare,
    ast.cmpop,
    ast.List,
    ast.Tuple,
    ast.Call,
    ast.keyword,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
)


class UnsafeExpression(ValueError):  # noqa: N818
    """The expression could reach more than the table's values (message: what and where)."""


def _pandas_source(line: str) -> str:
    """The Python source pandas parses for one line of an expression (`parser="pandas"`)."""
    # pandas' own rewrite (private API, stable since pandas 1.0): `@x` becomes the name
    # `__pd_eval_local_x`, backtick-quoted names become identifiers, `&` / `|` become
    # `and` / `or`. Using it means the check sees exactly what pandas evaluates.
    from pandas.core.computation import expr, parsing

    preparse = expr._preparse
    steps = expr._compose(
        expr._replace_locals,
        expr._replace_booleans,
        parsing.clean_backtick_quoted_toks,
    )
    return preparse(line, f=steps)


def _lines(expression: str) -> Iterator[str]:
    """The lines pandas evaluates one by one (`pd.eval` splits a multi-line string)."""
    for line in expression.splitlines():
        if line := line.strip():
            yield line


def _check_node(node: ast.AST) -> None:
    if not isinstance(node, _ALLOWED_NODES):
        msg = f"{type(node).__name__} is not allowed in an expression"
        raise UnsafeExpression(msg)
    match node:
        case ast.Name(id=name) if name.startswith("__pd_eval_local_"):
            msg = f"variables from outside the table (@{name.removeprefix('__pd_eval_local_')})"
            raise UnsafeExpression(f"{msg} are not allowed in an expression")
        case ast.Name(id=name) if name.startswith("__"):
            raise UnsafeExpression(f"the name {name!r} is not allowed in an expression")
        case ast.Attribute(attr=attr) if attr not in ALLOWED_ATTRIBUTES:
            raise UnsafeExpression(f"'.{attr}' is not allowed in an expression")
        case ast.keyword(arg=None):
            raise UnsafeExpression("'**' is not allowed in an expression")
        case ast.Assign(targets=targets) if not all(isinstance(t, ast.Name) for t in targets):
            raise UnsafeExpression("only 'name = ...' assignments are allowed")


def check(expression: str) -> None:
    """Raise `UnsafeExpression` if the pandas expression can do more than compute values."""
    for line in _lines(expression):
        try:
            tree = ast.parse(_pandas_source(line))
        except (SyntaxError, tokenize.TokenError, ValueError) as e:
            # pandas would fail the same way before evaluating anything, but a check that
            # cannot read an expression does not let it through (fails closed)
            msg = f"not a valid expression: {line!r} ({e})"
            raise UnsafeExpression(msg) from e
        nodes = list(ast.walk(tree))
        # names first: `@x.y` is reported as the variable, not as its attribute
        for node in sorted(nodes, key=lambda n: not isinstance(n, ast.Name)):
            _check_node(node)


def is_safe(expression: object) -> bool:
    """Whether `check` passes (anything but a string passes: the op's params reject it)."""
    if not isinstance(expression, str):
        return True
    try:
        check(expression)
    except UnsafeExpression:
        return False
    return True


def empty_scope() -> dict[str, Any]:
    """`query` / `eval` keywords: no variables of the caller (only pandas' fixed globals)."""
    return {"local_dict": {}, "global_dict": {}}
