"""Text ops (`.str` methods).

Case, strip, replace, slice, pad, length, repeat, test, filter rows, extract, split.
Joining columns as text is "Combine columns" (`ops/columns.py`).
"""

import ast
import copy
import re
from typing import TYPE_CHECKING, Any, Literal, Self

from pydantic import Field, field_validator, model_validator
lazy import pandas as pd

from datacook.engine import categories, frames
from datacook.engine.ops import base, series
from datacook.i18n import N_, _


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from datacook.engine.frames import Frame


class TextOp(series.SeriesOp):
    category = categories.TEXT
    accessor = "str"
    rowwise = "text"


class ChangeCase(TextOp):
    id = "str_case"
    title = _("Change case")
    description = _("Upper case, lower case, capitalize, title case, ... of text columns.")
    icon = "mdi.format-letter-case"
    method_param = "case"

    class Params(series.ColumnParams):
        case: Literal["upper", "lower", "capitalize", "title", "swapcase", "casefold"] = Field(
            "upper", title=N_("Case")
        )


class Strip(TextOp):
    id = "str_strip"
    title = _("Strip text")
    description = _("Remove whitespace (or the given characters) at the start and end of text.")
    icon = "mdi.format-align-justify"
    method_param = "side"
    methods = {"both": "strip", "left": "lstrip", "right": "rstrip"}  # noqa: RUF012

    class Params(series.ColumnParams):
        side: Literal["both", "left", "right"] = Field("both", title=N_("Side"))
        to_strip: str | None = Field(
            None,
            title=N_("Characters"),
            description=N_("Characters to remove (any order). Empty: whitespace."),
        )


def _needs_python_regex(pat: str) -> bool:
    """RE2 uses ASCII character classes and does not support look-around."""
    return re.search(r"\\[bBdDsSwW]|\(\?<?[=!]", pat) is not None


def _matches_nothing(pat: str) -> bool:
    """Whether `pat` can match without taking a character (`||`, `x*`, `^`)."""
    try:
        found = re.compile(pat)
    except re.error:
        return False  # a pattern only RE2 knows, or an invalid one
    return any(not m.group() for text in ("", "a 1,|\n") for m in found.finditer(text))


def _regex_kwargs(pat: str) -> dict[str, int]:
    if not _needs_python_regex(pat):
        return {}
    # A flag makes pandas use Python's re on Arrow strings. Keep an explicit
    # (?a) and emit the integer so scripts need no re import.
    try:
        flags = re.compile(pat).flags
    except re.error:
        return {}  # pandas reports it
    return {"flags": flags & int(re.UNICODE | re.ASCII)}


def _remove_regex_flags(kwargs: dict[str, Any]) -> None:
    # series.confirm checks that regenerating the call gives exactly these flags.
    if kwargs.get("flags") in (re.UNICODE, re.ASCII):
        del kwargs["flags"]


class Replace(TextOp):
    id = "str_replace"
    title = _("Replace text")
    description = _("Replace a text or a regular expression in text columns.")
    icon = "mdi.find-replace"
    method = "replace"
    positional = ("pat", "repl")

    class Params(series.ColumnParams):
        pat: str = Field(title=N_("Search for"), min_length=1)
        repl: str = Field("", title=N_("Replace with"))
        regex: bool = Field(
            False,
            title=N_("Regular expression"),
            description=N_("Groups can be used in the replacement as \\1, \\2, ..."),
        )
        case: bool | None = Field(None, title=N_("Case sensitive"))
        n: int = Field(-1, title=N_("Replacements per cell"), ge=-1, description=N_("-1: all"))

    @classmethod
    def call_args(cls, params: Params) -> tuple[list[Any], dict[str, Any]]:
        args, kwargs = super().call_args(params)
        if params.regex:
            kwargs.update(_regex_kwargs(params.pat))
        return args, kwargs

    @classmethod
    def match_expr(cls, node: ast.expr, var: str) -> tuple[str, dict[str, Any]] | None:
        match = super().match_expr(node, var)
        if match is not None:
            _remove_regex_flags(match[1])
        return match


class Slice(TextOp):
    id = "str_slice"
    title = _("Slice text")
    description = _(
        "Keep the characters from start to stop (Python slice, negative = from the end)."
    )
    icon = "mdi.content-cut"
    method = "slice"

    class Params(series.ColumnParams):
        start: int | None = Field(None, title=N_("Start"))
        stop: int | None = Field(None, title=N_("Stop"))
        step: int | None = Field(None, title=N_("Step"))


class Pad(TextOp):
    id = "str_pad"
    title = _("Pad text")
    description = _("Fill text up to a minimum width (e.g. leading zeros).")
    icon = "mdi.format-indent-increase"
    method = "pad"
    positional = ("width",)

    class Params(series.ColumnParams):
        width: int = Field(title=N_("Width"), ge=0)
        side: Literal["left", "right", "both"] = Field("left", title=N_("Side"))
        fillchar: str = Field(" ", title=N_("Fill character"), min_length=1, max_length=1)


class Length(TextOp):
    id = "str_len"
    title = _("Text length")
    description = _("Number of characters of each text.")
    icon = "mdi.counter"
    method = "len"

    class Params(series.ColumnParams):
        suffix: str = Field(
            "_len",
            title=N_("Suffix for new columns"),
            description=N_("Empty: replace the columns. Otherwise the results are new columns."),
        )


class Repeat(TextOp):
    id = "str_repeat"
    title = _("Repeat text")
    description = _("Repeat each text n times.")
    icon = "mdi.repeat"
    method = "repeat"
    positional = ("repeats",)

    class Params(series.ColumnParams):
        repeats: int = Field(2, title=N_("Repeats"), ge=0)


type TestMode = Literal["contains", "startswith", "endswith", "match", "fullmatch"]


class _TestOptions(base.Params):
    """Shared by "Test text" and "Filter rows by text"."""

    mode: TestMode = Field("contains", title=N_("Test"))
    pat: str = Field(title=N_("Pattern"), min_length=1)
    case: bool = Field(True, title=N_("Case sensitive"))
    regex: bool = Field(
        True,
        title=N_("Regular expression"),
        description=N_("Only for 'contains'; 'match' and 'fullmatch' always use one."),
    )

    @model_validator(mode="after")
    def _check_mode(self) -> Self:
        if self.mode in ("startswith", "endswith") and not self.case:
            raise ValueError("startswith / endswith are always case sensitive")
        if self.mode != "contains" and not self.regex:
            raise ValueError("only 'contains' can switch off regular expressions")
        return self


def _test_kwargs(params: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if not params.case:
        kwargs["case"] = False
    if not params.regex:
        kwargs["regex"] = False
    elif params.mode in ("contains", "fullmatch"):
        kwargs.update(_regex_kwargs(params.pat))
    return kwargs


def _python_match(params: _TestOptions) -> bool:
    # Unlike contains and fullmatch, str.match drops an explicit re.UNICODE
    # before calling the Arrow backend. Use Python strings for that call only.
    return params.mode == "match" and _needs_python_regex(params.pat)


class Test(TextOp):
    id = "str_test"
    title = _("Test text")
    description = _("True / False per cell: contains, starts with, ends with or matches a pattern.")
    icon = "mdi.text-search"
    method_param = "mode"
    positional = ("pat",)

    class Params(series.ColumnParams, _TestOptions):
        suffix: str = Field(
            "_match",
            title=N_("Suffix for new columns"),
            description=N_("Empty: replace the columns. Otherwise the results are new columns."),
        )

    @classmethod
    def call(cls, params: _TestOptions, obj: pd.Series, **kwargs: Any) -> pd.Series:
        if _python_match(params) and isinstance(obj.dtype, pd.ArrowDtype):
            obj = obj.astype("string[python]")
        return getattr(obj.str, params.mode)(params.pat, **_test_kwargs(params), **kwargs)

    @classmethod
    def call_code(cls, params: _TestOptions, source: str, indent: int = 0, **kwargs: Any) -> str:
        if _python_match(params):
            source += (
                f'.astype("string[python]" if isinstance({source}.dtype, pd.ArrowDtype) '
                f"else {source}.dtype)"
            )
        return base.format_call(
            f"{source}.str.{params.mode}",
            [base.literal(params.pat)],
            {**_test_kwargs(params), **kwargs},
            indent,
        )

    @classmethod
    def match_expr(
        cls, node: ast.expr, var: str, *, filtered: bool = False
    ) -> tuple[str, dict[str, Any]] | None:
        chain = series.unchain(node)
        if chain is None:
            return None
        column = series.chain_column(*chain, var)
        links = chain[1]
        if len(links) == 4 and links[1].name == "astype":  # noqa: PLR2004
            del links[1]  # checked by regenerating the code
        if column is None or len(links) != 3 or links[1] != series.Link("attr", "str"):  # noqa: PLR2004
            return None
        call = links[2]
        if call.kind != "call" or cls._method_options(call.name) is None:
            return None
        args, kwargs = call.literal_args()
        if len(args) != 1 or (filtered and kwargs.pop("na", None) is not False):
            return None
        _remove_regex_flags(kwargs)
        if not set(kwargs) <= {"case", "regex"}:
            return None
        return column, {"mode": call.name, "pat": args[0], **kwargs}


class FilterText(base.Op):
    id = "filter_text"
    column_kinds = ("text",)
    title = _("Filter rows by text")
    description = _("Keep the rows whose text contains, starts with, ... a pattern.")
    category = categories.FILTER
    icon = "mdi.filter-variant"

    class Params(_TestOptions):
        column: str = Field(title=N_("Column"), json_schema_extra={"widget": "column"})
        invert: bool = Field(False, title=N_("Keep the other rows"))

    @classmethod
    def _mask(cls, params: Params, column: pd.Series) -> pd.Series:
        return Test.call(params, column, na=False)

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        frame = inputs[0]
        mask = cls._mask(params, frame[params.column])
        mask = ~mask if params.invert else mask
        result = frames.mask_rows(frame, mask)
        return frame[mask] if result is None else result

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        frame = inputs[0]
        mask = cls._mask(params, frame[params.column])
        return frames.mask_head(frame, ~mask if params.invert else mask, n)

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        var = inputs[0]
        mask = Test.call_code(params, series.column_code(var, params.column), na=False)
        return f"{output} = {var}[{'~' if params.invert else ''}{mask}]"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        if not (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name)):
            return None
        var = value.value.id
        if var not in bound:
            return None
        mask = value.slice
        invert = isinstance(mask, ast.UnaryOp) and isinstance(mask.op, ast.Invert)
        if isinstance(mask, ast.UnaryOp) and invert:
            mask = mask.operand
        try:
            match = Test.match_expr(mask, var, filtered=True)
        except ValueError:
            return None
        if match is None:
            return None
        column, options = match
        params = cls.Params(column=column, invert=invert, **options)
        return series.confirm(cls, params, [var], output, stmt)


class _ExpandOp(base.Op):
    """Text -> several new columns: `df.assign(**df["a"].str.<method>(...).add_prefix("a_"))`.

    `assign` adds them by position; `join` would match row labels and multiply rows of a
    non-unique index.
    """

    category = categories.TEXT
    method: str

    @classmethod
    def call(cls, params: Any) -> tuple[list[Any], dict[str, Any]]:
        raise NotImplementedError

    @classmethod
    def strips(cls, params: Any) -> bool:
        """Whether white space at both ends goes first (`.str.strip()`)."""
        return False

    @classmethod
    def python_strings(cls, params: Any) -> bool:
        """Whether an Arrow column needs Python strings just for this call."""
        return False

    @classmethod
    def prefix(cls, params: Any) -> str:
        return f"{params.column}_" if params.prefix is None else params.prefix

    @classmethod
    def apply(cls, params: Any, *inputs: Frame) -> Frame:
        frame = inputs[0]
        args, kwargs = cls.call(params)
        column = frame[params.column]
        dtype = column.dtype
        use_python = (
            cls.python_strings(params)
            and isinstance(dtype, pd.ArrowDtype)
            and pd.api.types.is_string_dtype(dtype)
        )
        if use_python:
            column = column.astype("string[python]")
        if cls.strips(params):
            column = column.str.strip()
        parts = getattr(column.str, cls.method)(*args, **kwargs)
        if use_python:
            parts = parts.astype(dtype)
        if prefix := cls.prefix(params):
            parts = parts.add_prefix(prefix)
        return base.assign_columns(frame, parts)

    @classmethod
    def names(cls, params: Any) -> list[str] | None:
        """The new columns' names, if known before applying (Split: as many as parts)."""
        return None

    @classmethod
    def to_code(cls, params: Any, inputs: Sequence[str], output: str) -> str:
        var = inputs[0]
        args, kwargs = cls.call(params)
        column = series.column_code(var, params.column)
        source = column
        use_python = cls.python_strings(params)
        if use_python:
            dtype = f"{column}.dtype"
            source += (
                f'.astype("string[python]" if isinstance({dtype}, pd.ArrowDtype) '
                f"and pd.api.types.is_string_dtype({dtype}) else {dtype})"
            )
        strip = ".str.strip()" if cls.strips(params) else ""
        func = f"{source}{strip}.str.{cls.method}"
        parts = base.format_call(func, list(map(base.literal, args)), kwargs)
        if use_python:
            parts += f".astype({dtype} if isinstance({dtype}, pd.ArrowDtype) else {{}})"
        if prefix := cls.prefix(params):
            parts += f".add_prefix({base.literal(prefix)})"
        names = cls.names(params)
        if names is not None and base.SELF in names:
            return base.assign_frame_block(var, output, names, parts)
        return f"{output} = {var}.assign(**{parts})"

    @classmethod
    def params_from(cls, column: str, args: list[Any], kwargs: dict[str, Any], prefix: str) -> Any:
        """The params of a recognised call; None if the params cannot express it."""
        raise NotImplementedError

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:  # noqa: PLR0911
        assign = base.assignment(stmt)
        if assign is None:
            return None
        output, value = assign
        target = base.assign_target(value, bound)
        if target is None or target[1].arg is not None:
            return None
        var, kw = target
        inner = series.unchain(kw.value)
        if inner is None:
            return None
        column = series.chain_column(*inner, var)
        # The regenerated code must match the casts around a Python regex split.
        parts = inner[1]
        if len(parts) in (5, 6) and parts[1].name == parts[4].name == "astype":
            parts = [parts[0], *parts[2:4], *parts[5:]]
        if parts[2:4] == [series.Link("call", "strip"), series.Link("attr", "str")]:
            parts = [*parts[:2], *parts[4:]]  # `strips()`; checked with the regenerated code
        if column is None or len(parts) not in (3, 4) or parts[1] != series.Link("attr", "str"):
            return None
        call = parts[2]
        if call.kind != "call" or call.name != cls.method:
            return None
        try:
            args, kwargs = call.literal_args()
            prefix = ""
            if len(parts) == 4:  # noqa: PLR2004
                add = parts[3]
                prefix_args, prefix_kwargs = add.literal_args()
                if add.name != "add_prefix" or len(prefix_args) != 1 or prefix_kwargs:
                    return None
                prefix = prefix_args[0]
        except ValueError:
            return None
        params = cls.params_from(column, args, kwargs, prefix)
        return None if params is None else series.confirm(cls, params, [var], output, stmt)


def _prefix_param(prefix: str, column: str) -> str | None:
    return None if prefix == f"{column}_" else prefix


class Extract(_ExpandOp):
    id = "str_extract"
    column_kinds = ("text",)
    title = _("Extract with regular expression")
    description = _(
        "New columns from the groups of a regular expression; named groups (?P<name>...) "
        "name the columns."
    )
    icon = "mdi.regex"
    method = "extract"

    class Params(base.Params):
        column: str = Field(title=N_("Column"), json_schema_extra={"widget": "column"})
        pat: str = Field(
            title=N_("Regular expression"), min_length=1, examples=[r"(?P<number>\d+)\s?kW"]
        )
        prefix: str | None = Field(
            None,
            title=N_("Prefix of the new columns"),
            description=N_("Default: the column name and '_'."),
        )

        @model_validator(mode="after")
        def _check_names(self) -> Self:
            if self.prefix == "":
                try:
                    pattern = re.compile(self.pat)
                except re.error:
                    return self  # pandas reports it
                if len(pattern.groupindex) < pattern.groups:
                    raise ValueError("without a prefix all groups must be named groups")
            return self

    @classmethod
    def call(cls, params: Params) -> tuple[list[Any], dict[str, Any]]:
        return [params.pat], _regex_kwargs(params.pat)

    @classmethod
    def apply_head(cls, params: Params, n: int, *inputs: Frame) -> Frame | None:
        # With just one row, assign_columns inserts instead of concatenating, which
        # can give the column index a different dtype from the full result.
        if n <= 1:
            return None
        return series.rowwise_head(cls, params, n, inputs[0], [params.column], "text")

    @classmethod
    def names(cls, params: Params) -> list[str] | None:
        """One column per group: its name, else its number (from 0)."""
        try:
            pattern = re.compile(params.pat)
        except re.error:
            return None  # pandas reports it
        names = {i: name for name, i in pattern.groupindex.items()}
        prefix = cls.prefix(params)
        return [f"{prefix}{names.get(i, i - 1)}" for i in range(1, pattern.groups + 1)]

    @classmethod
    def params_from(
        cls, column: str, args: list[Any], kwargs: dict[str, Any], prefix: str
    ) -> Params | None:
        _remove_regex_flags(kwargs)
        if len(args) != 1 or kwargs:
            return None
        return cls.Params(column=column, pat=args[0], prefix=_prefix_param(prefix, column))


class Split(_ExpandOp):
    id = "str_split"
    column_kinds = ("text",)
    title = _("Split text into columns")
    description = _("Split text at a separator into new columns.")
    icon = "mdi.call-split"
    method = "split"

    class Params(base.Params):
        column: str = Field(title=N_("Column"), json_schema_extra={"widget": "column"})
        pat: str | None = Field(None, title=N_("Separator"), description=N_("Empty: whitespace."))
        n: int = Field(-1, title=N_("Maximum splits"), ge=-1, description=N_("-1: all"))
        regex: bool = Field(False, title=N_("Regular expression"))
        prefix: str | None = Field(
            None,
            title=N_("Prefix of the new columns"),
            min_length=1,
            description=N_("Default: the column name and '_'."),
        )

        @field_validator("pat", mode="before")
        @classmethod
        def _empty_is_whitespace(cls, value: Any) -> Any:
            return None if value == "" else value

    @classmethod
    def python_strings(cls, params: Params) -> bool:
        # str.split has no flags argument to bypass Arrow's ASCII character classes.
        # Patterns only RE2 knows (`[^\p{L}\d]+`) stay in Arrow, as in the other text ops.
        return params.regex and params.pat is not None and bool(_regex_kwargs(params.pat))

    @classmethod
    def strips(cls, params: Params) -> bool:
        """At white space, Arrow would split off an empty part at each end that has some."""
        return params.pat is None

    @classmethod
    def call(cls, params: Params) -> tuple[list[Any], dict[str, Any]]:
        args = [] if params.pat is None else [params.pat]
        kwargs: dict[str, Any] = {}
        if params.n != -1:
            kwargs["n"] = params.n
        if params.regex or len(params.pat or " ") > 1:  # pandas takes a longer one for a regex
            kwargs["regex"] = params.regex
        kwargs["expand"] = True
        return args, kwargs

    @classmethod
    def apply(cls, params: Any, *inputs: Frame) -> Frame:
        dtype = inputs[0].dtypes.get(params.column)
        if (
            params.regex
            and params.pat is not None
            and isinstance(dtype, pd.ArrowDtype)
            and not cls.python_strings(params)
            and _matches_nothing(params.pat)
        ):
            msg = (
                f"the regular expression {params.pat!r} also matches where there is no text, and"
                " Arrow would never come to an end. If it is no regular expression, turn the"
                " option off"
            )
            raise base.OpError(msg)
        return super().apply(params, *inputs)

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        """`str.split("a.c", ...)` without `regex` is a regular expression in pandas."""
        stmt = copy.deepcopy(stmt)
        for node in ast.walk(stmt):
            match node:
                case ast.Call(
                    func=ast.Attribute(attr="split"),
                    args=[ast.Constant(value=str(pat))],
                    keywords=[*others, ast.keyword(arg="expand") as expand],
                ) if len(pat) > 1 and all(kw.arg != "regex" for kw in others):
                    node.keywords = [*others, ast.keyword("regex", ast.Constant(True)), expand]
        return super().from_code(stmt, bound)

    @classmethod
    def params_from(
        cls, column: str, args: list[Any], kwargs: dict[str, Any], prefix: str
    ) -> Params | None:
        if kwargs.pop("expand", None) is not True or len(args) > 1:
            return None  # a series of lists, not columns: user code
        if not set(kwargs) <= {"n", "regex"}:
            return None
        return cls.Params(
            column=column,
            pat=args[0] if args else None,
            prefix=_prefix_param(prefix, column),
            **kwargs,
        )
