"""Custom code op: arbitrary Python working on the variable `df`."""

import io
import sys
from typing import TYPE_CHECKING, Any
lazy import tokenize

from pydantic import Field
lazy import numpy as np
lazy import pandas as pd

from datacook.engine import categories
from datacook.engine.ops import base
from datacook.i18n import N_, _


if TYPE_CHECKING:
    import ast
    from collections.abc import Mapping, Sequence

    from datacook.engine.frames import Frame

VAR = "df"
FUNCTION = "custom_step"
INDENT = "    "


def _string_lines(code: str) -> set[int]:
    """1-based numbers of the lines inside a multi-line token (triple-quoted string).

    Indenting or dedenting them would change the string's value.
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError, SyntaxError:
        return set()
    return {i for tok in tokens for i in range(tok.start[0] + 1, tok.end[0] + 1)}


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith("#")


def indent_body(code: str) -> str:
    """`code` indented as a function body, lines inside strings left alone."""
    inside = _string_lines(code)
    return "\n".join(
        line if i in inside or not line.strip() else INDENT + line
        for i, line in enumerate(code.split("\n"), 1)
    )


def dedent_body(text: str) -> str:
    """Inverse of `indent_body`: remove the body's margin, lines inside strings left alone."""
    lines = text.split("\n")
    inside = _string_lines(text)
    outer = [line for i, line in enumerate(lines, 1) if i not in inside and line.strip()]
    statements = [line for line in outer if not _is_comment(line)]
    indents = [line[: len(line) - len(line.lstrip())] for line in statements or outer]
    margin = min(indents, default="")
    while not all(indent.startswith(margin) for indent in indents):
        margin = margin[:-1]
    return "\n".join(
        line
        if i in inside
        else line.removeprefix(margin)
        if line.startswith(margin)
        else line.lstrip()  # a comment (or blank line) indented less than the code
        for i, line in enumerate(lines, 1)
    )


def needs_function(code: str) -> bool:
    """Whether `code` cannot be written as plain statements on `df`.

    The parser splits a script into steps at blank lines, and a step without a statement
    (comments only) would vanish.
    """
    inside = _string_lines(code)
    lines = [line for i, line in enumerate(code.split("\n"), 1) if i not in inside]
    return any(not line.strip() for line in lines) or all(_is_comment(line) for line in lines)


class CustomCode(base.Op):
    """Python statements that read and rebind `df` (pandas is available as `pd`).

    The code parser turns statements it does not recognise into this op, so any script
    stays editable as one opaque step.
    """

    id = "custom_code"
    title = _("Custom code")
    description = _("Run Python code on the table (variable 'df', pandas as 'pd').")
    category = categories.CODE
    icon = "mdi.language-python"
    imports = ("import numpy as np", "import pandas as pd")

    class Params(base.Params):
        code: str = Field(title=N_("Code"), min_length=1, json_schema_extra={"widget": "code"})

    @classmethod
    def apply(cls, params: Params, *inputs: Frame) -> Frame:
        try:
            code = compile(params.code, "<custom code>", "exec")
        except SyntaxError as e:
            raise base.OpError(f"line {e.lineno}: {e.msg}") from e
        # a new frame object (sharing data, copy-on-write) so in-place edits like
        # `df["c"] = 1` cannot modify the parent's cached frame
        namespace: dict[str, Any] = {"pd": pd, "np": np, VAR: inputs[0].copy(deep=False)}
        # the built-in `exit` / `quit` close stdin too, which the MCP server reads from
        namespace |= {"exit": sys.exit, "quit": sys.exit}
        try:
            exec(code, namespace)
        except SystemExit as e:  # a script's way to stop: it must not end the app
            reason = "" if e.code is None else f": {e.code}"
            raise base.OpError(f"the code called exit(){reason}") from e
        result = namespace.get(VAR)
        if not isinstance(result, pd.DataFrame):
            msg = f"custom code must leave a DataFrame in {VAR!r}, got {type(result).__name__}"
            raise base.OpError(msg)
        return result

    @classmethod
    def user_code(cls, params: Params) -> str:
        return params.code

    @classmethod
    def to_code(cls, params: Params, inputs: Sequence[str], output: str) -> str:
        code = params.code.strip("\n")
        if inputs[0] == VAR == output and not needs_function(code):
            return code
        # other variables (branches), or code the parser would not read back as one step: a
        # function on a shallow copy (as in `apply`), so in-place edits like `df["c"] = 1`
        # cannot reach the input variable, which other steps may still read
        body = indent_body(code)
        call = f"{FUNCTION}({inputs[0]}.copy(deep=False))"
        return f"def {FUNCTION}({VAR}):\n{body}\n{INDENT}return {VAR}\n{output} = {call}"

    @classmethod
    def from_code(cls, stmt: ast.stmt, bound: Mapping[str, Any]) -> base.Match | None:
        # the parser builds custom code from runs of unrecognised statements itself
        return None
