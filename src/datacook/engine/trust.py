"""Code in project and recipe files: list it, recognise approved code, block the rest.

Opening a project or recipe from someone else must not run its code before the user has
seen it. The pieces (Qt-free, so the app and a future MCP server share them):

- `code_steps()` (`session_code_steps()`, `recipe_code_steps()`): the steps whose op runs
  code from its params (`Op.user_code`; built in: "Custom code"), with that code. Filters and
  formulas (`query` / `eval` expressions) are not listed: their params only accept
  expressions that compute on the table's values (`ops.expressions`).
- `fingerprint()`: a hash of the code itself (op ids and code, in step order), not of the
  file. A user approves code, so renaming steps, editing other params or saving the file
  again does not ask again; any change of the code does. The app keeps the fingerprints the
  user approved or saved in its settings.
- `record_from_file()`: a step of a project / recipe file. A filter or formula whose
  expression does more than compute on the table loads as a "Custom code" step running the
  same pandas call, so it is listed and approved like any code (and the file still opens).
- `Session.block_code(ids)`: those steps are not computed (`CodeBlocked`, an `OpError`, for
  them and the steps after them) until `Session.unblock_code()`: "open without running".
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING
lazy import hashlib
lazy import json
lazy import unicodedata

from datacook.engine.ops.base import OpError
lazy from datacook.engine.ops import OpRecord, expressions, record_from_json


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

    from datacook.engine.node import Node
    from datacook.engine.ops import Op
    from datacook.engine.recipes import Recipe
    from datacook.engine.registry import Registry


class CodeBlocked(OpError):  # noqa: N818
    """A step's code was not approved yet (`Session.block_code`)."""


@dataclass(frozen=True, slots=True)
class CodeStep:
    """A step that runs code from its params."""

    key: str
    """Node id (projects, sessions) or the step's number from 1 (recipes)."""
    op_id: str
    title: str
    """The op's title ("Custom code")."""
    name: str | None
    """The step's own name, if it has one."""
    code: str

    @property
    def label(self) -> str:
        """`"Drop rows (Custom code)"`, or the title alone for a step without a name."""
        return (
            f"{self.name} ({self.title})" if self.name and self.name != self.title else self.title
        )


CUSTOM_CODE = "custom_code"
SAFE_EXPRESSION = "True"
"""Stands in for a rejected expression while the other params of its step are checked (a
condition: ops with other params than the expression filter, `filter_groups_expr`)."""


def record_from_file(
    entry: Mapping[str, Any], registry: Registry[type[Op]]
) -> tuple[OpRecord, bool]:
    """The op record of a file's step entry; True if it was loaded as custom code.

    Like `ops.record_from_json`, except for an op's expression (`Op.expression_param`) that
    `ops.expressions` rejects: the step becomes "Custom code" with the op's generated code
    (`df = df.query("...")`), as the script parser reads such a line. Raises like
    `record_from_json` for anything else.
    """
    try:
        return record_from_json(entry, registry), False
    except ValueError:  # pydantic's ValidationError included
        converted = _as_custom_code(entry, registry)
        if converted is None:
            raise
        return converted, True


def _as_custom_code(entry: Mapping[str, Any], registry: Registry[type[Op]]) -> OpRecord | None:
    op = registry[entry["op"]]
    field = op.expression_param
    params = entry.get("params")
    if field is None or CUSTOM_CODE not in registry or not isinstance(params, dict):
        return None
    value = params.get(field)
    if not isinstance(value, str) or expressions.is_safe(value):
        return None  # invalid for another reason
    if set(params) == {field}:  # the expression alone (filter rows, calculate columns)
        # not validated (that is what failed): only used to generate the call's code
        record = op.Params.model_construct(**{field: value})
    else:  # with other params (group keys): those must be valid, the expression aside
        try:
            valid = op.Params.model_validate({**params, field: SAFE_EXPRESSION})
        except ValueError:
            return None
        record = valid.model_copy(update={field: value})
    code = op.to_code(record, ["df"], "df")
    custom = registry[CUSTOM_CODE]
    return OpRecord(custom.id, custom.Params.model_validate({"code": code}))


def code_steps(
    steps: Iterable[tuple[str, str | None, OpRecord]], registry: Registry[type[Op]]
) -> list[CodeStep]:
    """The steps (`(key, name, record)`) that run code; ops the registry lacks are skipped."""
    found = []
    for key, name, record in steps:
        try:
            op = registry[record.op_id]
        except KeyError:
            continue  # cannot run either
        code = op.user_code(record.params)
        if code is not None:
            found.append(CodeStep(key, op.id, str(op.title), name, code))
    return found


def session_code_steps(
    nodes: Iterable[Node], registry: Registry[type[Op]], node_ids: Iterable[str] | None = None
) -> list[CodeStep]:
    """The code steps among `nodes` (all of them, or only those in `node_ids`)."""
    wanted = None if node_ids is None else set(node_ids)
    return code_steps(
        ((n.id, n.name, n.record) for n in nodes if wanted is None or n.id in wanted), registry
    )


def recipe_code_steps(recipe: Recipe, registry: Registry[type[Op]]) -> list[CodeStep]:
    return code_steps(
        ((str(i), step.name, step.record) for i, step in enumerate(recipe.steps, 1)), registry
    )


def fingerprint(steps: Sequence[CodeStep]) -> str:
    """Hash of the code of `steps` (op ids + code in order; names and keys do not count)."""
    data = json.dumps([[s.op_id, s.code] for s in steps])  # ASCII: lone surrogates too
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def printable(text: str, *, keep_newlines: bool = True) -> str:
    r"""`text` for showing code to a user: invisible characters made visible.

    Control and format characters (bidi overrides, zero-width spaces, a lone carriage
    return: "Trojan Source" tricks that make code read differently than it runs) become
    `\u202e`-style escapes; tabs stay, newlines stay unless `keep_newlines` is False.
    """
    out = []
    for char in text:
        if (char == "\n" and keep_newlines) or char == "\t":
            out.append(char)
        elif unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp"):
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    return "".join(out)
