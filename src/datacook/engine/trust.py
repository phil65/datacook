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
- `Session.block_code(ids)`: those steps are not computed (`CodeBlocked`, an `OpError`, for
  them and the steps after them) until `Session.unblock_code()`: "open without running".
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING
lazy import hashlib
lazy import json
lazy import unicodedata

from datacook.engine.ops.base import OpError


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from datacook.engine.node import Node
    from datacook.engine.ops import Op, OpRecord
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
