"""The agent tools on a `Backend` (Qt-free); `server.create_server` registers them.

Tools run on fastmcp's worker threads: they read the session directly, compute there and
change the tree only through `backend.call` (the app: on its GUI thread). Every output is
bounded (`MAX_*`): the data of a step comes as a window of rows, never as a whole frame.
Texts for the agent are English whatever language the app shows (`LazyText.msgid`).
"""

import concurrent.futures
from dataclasses import dataclass
import difflib
import json
import keyword
import pathlib
from typing import TYPE_CHECKING, Annotated, Any

from fastmcp.exceptions import ToolError
from fastmcp.tools.base import ToolResult
import pydantic
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag

from datacook.engine import edits, frames, tables, trust
from datacook.engine.formats import FormatRegistry, NotebookWriter
from datacook.engine.node import new_id
from datacook.engine.ops.base import COLUMN_WIDGETS, Op, OpRecord, column_refs, field_kinds
from datacook.i18n import LazyText
from datacook.mcp.backend import is_project
from datacook.mcp.console import (
    DEFAULT_TIMEOUT,
    MAX_TIMEOUT,
    as_content,
    execution_result,
)
lazy from datacook.engine import files, probe


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from datacook.engine.node import Node
    from datacook.engine.plots import PlotRecord
    from datacook.mcp.backend import Backend
    from datacook.mcp.console import Console


MAX_ROWS = 50
"""Rows of data per `inspect` / `preview`."""
MAX_DATA_COLUMNS = 30
"""Columns of data / profile per call (the rest: pass `columns`)."""
MAX_SCHEMA_COLUMNS = 80
"""Columns listed with their dtype per step."""
MAX_TEXT = 12_000
"""Characters of a data table or the tree."""
MAX_CODE = 20_000
"""Characters of generated code (the rest: `save` a .py file)."""
MAX_FIND = 50
CELL_WIDTH = 40
PARAMS_WIDTH = 100
MAX_PARAMS = 2_000
"""Characters of a step's params in `inspect` / `open` (more: a cut string)."""
DOWNSTREAM_CHECKS = 10
"""Following steps of an edited step that a batch computes (warnings only)."""
ID_HINT = "a step id (12 hex characters, see `tree`), a unique step name, or $ref"


def en(text: object) -> str:
    """The English source of a (lazily translated) text."""
    return text.msgid if isinstance(text, LazyText) else str(text)


def dtype_text(dtype: str) -> str:
    """A dtype name for agents: `int64` for `int64[pyarrow]`, `category` for dictionaries."""
    if frames.kind_of_dtype(dtype) == "category":
        return "category"
    text = dtype.removesuffix("[pyarrow]")
    return {"large_string": "string", "string_view": "string"}.get(text, text)


def clip(text: str, limit: int, hint: str) -> str:
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    return f"{text[: cut if cut > 0 else limit]}\n… (cut at {limit} characters: {hint})"


# --- batch step specs ----------------------------------------------------------------------


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AddSpec(_Spec):
    """Add a step."""

    op: str = Field(description="Op id (`find_ops`).")
    params: dict[str, Any] = Field(
        default_factory=dict, description="The op's params (`describe_op`); defaults left out."
    )
    inputs: str | list[str] | None = Field(
        None,
        description=(
            "Input step(s): id, unique name or $ref. Default: the step added before in this "
            "batch, else the current step. Readers take none, merge two."
        ),
    )
    name: str | None = Field(None, description="Step name (shown in the tree and the code).")
    comment: str | None = None
    ref: str | None = Field(None, description="Label for later steps of this batch: `$<ref>`.")


class EditSpec(_Spec):
    """Change a step: params (merged into its current params), name or comment."""

    edit: str = Field(description="The step: id, unique name or $ref.")
    params: dict[str, Any] | None = Field(
        None, description="Params to change (the others keep their values)."
    )
    name: str | None = None
    comment: str | None = None


class RemoveSpec(_Spec):
    """Remove a step."""

    remove: str = Field(description="The step: id, unique name or $ref.")
    keep_following: bool = Field(
        False,
        description=(
            "False: remove the step and every step after it. True: remove only this step; "
            "the steps after it take its input."
        ),
    )


def _spec_kind(value: Any) -> str | None:
    if isinstance(value, dict):
        return next((k for k in ("op", "edit", "remove") if k in value), None)
    return {AddSpec: "op", EditSpec: "edit", RemoveSpec: "remove"}.get(type(value))


type StepSpec = Annotated[
    Annotated[AddSpec, Tag("op")]
    | Annotated[EditSpec, Tag("edit")]
    | Annotated[RemoveSpec, Tag("remove")],
    Discriminator(
        _spec_kind,
        custom_error_type="step_kind",
        custom_error_message="a step needs one of the keys 'op', 'edit' or 'remove'",
    ),
]


@dataclass
class _Planned:
    """One applied batch step (or another edit, `spec` None: recipes, plots)."""

    spec: AddSpec | EditSpec | RemoveSpec | None
    edit: edits.Edit
    removed: tuple[str, ...] = ()
    moved: tuple[str, ...] = ()


class _StepError(Exception):
    def __init__(self, index: int, error: BaseException) -> None:
        super().__init__(str(error))
        self.index = index
        self.error = error


def _describe_spec(spec: AddSpec | EditSpec | RemoveSpec) -> str:
    match spec:
        case AddSpec():
            return spec.op
        case EditSpec():
            return f"edit {spec.edit}"
        case RemoveSpec():
            return f"remove {spec.remove}"


def validation_text(error: pydantic.ValidationError, limit: int = 6) -> str:
    """A pydantic error in a few short lines (`field.sub: message`)."""
    parts = []
    for item in error.errors(include_url=False)[:limit]:
        loc = ".".join(str(p) for p in item["loc"]) or "params"
        parts.append(f"{loc}: {item['msg']}")
    more = error.error_count() - limit
    if more > 0:
        parts.append(f"(+{more} more)")
    return "; ".join(parts)


# --- params schema --------------------------------------------------------------------------

_UI_KEYS = frozenset({
    "widget",
    "section",
    "choices",
    "editable",
    "placeholder",
    "empty_as_none",
    "none_text",
    "placeholder_format",
    "role",
    "input",
    "inputs",
    "when",
})


def _column_hint(op: type[Op], name: str | None, node: dict[str, Any]) -> str:
    widget = node.get("widget")
    inputs = node.get("inputs")
    where = (
        "of every input"
        if isinstance(inputs, list)
        else f"of input {node.get('input', 0)}"
        if op.n_inputs > 1 or op.variadic or node.get("input")
        else "of the input"
    )
    text = {
        "column": f"a column name {where}",
        "columns": f"a list of column names {where}",
        "column_map": f"an object keyed by column names {where}",
    }[str(widget)]
    if node.get("role") == "time":
        return f"{text}: the time column (date / time)"
    kinds = field_kinds(op, name) if name else None
    return f"{text} ({' / '.join(sorted(kinds))} columns)" if kinds else text


def params_schema(op: type[Op]) -> dict[str, Any]:
    """The op's Params JSON schema without UI hints; column params say what they take."""
    return model_schema(op.Params, lambda name, node: _column_hint(op, name, node))


def model_schema(
    model: type[BaseModel], column_hint: Callable[[str | None, dict[str, Any]], str]
) -> dict[str, Any]:
    """A params model's JSON schema without UI hints; `column_hint(field, node)`: "x-columns"."""

    def walk(node: Any, name: str | None = None) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _UI_KEYS or (key == "title" and isinstance(value, str)):
                continue
            if key == "additionalProperties" and value is False:
                continue
            if key == "properties" and isinstance(value, dict):
                out[key] = {
                    field: walk(sub, field if name is None else None)
                    for field, sub in value.items()
                }
            elif key == "$defs" and isinstance(value, dict):
                out[key] = {field: walk(sub, "") for field, sub in value.items()}
            else:
                out[key] = walk(value)
        if node.get("widget") in COLUMN_WIDGETS:
            out["x-columns"] = column_hint(name or None, node)
        if isinstance(when := node.get("when"), dict):
            out["x-only-when"] = when
        choices = node.get("choices")
        if isinstance(choices, list) and "examples" not in out:
            values = [c[0] if isinstance(c, list) and c else c for c in choices]
            out["examples"] = values[:10]
        return out

    return walk(model.model_json_schema())


def params_data(params: BaseModel) -> dict[str, Any]:
    """The params as JSON data, top-level fields at their default left out.

    Nested models and list items keep every field (an aggregation keeps its default
    `"func": "sum"`), so the agent reads back what the step does.
    """
    changed = params.model_dump(mode="json", exclude_defaults=True).keys()
    return {k: v for k, v in params.model_dump(mode="json").items() if k in changed}


def params_brief(params: BaseModel, width: int = PARAMS_WIDTH) -> str:
    """`params_data` as one line of JSON, cut at `width` (the tree)."""
    text = json.dumps(params_data(params), ensure_ascii=False, separators=(", ", ": "))
    return text if len(text) <= width else text[: width - 1] + "…"


def params_out(params: BaseModel, out: dict[str, Any]) -> None:
    """`out["params"]`: a JSON object, or above `MAX_PARAMS` characters a cut string + note."""
    data = params_data(params)
    if len(json.dumps(data, ensure_ascii=False)) <= MAX_PARAMS:
        out["params"] = data
    else:
        out["params"] = params_brief(params, MAX_PARAMS)
        out["params_note"] = f"params cut at {MAX_PARAMS} characters (a JSON string)"


def plot_line(index: int, record: PlotRecord) -> str:
    """A saved plot in one line: `0: histogram {"column": "price"}`."""
    return f"{index}: {record.plot_id} {params_brief(record.params, MAX_PARAMS)}"


def _labels(frame: Any) -> dict[str, Any]:
    """Column name as the agent sees it (`str`) -> the frame's label (0, 1, ... too)."""
    return {str(c): c for c in frame.columns}


# --- the tools ------------------------------------------------------------------------------


class Tools:
    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self.session = backend.session
        self.registry = backend.session.registry
        self.formats = FormatRegistry(self.registry)

    # --- lookups -------------------------------------------------------------------------
    def _op(self, op_id: str) -> type[Op]:
        try:
            return self.registry[op_id]
        except KeyError:
            close = difflib.get_close_matches(op_id, [op.id for op in self.registry], n=3)
            hint = f" Did you mean: {', '.join(close)}?" if close else " Use find_ops."
            raise ToolError(f"Unknown op {op_id!r}.{hint}") from None

    def node(self, ref: str, local: dict[str, str] | None = None) -> Node:
        if ref.startswith("$"):
            nid = (local or {}).get(ref[1:])
            if nid is None:
                raise ToolError(f"Unknown ref {ref!r}: only steps earlier in this batch have refs.")
            ref = nid
        node = self.session.get(ref)
        if node is not None:
            return node
        named = [n for n in self.session.nodes() if n.name == ref]
        if len(named) == 1:
            return named[0]
        if named:
            ids = ", ".join(n.id for n in named)
            raise ToolError(f"Several steps are named {ref!r} ({ids}): use the id.")
        raise ToolError(f"Unknown step {ref!r}: expected {ID_HINT}.")

    def step_or_current(self, step: str | None) -> Node:
        if step:
            return self.node(step)
        current = self.backend.current()
        node = self.session.get(current) if current else None
        if node is None:
            raise ToolError("No steps yet: `open` a data file first.")
        return node

    def _record(self, op: type[Op], params: dict[str, Any]) -> OpRecord:
        try:
            return OpRecord(op.id, op.Params.model_validate(params))
        except pydantic.ValidationError as e:
            msg = f"{op.id} params: {validation_text(e)} (describe_op {op.id!r} lists the params)"
            raise ToolError(msg) from None

    def _check_code(self, record: OpRecord) -> None:
        """Code steps follow the policy; code of a blocked file step cannot be copied."""
        op = self.registry[record.op_id]
        code = op.user_code(record.params)
        if code is None:
            return
        if not self.backend.allow_code:
            msg = (
                f"{op.id} runs Python code, which is switched off for agents here. Use other "
                "ops (find_ops), or ask the user to allow code steps."
            )
            raise ToolError(msg)
        if code.strip() in self._blocked_code():
            msg = (
                "This is the code of a step from a file that the user has not approved; it "
                "cannot run until the user approves it in the app."
            )
            raise ToolError(msg)

    def _blocked_code(self) -> set[str]:
        """Code of steps from files the user has not approved (removed ones too).

        An exact copy is refused (defense in depth: an agent allowed to write code can
        always write similar code; `--no-code` is the real switch).
        """
        codes = set()
        for record in self.session.blocked_records():
            op = self.registry.get(record.op_id) if record.op_id in self.registry else None
            code = op.user_code(record.params) if op is not None else None
            if code is not None:
                codes.add(code.strip())
        return codes

    def step_label(self, node: Node) -> str:
        title = en(self.registry[node.op_id].title) if node.op_id in self.registry else node.op_id
        return f"{node.name} ({title})" if node.name and node.name != title else title

    def error_text(self, node_id: str, error: BaseException) -> str:
        """The error, naming the failing step if it is an earlier one."""
        failing = node_id
        for ancestor in self.session.ancestors(node_id):
            if self.session.error(ancestor.id) is not None:
                failing = ancestor.id
                break
        text = str(self.session.error(failing) or error)
        if isinstance(error, trust.CodeBlocked) or failing in self.session.blocked_ids():
            text = (
                "code from a file that did not run: only the user can approve it (in the app, "
                "or by starting the server with --trust-project-code)"
            )
        if missing := self._missing_columns(failing):
            text = f"{text} ({missing})"
        if failing == node_id:
            return text
        node = self.session[failing]
        return f"its input step {failing} ({self.step_label(node)}) fails: {text}"

    def _missing_columns(self, node_id: str) -> str:
        """Column names the step's params use that its inputs do not have ("" if none)."""
        node = self.session[node_id]
        if node.op_id not in self.registry:
            return ""
        parts = []
        for index, names in column_refs(node.record.params).items():
            if index >= len(node.parents):
                continue
            summary = self.session.summary(node.parents[index])
            if summary is None:
                continue
            have = [c.name for c in summary.columns]
            if missing := [n for n in names if n not in have]:
                shown = ", ".join(have[:MAX_SCHEMA_COLUMNS])
                parts.append(
                    f"input {node.parents[index]} has no column {missing}; it has: {shown}"
                )
        return "; ".join(parts)

    def _columns(self, node_id: str) -> dict[str, Any] | str:
        """The step's columns; what changed if that is shorter than the whole list."""
        summary = self.session.summary(node_id)
        if summary is None:
            return "not computed"
        node = self.session[node_id]
        parent = self.session.summary(node.parents[0]) if node.parents else None
        if parent is None:
            return self._schema(summary)
        if parent.columns == summary.columns:
            return "same as input"
        before = {c.name: c.dtype for c in parent.columns}
        after = {c.name: c.dtype for c in summary.columns}
        diff: dict[str, Any] = {}
        if added := {n: dtype_text(d) for n, d in after.items() if n not in before}:
            diff["added"] = added
        if removed := [n for n in before if n not in after]:
            diff["removed"] = removed
        if changed := {n: dtype_text(d) for n, d in after.items() if before.get(n, d) != d}:
            diff["changed"] = changed
        if list(after) != [n for n in before if n in after] + list(added):
            diff["order"] = list(after)[:MAX_SCHEMA_COLUMNS]
        size = len(added) + len(removed) + len(changed) + len(diff.get("order", ()))
        return diff if size < len(after) else self._schema(summary)

    @staticmethod
    def _schema(summary: frames.FrameSummary) -> dict[str, str]:
        result = {c.name: dtype_text(c.dtype) for c in summary.columns[:MAX_SCHEMA_COLUMNS]}
        more = summary.n_columns - MAX_SCHEMA_COLUMNS
        if more > 0:
            result["…"] = f"{more} more columns (inspect with columns=[...])"
        return result

    def step_result(self, node_id: str) -> dict[str, Any]:
        node = self.session[node_id]
        summary = self.session.summary(node_id)
        out: dict[str, Any] = {"id": node_id, "op": node.op_id}
        if node.name:
            out["name"] = node.name
        if summary is not None:
            out["rows"] = summary.n_rows
        out["columns"] = self._columns(node_id)
        return out

    # --- find_ops / describe_op ----------------------------------------------------------
    def find_ops(self, query: str = "", category: str | None = None, limit: int = 20) -> dict:
        ops = list(self.registry)
        if not query and not category:
            counts: dict[str, list[str]] = {}
            for op in ops:
                counts.setdefault(op.category.id, [en(op.category.title), "0"])
                counts[op.category.id][1] = str(int(counts[op.category.id][1]) + 1)
            return {
                "categories": {cid: f"{title} ({n} ops)" for cid, (title, n) in counts.items()},
                "hint": "find_ops(query='words') or find_ops(category='<id>')",
            }
        if category:
            ops = [op for op in ops if op.category.id == category]
            if not ops:
                cats = sorted({op.category.id for op in self.registry})
                raise ToolError(f"Unknown category {category!r}; categories: {', '.join(cats)}")
        words = query.lower().split()
        scored = []
        for op in ops:
            head = f"{op.id} {en(op.title)}".lower().replace("_", " ")
            body = f"{en(op.description)} {en(op.category.title)} {getattr(op, 'method', '') or ''}"
            text = f"{head} {op.id} {body}".lower()
            if all(w in text for w in words):
                scored.append((-sum(w in head for w in words), op.id, op))
        scored.sort(key=lambda s: s[:2])
        limit = max(1, min(limit, MAX_FIND))
        lines = [self._op_line(op) for _score, _id, op in scored[:limit]]
        out: dict[str, Any] = {"ops": lines}
        if len(scored) > limit:
            out["more"] = len(scored) - limit
        if not lines:
            out["hint"] = "No match: try fewer or other words, or find_ops() for the categories."
        return out

    @staticmethod
    def _op_line(op: type[Op]) -> str:
        line = f"{op.id}: {en(op.title)}"
        if description := en(op.description):
            line += f" — {description}"
        if op.n_inputs == 0:
            line += " [reader: new table]"
        elif op.n_inputs > 1 or op.variadic:
            line += f" [{op.inputs_text()} inputs]"
        if not op.available():
            line += f" [needs extra {op.extra!r}]"
        return line

    def describe_op(self, op: str) -> dict:
        found = self._op(op)
        out: dict[str, Any] = {
            "id": found.id,
            "title": en(found.title),
            "description": en(found.description),
            "category": found.category.id,
            "inputs": "none (a reader: adds a new table)"
            if found.n_inputs == 0
            else found.inputs_text(),
            "params": params_schema(found),
        }
        if found.column_kinds:
            out["column_kinds"] = list(found.column_kinds)
        if found.expression_param:
            out["expression"] = (
                f"'{found.expression_param}' is a pandas query / eval expression on column "
                "names (backticks for names with spaces); no @variables, no imports, only a "
                "few methods (.str / .dt accessors and the like)."
            )
        if found.user_code.__func__ is not Op.user_code.__func__:
            out["runs_code"] = (
                "allowed" if self.backend.allow_code else "switched off for agents here"
            )
        if not found.available():
            out["needs_extra"] = found.extra
        return out

    # --- open --------------------------------------------------------------------------
    def open(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        name: str | None = None,
        replace: bool = False,
    ) -> dict:
        file = pathlib.Path(path).expanduser()
        if not file.exists():
            raise ToolError(f"No such file: {file}")
        file = file.resolve()
        if is_project(file):
            return self._open_project(file, replace)
        try:
            op = self.formats.reader_for(file)
        except KeyError:
            readers = sorted({
                ext for r in self.formats.readers() for ext in getattr(r, "extensions", ())
            })
            raise ToolError(
                f"No reader for {file.suffix!r} files; readers: {', '.join(readers)}"
            ) from None
        if not op.available():
            raise ToolError(
                f"{op.id} needs the extra {op.extra!r} (pip install 'datacook-app[{op.extra}]')"
            )
        detected: dict[str, Any] = {}
        if params is None:
            try:
                detected = probe.detected_params(probe.detect(op.id, file))
            except Exception:  # noqa: BLE001 - detection is a guess: the defaults then
                detected = {}
            detected = {k: v for k, v in detected.items() if k in op.Params.model_fields}
        values = {"path": str(file), **detected, **(params or {})}
        spec = AddSpec(op=op.id, params=values, inputs=[], name=name)
        result = self.batch([spec])
        added = result["steps"][0]
        del added["step"]
        params_out(self.session[added["id"]].record.params, added)
        return added | {"current": result["current"]}

    def _open_project(self, file: pathlib.Path, replace: bool) -> dict:
        if not self.backend.can_open_projects:
            msg = "Projects are opened by the user in the app (File > Open); here open data files."
            raise ToolError(msg)
        if len(self.session) and not replace:
            msg = "The tree has steps: pass replace=true to replace them with the project."
            raise ToolError(msg)
        try:
            with self.backend.batch_lock:
                opened = self.backend.open_project(file)
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ToolError(f"Cannot open {file}: {e}") from None
        out: dict[str, Any] = {"opened": str(file), "steps": opened.steps}
        if opened.blocked:
            out["blocked"] = {
                "steps": list(opened.blocked),
                "why": "code from the file that the user has not approved: these steps and the "
                "steps after them do not compute. Only the user can approve them.",
            }
        if opened.converted:
            out["converted_to_code"] = list(opened.converted)
        out["tree"] = self.tree()["tree"]
        return out

    # --- batch -------------------------------------------------------------------------
    def batch(self, steps: Sequence[AddSpec | EditSpec | RemoveSpec]) -> dict:
        if not steps:
            raise ToolError("No steps.")
        with self.backend.batch_lock:
            planned = self.execute(
                lambda: self._apply(steps), lambda i: f"Step {i} ({_describe_spec(steps[i])})"
            )
            results = []
            for i, p in enumerate(planned):
                if isinstance(p.edit, edits.AddStep | edits.EditStep):
                    if p.edit.node_id not in self.session:  # removed later in the batch
                        entry = {"step": i, "id": p.edit.node_id, "removed_later": True}
                    else:
                        entry = {"step": i, **self.step_result(p.edit.node_id)}
                        if isinstance(p.edit, edits.EditStep):
                            entry["edited"] = True
                elif p.moved:
                    entry = {
                        "step": i,
                        "removed": [p.edit.node_id],
                        "moved_to_its_input": list(p.moved),
                    }
                else:
                    entry = {"step": i, "removed": list(p.removed)}
                results.append(entry)
            out: dict[str, Any] = {"steps": results, "current": self.backend.current()}
            if warnings := self._check_following(planned):
                out["warnings"] = warnings
        return out

    def execute(
        self,
        build: Callable[[], list[_Planned]],
        describe: Callable[[int], str],
        *,
        label: str | None = None,
        follow: str | None = None,
        then: Callable[[], None] | None = None,
    ) -> list[_Planned]:
        """Apply edits, compute the added / edited steps, keep them; all or nothing.

        `build` runs where the tree may change (`backend.call`) and applies the edits,
        raising `_StepError` (the edits before reverted); `describe(i)` names edit i in an
        error ("Step 2 (filter_rows)"). Then the steps are computed here; a failure reverts
        everything (unless the user already works with the new steps: `Backend.discard`).
        Kept: one undo step in the app (`label`, default: the op titles), the
        newest added step (or `follow`) becomes the current one, `then()` runs (mutation
        thread). The caller holds `backend.batch_lock`.
        """
        backend = self.backend

        def start() -> tuple[list[_Planned], list[edits.Edit], str]:
            planned = build()
            applied = [p.edit for p in planned]
            text = self._undo_text(planned) if label is None else label
            backend.begin(applied, text)
            return planned, applied, text

        try:
            planned, applied, text = backend.call(start)
        except _StepError as e:
            msg = f"{describe(e.index)} failed: {e.error}. Nothing was changed."
            raise ToolError(msg) from None

        def revert() -> bool:
            return backend.discard(applied)

        try:
            failure = self._check(planned)
        except BaseException:
            backend.post(revert)
            raise
        if failure is not None:
            index, error = failure
            outcome = "Nothing was changed."
            try:
                reverted = backend.call(revert)
            except TimeoutError:
                backend.post(revert)
                reverted = True
            if not reverted:
                ids = ", ".join(dict.fromkeys(e.node_id for e in applied))
                outcome = (
                    "The user already works with these steps, so all of them stay in the "
                    f"tree ({ids}): edit or remove them, do not add them again."
                )
            raise ToolError(f"{describe(index)} failed: {error}. {outcome}")
        if follow is None:
            added = [
                p.edit.node_id
                for p in planned
                if isinstance(p.edit, edits.AddStep) and p.edit.node_id in self.session
            ]
            follow = added[-1] if added else None

        def commit() -> None:
            backend.commit(applied, text)
            if follow is not None and follow in self.session:
                backend.follow(follow)
            if then is not None:
                then()

        try:
            backend.call(commit)
        except TimeoutError, concurrent.futures.CancelledError:
            # `commit` never ran. If it fails itself, the batch is on the undo stack already
            backend.post(revert)
            raise
        return planned

    def execute_edits(
        self,
        build: Callable[[], Sequence[edits.Edit]],
        describe: Callable[[int], str],
        *,
        label: str,
        follow: str | None = None,
        then: Callable[[], None] | None = None,
    ) -> None:
        """`execute` for edits made by `build` (mutation thread; recipes, plots)."""

        def apply() -> list[_Planned]:
            done: list[_Planned] = []
            for i, edit in enumerate(build()):
                try:
                    edit.apply(self.session)
                except Exception as e:
                    edits.revert_all(self.session, [d.edit for d in done])
                    raise _StepError(i, e) from e
                done.append(_Planned(None, edit))
            return done

        self.execute(apply, describe, label=label, follow=follow, then=then)

    def _undo_text(self, planned: Sequence[_Planned]) -> str:
        titles = [
            str(self.registry[node.op_id].title)
            for p in planned
            if isinstance(p.edit, edits.AddStep | edits.EditStep)
            and (node := self.session.get(p.edit.node_id)) is not None
            and node.op_id in self.registry
        ]
        return ", ".join(dict.fromkeys(titles)) if titles else ""

    def _apply(self, steps: Sequence[AddSpec | EditSpec | RemoveSpec]) -> list[_Planned]:
        """Build and apply each step on the current tree (mutation thread); all or nothing."""
        planned: list[_Planned] = []
        local: dict[str, str] = {}
        previous: str | None = None
        for i, spec in enumerate(steps):
            try:
                step = self._plan(spec, local, previous)
                step.edit.apply(self.session)
            except Exception as e:
                edits.revert_all(self.session, [p.edit for p in planned])
                raise _StepError(i, e) from e
            planned.append(step)
            if isinstance(spec, AddSpec):
                previous = step.edit.node_id
                if spec.ref:
                    local[spec.ref] = previous
        return planned

    def _plan(
        self, spec: AddSpec | EditSpec | RemoveSpec, local: dict[str, str], previous: str | None
    ) -> _Planned:
        session = self.session
        match spec:
            case AddSpec():
                op = self._op(spec.op)
                if not op.available():
                    raise ToolError(f"{op.id} needs the extra {op.extra!r}")
                record = self._record(op, spec.params)
                self._check_code(record)
                parents = self._inputs(op, spec.inputs, local, previous)
                return _Planned(
                    spec,
                    edits.AddStep(record, parents, new_id(), name=spec.name, comment=spec.comment),
                )
            case EditSpec():
                node = self.node(spec.edit, local)
                record = None
                if spec.params:
                    op = self._op(node.op_id)
                    record = self._record(op, node.record.params.model_dump() | spec.params)
                    self._check_code(record)
                return _Planned(
                    spec, edits.EditStep(node.id, record, name=spec.name, comment=spec.comment)
                )
            case RemoveSpec():
                node = self.node(spec.remove, local)
                if spec.keep_following:
                    moved = tuple(c.id for c in session.children(node.id))
                    return _Planned(spec, edits.RemoveStep(node.id), moved=moved)
                removed = (node.id, *session.descendants(node.id))
                return _Planned(spec, edits.RemoveSubtree(node.id), removed=removed)
        raise ToolError("unknown step kind")

    def _inputs(
        self,
        op: type[Op],
        inputs: str | list[str] | None,
        local: dict[str, str],
        previous: str | None,
    ) -> tuple[str, ...]:
        if inputs is None:
            if op.n_inputs == 0:
                return ()
            if op.n_inputs > 1:
                raise ToolError(f"{op.id} takes {op.inputs_text()} inputs: give them in 'inputs'")
            default = previous or self.backend.current()
            if default is None:
                raise ToolError("No step to add it to: `open` a data file first.")
            return (default,)
        refs = [inputs] if isinstance(inputs, str) else inputs
        parents = tuple(self.node(ref, local).id for ref in refs)
        if not op.takes(len(parents)):
            raise ToolError(f"{op.id} takes {op.inputs_text()} input(s), got {len(parents)}")
        return parents

    def _check(self, planned: Sequence[_Planned]) -> tuple[int, str] | None:
        """Compute the added and edited steps (worker thread); the first failure, if any."""
        for i, p in enumerate(planned):
            if not isinstance(p.edit, edits.AddStep | edits.EditStep):
                continue
            nid = p.edit.node_id
            if nid not in self.session:
                continue  # removed again by a later step of the batch
            try:
                self.session.materialize(nid)
            except Exception as e:  # noqa: BLE001 - any op failure is the agent's answer
                return i, self.error_text(nid, e)
        return None

    def _check_following(self, planned: Sequence[_Planned]) -> list[str]:
        """Compute a few steps after edited / removed ones: what the change broke."""
        own = {p.edit.node_id for p in planned}
        following: dict[str, None] = {}
        for p in planned:
            match p.edit:
                case edits.EditStep(record=record) if record is not None:
                    roots = [p.edit.node_id]
                case edits.RemoveStep():
                    roots = list(p.moved)
                case _:
                    continue
            for root in roots:
                if root not in self.session:
                    continue
                ids = (root,) if p.moved else ()
                for nid in (*ids, *self.session.descendants(root)):
                    if nid not in own:
                        following[nid] = None
        warnings = []
        order = {nid: i for i, nid in enumerate(tables.tree_order(self.session))}
        todo = sorted(following, key=lambda n: order.get(n, 0))
        for nid in todo[:DOWNSTREAM_CHECKS]:
            try:
                self.session.materialize(nid)
            except Exception as e:  # noqa: BLE001
                label = self.step_label(self.session[nid])
                text = self.error_text(nid, e)
                warnings.append(f"step {nid} ({label}) after the change fails: {text}")
        if len(todo) > DOWNSTREAM_CHECKS:
            warnings.append(
                f"{len(todo) - DOWNSTREAM_CHECKS} more following steps were not checked"
            )
        return warnings

    # --- preview -----------------------------------------------------------------------
    def preview(
        self,
        op: str,
        params: dict[str, Any] | None = None,
        inputs: str | list[str] | None = None,
        rows: int = 10,
    ) -> dict:
        found = self._op(op)
        record = self._record(found, params or {})
        self._check_code(record)
        parents = self._inputs(found, inputs, {}, None)
        try:
            frame = self.session.evaluate(record, parents)
        except Exception as e:  # noqa: BLE001
            failing = next((p for p in parents if self.session.error(p) is not None), None)
            text = self.error_text(failing, e) if failing else str(e)
            raise ToolError(f"{found.id} failed: {text}") from None
        summary = frames.summary(frame)
        out: dict[str, Any] = {"op": found.id, "inputs": list(parents), "rows": len(frame)}
        input_summary = self.session.summary(parents[0]) if parents else None
        same = input_summary is not None and input_summary.columns == summary.columns
        out["columns"] = "same as input" if same else self._schema(summary)
        out |= self._data(frame, 0, rows, None)
        return out

    # --- inspect -----------------------------------------------------------------------
    def inspect(
        self,
        step: str | None = None,
        rows: int = 10,
        offset: int = 0,
        columns: list[str] | None = None,
        profile: bool | list[str] = False,
    ) -> dict:
        node = self.step_or_current(step)
        nid = node.id
        out: dict[str, Any] = {"id": nid}
        if node.name:
            out["name"] = node.name
        out["op"] = node.op_id
        if node.op_id in self.registry:
            params_out(node.record.params, out)
        if node.comment:
            out["comment"] = node.comment
        out["inputs"] = list(node.parents)
        out["following"] = [c.id for c in self.session.children(nid)]
        if node.plots:
            out["plots"] = [plot_line(i, record) for i, record in enumerate(node.plots)]
        selection = self.backend.selection()
        if selection.step == nid:
            out["selected_by_user"] = True
            if selection.column:
                out["selected_column"] = selection.column
        try:
            frame = self.session.materialize(nid)
        except Exception as e:  # noqa: BLE001
            out["error"] = self.error_text(nid, e)
            return out
        summary = self.session.summary(nid) or frames.summary(frame)
        out["rows"] = summary.n_rows
        out["columns"] = self._schema(summary)
        names = [str(c) for c in frame.columns]
        if columns:
            unknown = [c for c in columns if c not in names]
            if unknown:
                have = ", ".join(names[:MAX_SCHEMA_COLUMNS])
                raise ToolError(f"Unknown columns {unknown}; the step has: {have}")
        out |= self._data(frame, offset, rows, columns)
        if profile:
            wanted = profile if isinstance(profile, list) else (columns or names)
            unknown = [c for c in wanted if c not in names]
            if unknown:
                raise ToolError(f"Unknown columns {unknown}")
            labels = _labels(frame)
            shown = wanted[:MAX_DATA_COLUMNS]
            profiles, sampled = frames.profile(frame, [labels[c] for c in shown])
            out["profile"] = dict(zip(shown, profiles.values(), strict=True))
            notes = []
            if len(wanted) > MAX_DATA_COLUMNS:
                notes.append(f"first {MAX_DATA_COLUMNS} of {len(wanted)} columns")
            if sampled is not None:
                notes.append(
                    f"profiled a random sample of {sampled:,} of {len(frame):,} rows: "
                    "mean, std, distinct_in_sample, top_in_sample are of the sample; missing, "
                    "min, max, true of every row"
                )
            if notes:
                out["profile_note"] = "; ".join(notes)
        return out

    def _data(self, frame: Any, offset: int, rows: int, columns: list[str] | None) -> dict:
        rows = max(0, min(rows, MAX_ROWS))
        offset = max(0, offset)
        names = [str(c) for c in frame.columns]
        shown = columns or names
        out: dict[str, Any] = {}
        if len(shown) > MAX_DATA_COLUMNS:
            out["data_note"] = (
                f"first {MAX_DATA_COLUMNS} of {len(shown)} columns; pass columns=[...] for others"
            )
            shown = shown[:MAX_DATA_COLUMNS]
        if rows:
            labels = _labels(frame)
            picked = None if shown == names else [labels[c] for c in shown]
            window = frames.window(frame, offset, offset + rows, picked)
            text = frames.text_table(window, width=CELL_WIDTH)
            out["data"] = clip(text, MAX_TEXT, "ask for fewer rows or columns")
            if offset or len(window) < len(frame):
                out["data_rows"] = (
                    f"{offset}-{offset + len(window) - 1} of {len(frame)}"
                    if len(window)
                    else f"none (offset {offset} of {len(frame)})"
                )
        return out

    # --- tree / code ---------------------------------------------------------------------
    def tree(self) -> dict:
        session = self.session
        order = tables.tree_order(session)
        selection = self.backend.selection()
        current = self.backend.current()
        blocked = set(session.blocked_ids())
        depth: dict[str, int] = {}
        lines = []
        for nid in order:
            node = session[nid]
            first = node.parents[0] if node.parents else None
            line_depth = 0
            after = ""
            if first is not None:
                siblings = [c.id for c in session.children(first) if c.parents[0] == first]
                line_depth = depth.get(first, 0) + (siblings[:1] != [nid])
                if siblings[:1] != [nid]:
                    after = f"after {first}: "
            depth[nid] = line_depth
            label = self.step_label(node)
            if not node.parents:  # a reader: its file, not the whole path
                brief = repr(tables.table_name(session, nid)) if not node.name else ""
            elif node.op_id in self.registry:
                brief = params_brief(node.record.params, 80)
            else:
                brief = ""
            line = f"{'  ' * line_depth}{nid} {after}{label}"
            if brief and brief != "{}":
                line += f" {brief}"
            if len(node.parents) > 1:
                line += f" (inputs: {', '.join(node.parents)})"
            summary = session.summary(nid)
            line += f" [{summary.n_rows} x {summary.n_columns}]" if summary else " [not computed]"
            if node.plots:
                line += f" [{len(node.plots)} plot{'s' if len(node.plots) > 1 else ''}]"
            if nid in blocked:
                line += " [code not approved]"
            elif (error := session.error(nid)) is not None:
                line += f" [error: {str(error)[:120]}]"
            if nid == selection.step:
                line += " ← selected by the user"
            elif nid == current and selection.step is None:
                line += " ← current"
            lines.append(line)
        text = "\n".join(lines) if lines else "(empty: open a data file)"
        out: dict[str, Any] = {
            "steps": len(order),
            "tree": clip(text, MAX_TEXT, "too many steps to list"),
        }
        if selection.step:
            out["selected"] = selection.step
            if selection.column:
                out["selected_column"] = selection.column
        elif current:
            out["current"] = current
        return out

    def code(self, step: str | None = None) -> dict:
        if step:
            node = self.node(step)
            text = self.session.code([node.id])
        else:
            text = self.session.code()
        lines = text.count("\n") + 1 if text else 0
        return {
            "lines": lines,
            "code": clip(text, MAX_CODE, "save(path='….py') writes the whole script"),
        }

    # --- save ----------------------------------------------------------------------------
    def save(
        self,
        path: str,
        step: str | None = None,
        options: dict[str, Any] | None = None,
        format: str | None = None,  # noqa: A002 - the tool's argument name
    ) -> dict:
        file = pathlib.Path(path).expanduser().resolve()
        if not file.parent.is_dir():
            raise ToolError(f"No such folder: {file.parent}")
        if is_project(file):
            try:
                self.backend.save_project(file)
            except OSError as e:
                raise ToolError(f"Cannot save {file}: {e}") from None
            return {"saved": str(file), "what": "project", "steps": len(self.session)}
        try:
            writer = self.formats.writers[format] if format else self.formats.writer_for(file)
        except KeyError:
            if format:
                ids = ", ".join(self.formats.writers.ids())
                raise ToolError(f"Unknown format {format!r}; formats: {ids}") from None
            exts = sorted({e for w in self.formats.writers for e in w.extensions})
            msg = f"Cannot save {file.suffix!r} files; formats: {', '.join(exts)}"
            raise ToolError(msg) from None
        if not writer.available():
            raise ToolError(f"Saving {file.suffix} files needs the extra {writer.extra!r}")
        values = dict(options or {})
        notebook = issubclass(writer, NotebookWriter)
        if writer.id == "script" or notebook:
            values.setdefault("whole_tree", step is None)
            node = self.node(step) if step else None
        else:
            node = self.step_or_current(step)
        try:
            params = writer.Params.model_validate(writer.options_for(file, values))
        except pydantic.ValidationError as e:
            raise ToolError(f"{writer.id} options: {validation_text(e)}") from None
        try:
            if node is None and issubclass(writer, NotebookWriter):  # the whole tree
                files.write_text(file, writer.text(self.session, None))
            elif node is None:  # the whole tree's script
                plots = bool(getattr(params, "plots", False))
                files.write_text(file, self.session.code(plots=plots))
            else:
                writer.write(self.session, node.id, file, params)
        except Exception as e:  # noqa: BLE001 - OS errors, a failing step: tell the agent
            reason = self.error_text(node.id, e) if node is not None else str(e)
            raise ToolError(f"Cannot save {file}: {reason}") from None
        out: dict[str, Any] = {"saved": str(file), "what": writer.id, "bytes": file.stat().st_size}
        if node is not None:
            out["step"] = node.id
        return out

    # --- console -------------------------------------------------------------------------
    def _console(self) -> Console:
        if not self.backend.allow_code:
            msg = (
                "The console runs Python code, which is switched off for agents here. Ask "
                "the user to allow agents to run code."
            )
            raise ToolError(msg)
        console = self.backend.console()
        if console is None:
            msg = (
                "The console needs the extra 'console': pip install 'datacook-app[console]' "
                "(headless: uvx --from 'datacook-app[mcp,console]' datacook-app mcp)."
            )
            raise ToolError(msg)
        return console

    def console_run(self, code: str, timeout: float = DEFAULT_TIMEOUT) -> ToolResult:
        console = self._console()
        if not code.strip():
            raise ToolError("No code.")
        if code.strip() in self._blocked_code():
            msg = "This is the code of a step from a file that the user has not approved."
            raise ToolError(msg)
        timeout = max(1.0, min(timeout, MAX_TIMEOUT))
        try:
            execution = console.run(code, timeout)
        except (OSError, RuntimeError) as e:
            raise ToolError(f"The console failed: {e}") from None
        data, images = execution_result(execution)
        return ToolResult(content=as_content(data, images), structured_content=data)

    def console_send(self, step: str | None = None, name: str = "df") -> dict:
        console = self._console()
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ToolError(f"{name!r} is not a Python variable name.")
        node = self.step_or_current(step)
        try:
            execution = console.send(node.id, name)
        except (OSError, RuntimeError) as e:
            raise ToolError(f"The console failed: {e}") from None
        except Exception as e:  # noqa: BLE001 - the step fails to compute
            raise ToolError(f"Cannot send {node.id}: {self.error_text(node.id, e)}") from None
        if execution.timed_out:
            raise ToolError("The console did not take the table in time (busy? interrupt it).")
        if execution.status != "ok":
            error = execution.error or {}
            raise ToolError(f"Cannot send {node.id}: {error.get('ename')}: {error.get('evalue')}")
        summary = self.session.summary(node.id)
        out: dict[str, Any] = {"sent": node.id, "as": name}
        if summary is not None:
            out |= {"rows": summary.n_rows, "columns": summary.n_columns}
        if name == "df":
            out["note"] = (
                "console_step_code gives the code that changed df since, as a custom_code "
                "step after this step (batch)"
            )
        return out

    def console_vars(self) -> dict:
        console = self._console()
        try:
            variables = console.variables()
        except (OSError, RuntimeError) as e:
            raise ToolError(f"The console failed: {e}") from None
        lines = []
        for v in variables:
            line = f"{v['name']}: {v['type']}"
            if "shape" in v:
                line += f" shape {tuple(v['shape'])}"
            elif "len" in v:
                line += f" len {v['len']}"
            if "value" in v:
                line += f" = {v['value']}"
            lines.append(line)
        return {"variables": lines} if lines else {"variables": [], "note": "no variables yet"}

    def console_interrupt(self) -> dict:
        try:
            self._console().interrupt()
        except (OSError, RuntimeError) as e:
            raise ToolError(f"The console failed: {e}") from None
        return {"interrupted": True}

    def console_restart(self) -> dict:
        try:
            self._console().restart()
        except (OSError, RuntimeError) as e:
            raise ToolError(f"The console failed: {e}") from None
        return {"restarted": True, "note": "a fresh console: its variables are gone"}

    def console_step_code(self) -> dict:
        try:
            sent, code = self._console().step_code()
        except (OSError, RuntimeError) as e:
            raise ToolError(f"The console failed: {e}") from None
        if sent is None:
            msg = "No table was sent to the console as df (console_send) since it started."
            raise ToolError(msg)
        if not code:
            return {"after": sent, "code": "", "note": "nothing changed df since it was sent"}
        return {
            "after": sent,
            "code": clip(code, MAX_CODE, "the code is long: check it in the console"),
            "note": 'add it with batch [{"op": "custom_code", "params": {"code": ...}, '
            '"inputs": "<after>"}]',
        }
