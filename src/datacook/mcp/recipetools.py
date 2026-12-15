"""Recipe tools: the recipe library, recipes from steps, applying them (Qt-free).

A recipe (`engine.recipes`) is a saved sequence of steps with relative inputs: applied to a
step it adds those steps after it; an import recipe starts with a reader and runs on files.
The library is a folder of `.datacookrecipe` files (`Backend.recipe_library`: the app's).

Applying is all or nothing like a batch (the app: one undo step "Agent: Apply recipe …"):
the required columns of every target are checked first (the error lists the missing ones
per step), then the new steps are computed; a failure removes them again.

Code: a recipe with code steps (`trust.recipe_code_steps`: "Custom code", and filters /
formulas that load as code) runs only if the user approved that code (`Backend.approved`:
the app's `trusted_code`, the same list headless), and never where agents may not run code
(`--no-code`, "Agents may run code" off). The agent cannot approve code: a recipe it saves
with code steps needs the user's approval in the app before it can apply it.
"""

import contextlib
import difflib
import pathlib
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError

from datacook.engine import edits, recipes, trust
from datacook.engine.recipes import INPUT, RecipeError
from datacook.i18n import _
from datacook.mcp.tools import MAX_PARAMS, MAX_SCHEMA_COLUMNS, params_brief, params_data


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.recipes import LibraryEntry, PlannedNode, Recipe
    from datacook.mcp.tools import Tools


MAX_RECIPES = 100
"""Recipes listed per call."""
MAX_DESCRIPTION = 300
MAX_APPLIED = 20
"""Applications (targets / files) listed in the result of `apply_recipe`."""
MAX_LISTED_COLUMNS = 30


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _kind(recipe: Recipe) -> str:
    return "import (starts with a reader: run on files)" if recipe.is_import else "step"


class RecipeTools:
    def __init__(self, tools: Tools) -> None:
        self.tools = tools
        self.backend = tools.backend
        self.session = tools.session
        self.registry = tools.registry

    # --- lookups ----------------------------------------------------------------------
    def _find(self, name: str) -> tuple[LibraryEntry, Recipe]:
        """A library recipe by name (case ignored) or file name."""
        entries = self.backend.recipe_library().entries()
        matches = [e for e in entries if e.recipe is not None and e.name == name]
        if not matches:
            matches = [
                e for e in entries if e.recipe is not None and e.name.casefold() == name.casefold()
            ]
        if not matches:
            matches = [e for e in entries if name in (e.path.name, e.path.stem)]
        if len(matches) > 1:
            files = ", ".join(e.path.name for e in matches)
            raise ToolError(f"Several recipes are named {name!r} ({files}): use the file name.")
        if not matches:
            names = [e.name for e in entries if e.recipe is not None]
            close = difflib.get_close_matches(name, names, n=3)
            hint = f" Did you mean: {', '.join(close)}?" if close else " `recipes` lists them."
            raise ToolError(f"No recipe {name!r} in the library.{hint}")
        entry = matches[0]
        if entry.recipe is None:
            raise ToolError(f"The recipe file {entry.path.name} cannot be read: {entry.error}")
        return entry, entry.recipe

    def _code(self, recipe: Recipe) -> tuple[list[trust.CodeStep], str]:
        """The recipe's code steps and what that means for the agent."""
        steps = trust.recipe_code_steps(recipe, self.registry)
        if not steps:
            return steps, "none"
        if not self.backend.allow_code:
            return steps, "has code steps: switched off for agents here"
        if self.backend.approved(steps):
            return steps, "approved by the user"
        return steps, "not approved by the user: only the user can run it (in the app)"

    # --- recipes (list / describe) -----------------------------------------------------
    def recipes(self, name: str | None = None) -> dict:
        if name is not None:
            return self._describe(name)
        library = self.backend.recipe_library()
        entries = library.entries()
        listed: list[dict[str, Any]] = []
        for entry in entries[:MAX_RECIPES]:
            recipe = entry.recipe
            if recipe is None:
                listed.append({"file": entry.path.name, "error": entry.error})
                continue
            item: dict[str, Any] = {
                "name": recipe.name,
                "steps": len(recipe.steps),
                "applies_to": _kind(recipe),
            }
            if recipe.required_columns:
                item["required_columns"] = list(recipe.required_columns[:MAX_LISTED_COLUMNS])
            item["code"] = self._code(recipe)[1]
            if recipe.description:
                item["description"] = _cut(recipe.description, MAX_DESCRIPTION)
            listed.append(item)
        out: dict[str, Any] = {"folder": str(library.folder), "recipes": listed}
        if len(entries) > MAX_RECIPES:
            out["more"] = len(entries) - MAX_RECIPES
        if not entries:
            out["hint"] = "The library is empty: save_recipe makes one from steps."
        return out

    def _describe(self, name: str) -> dict:
        entry, recipe = self._find(name)
        steps = []
        for i, step in enumerate(recipe.steps, 1):
            item: dict[str, Any] = {"step": i, "op": step.record.op_id}
            if step.name:
                item["name"] = step.name
            data = params_data(step.record.params)
            item["params"] = (
                data
                if len(str(data)) <= MAX_PARAMS
                else params_brief(step.record.params, MAX_PARAMS)
            )
            item["inputs"] = [
                "input" if ref == INPUT else (ref + 1 if isinstance(ref, int) else ref)
                for ref in step.inputs
            ]
            if step.comment:
                item["comment"] = step.comment
            steps.append(item)
        code_steps, status = self._code(recipe)
        out: dict[str, Any] = {
            "name": recipe.name,
            "file": entry.path.name,
            "applies_to": _kind(recipe),
        }
        if recipe.description:
            out["description"] = recipe.description
        if recipe.required_columns:
            out["required_columns"] = list(recipe.required_columns)
        out["steps"] = steps
        out["code"] = status
        if code_steps:
            out["code_steps"] = [
                {"step": int(s.key), "op": s.op_id, "code": trust.printable(s.code)}
                for s in code_steps
            ]
        out["inputs_note"] = '"input": the step the recipe is applied to; numbers: its steps'
        return out

    # --- save_recipe ------------------------------------------------------------------
    def save_recipe(
        self,
        name: str,
        step: str | None = None,
        description: str = "",
        following: bool = False,
        after: str | None = None,
        replace: bool = False,
    ) -> dict:
        name = name.strip()
        if not name:
            raise ToolError("A recipe needs a name.")
        node = self.tools.step_or_current(step)
        if following and after is not None:
            raise ToolError("Give `following` (the step and the steps after it) or `after`.")
        start = self.tools.node(after) if after is not None else None
        # its input computed: the required columns are then every column of it the steps use
        outside = [start.id] if start is not None else list(node.parents) if following else []
        for nid in outside:
            with contextlib.suppress(Exception):  # failing: the columns the steps name
                self.session.materialize(nid)
        try:
            if following:
                recipe = recipes.from_subtree(
                    self.session, node.id, name=name, description=description
                )
            else:
                recipe = recipes.from_path(
                    self.session,
                    node.id,
                    start=start.id if start is not None else None,
                    name=name,
                    description=description,
                )
        except RecipeError as e:
            raise ToolError(f"Cannot make the recipe: {e}") from None
        library = self.backend.recipe_library()
        same = [
            e
            for e in library.entries()
            if e.recipe is not None and e.name.casefold() == name.casefold()
        ]
        if same and not replace:
            msg = (
                f"The library has a recipe named {same[0].name!r} ({same[0].path.name}): "
                "pass replace=true to overwrite it, or use another name."
            )
            raise ToolError(msg)
        try:
            if same:
                path = same[0].path
                recipe.save(path)
            else:
                path = library.save(recipe)
        except OSError as e:
            raise ToolError(f"Cannot save the recipe: {e}") from None
        self.backend.call(self.backend.recipes_changed)
        code_steps, status = self._code(recipe)
        out: dict[str, Any] = {
            "saved": recipe.name,
            "file": str(path),
            "steps": len(recipe.steps),
            "applies_to": _kind(recipe),
        }
        if recipe.required_columns:
            out["required_columns"] = list(recipe.required_columns)
        out["code"] = status
        if code_steps and not self.backend.approved(code_steps):
            out["note"] = (
                "It has code steps: applying it needs the user's approval in the app "
                "(they apply it once there); agents cannot approve code."
            )
        return out

    # --- apply_recipe -----------------------------------------------------------------
    def apply_recipe(
        self,
        recipe: str,
        steps: str | list[str] | None = None,
        files: list[str] | None = None,
    ) -> dict:
        _entry, found = self._find(recipe)
        code_steps, _status = self._code(found)
        if code_steps:
            listed = ", ".join(f"{s.key} ({s.op_id})" for s in code_steps)
            if not self.backend.allow_code:
                msg = (
                    f"Recipe {found.name!r} runs Python code (steps {listed}), which is switched "
                    "off for agents here."
                )
                raise ToolError(msg)
            if not self.backend.approved(code_steps):
                msg = (
                    f"Recipe {found.name!r} has code steps (steps {listed}) the user has not "
                    "approved: only the user can run it (applying it once in the app's Recipes "
                    "dock approves it). Its other steps can be added with batch."
                )
                raise ToolError(msg)
        if steps == [] or files == []:
            raise ToolError("Empty steps / files: leave them out for the default.")
        if found.is_import:
            targets, plans = self._import_plans(found, steps, files)
        else:
            targets, plans = self._step_plans(found, steps, files)
        flat: list[tuple[int, int, PlannedNode]] = [
            (a, k, p) for a, planned in enumerate(plans) for k, p in enumerate(planned)
        ]

        def build() -> list[edits.Edit]:
            return [
                edits.AddStep(p.record, p.parents, p.node_id, name=p.name, comment=p.comment)
                for _a, _k, p in flat
            ]

        def describe(i: int) -> str:
            a, k, p = flat[i]
            return f"Recipe step {k + 1} ({p.record.op_id}) on {targets[a]}"

        leaves = found.leaves()
        leaf = leaves[-1] if leaves else -1
        label = str(_("Apply recipe {name}")).format(name=found.name)
        with self.backend.batch_lock:
            self.tools.execute_edits(build, describe, label=label, follow=plans[-1][leaf].node_id)
            applied = []
            for a, planned in enumerate(plans[:MAX_APPLIED]):
                applied.append({
                    "to": targets[a],
                    "steps": [p.node_id for p in planned],
                    "result": self.tools.step_result(planned[leaf].node_id),
                })
            out: dict[str, Any] = {"recipe": found.name, "applied": applied}
            if len(plans) > MAX_APPLIED:
                out["more"] = f"{len(plans) - MAX_APPLIED} more applications (see tree)"
            out["current"] = self.backend.current()
        return out

    def _import_plans(
        self, recipe: Recipe, steps: str | list[str] | None, files: Sequence[str] | None
    ) -> tuple[list[str], list[list[PlannedNode]]]:
        if steps:
            msg = (
                f"{recipe.name!r} is an import recipe (it starts with a reader): give files, or "
                "nothing to read the file it was made from."
            )
            raise ToolError(msg)
        registry = self.registry
        if not files:
            try:
                return ["the recipe's own file"], [recipes.plan(recipe, registry=registry)]
            except RecipeError as e:
                raise ToolError(str(e)) from None
        targets, plans = [], []
        for name in files:
            path = pathlib.Path(name).expanduser()
            if not path.is_file():
                raise ToolError(f"No such file: {path}. Nothing was changed.")
            path = path.resolve()
            try:
                plans.append(recipes.plan(recipe, path=path, registry=registry))
            except RecipeError as e:
                raise ToolError(f"{path.name}: {e}. Nothing was changed.") from None
            targets.append(f"file {path.name}")
        return targets, plans

    def _step_plans(
        self, recipe: Recipe, steps: str | list[str] | None, files: Sequence[str] | None
    ) -> tuple[list[str], list[list[PlannedNode]]]:
        if files:
            msg = (
                f"{recipe.name!r} applies to steps, not files (it does not start with a "
                "reader): give steps."
            )
            raise ToolError(msg)
        refs = [steps] if isinstance(steps, str) else (steps or [None])
        nodes = [self.tools.step_or_current(ref) for ref in refs]
        problems = []
        for node in nodes:
            try:
                columns = recipes.input_columns(self.session, node.id)
            except Exception as e:  # noqa: BLE001 - the target fails to compute
                text = self.tools.error_text(node.id, e)
                raise ToolError(f"Step {node.id} fails: {text}. Nothing was changed.") from None
            if missing := recipe.missing_columns(columns):
                have = ", ".join(columns[:MAX_SCHEMA_COLUMNS])
                problems.append(
                    f"step {node.id} ({self.tools.step_label(node)}) has no column "
                    f"{', '.join(missing)} (it has: {have})"
                )
        if problems:
            needed = ", ".join(recipe.required_columns)
            msg = (
                f"Recipe {recipe.name!r} needs the columns {needed}: {'; '.join(problems)}. "
                "Nothing was changed."
            )
            raise ToolError(msg)
        try:
            plans = [recipes.plan(recipe, node.id, registry=self.registry) for node in nodes]
        except RecipeError as e:
            raise ToolError(str(e)) from None
        return [f"step {node.id}" for node in nodes], plans
