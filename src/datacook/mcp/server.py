"""The fastmcp server: the tools of `mcp.tools` with descriptions and the workflow text."""

from typing import TYPE_CHECKING, Annotated, Any

from fastmcp import FastMCP
from fastmcp.tools.base import ToolResult
from mcp.types import ToolAnnotations
from pydantic import Field

from datacook.mcp import plottools, tools as tools_mod
from datacook.mcp.console import DEFAULT_TIMEOUT, MAX_TIMEOUT
from datacook.mcp.plottools import PlotTools
from datacook.mcp.recipetools import RecipeTools
from datacook.mcp.tools import MAX_ROWS, StepSpec, Tools


if TYPE_CHECKING:
    from datacook.mcp.backend import Backend


INSTRUCTIONS = f"""\
DataCook builds a table analysis as a tree of steps. Each step is an op (a pandas operation \
with typed params) on the table of its input step; DataCook computes the tables on demand and \
generates the pandas code of every step. The user sees the steps and the code: live in the \
DataCook app, or in the saved project and script. Prefer ops over custom code: they give \
readable code and steps the user can edit.

Workflow:
1. `open` a data file (CSV, Parquet, Excel, JSON, Feather, SQLite; reader options are \
detected), or `tree` to see the steps there are. In the app, `tree` and `inspect` say which \
step the user selected: "this table" means that step.
2. `inspect` a step: rows, columns with dtypes, a few rows of data; `profile=true` gives \
column statistics (missing, distinct, range, most common values).
3. `find_ops` with words ("group", "fill missing", "rename", "date parts") gives op ids; \
`describe_op` gives an op's params as JSON schema, including which params take column \
names ("x-columns").
4. `batch` adds, edits and removes steps, all or nothing: when a step fails (invalid params, \
an unknown column, an error computing it) nothing changes and the error names the step. An \
added step goes after the step added before it in the batch (the first one: after the \
current step) unless `inputs` names others; give a step a `ref` and use "$ref" later in the \
batch. Each step's result says its rows and columns ("same as input" if unchanged). Edit \
params instead of adding a correcting step.
5. `preview` computes an op without adding it (try a filter expression first).
6. `code` shows the pandas script (the whole tree, or the steps leading to one step); `save` \
writes a project (.datacook), a script (.py), a notebook (.ipynb; marimo: .py with \
format='marimo') or a step's table (.csv, .parquet, .xlsx, .json, .feather).

Dtypes are pandas' pyarrow-backed ones, shown short ("int64" is int64[pyarrow], "string" \
is large_string[pyarrow], "category" a dictionary column); in params (astype) use the full \
names.

Recipes: saved sequences of steps in the user's recipe library. `recipes` lists them (steps, \
required columns, code) or describes one; `apply_recipe` adds a recipe's steps after a step \
(all or nothing; a missing required column is an error that lists them; the result is a new \
branch) or runs an import recipe (it starts with a reader) on files; `save_recipe` saves the \
steps leading to a step as a recipe (`after`: only the steps after that one; `following`: the \
step and the steps after it). A recipe with code steps runs only if the user approved its code \
in the app.

Plots: `plot_kinds` lists the kinds (line, scatter, histogram, bar, box, heatmap) and their \
params. `save_plot` saves a plot on a step (it goes into the project and the script; in the \
app the user sees it in the Plot dock), `remove_plot` removes one, `inspect` lists a step's \
plots. `render_plot` returns a plot as a PNG image (a saved one, or a kind + params without \
saving): look at it before you describe what the data shows.

Console (where agents may run code): an IPython console with pandas as `pd`, numpy as `np`. \
`console_send` puts a step's table there as `df` (a copy: the step does not change), \
`console_run` runs code (in the app the user sees it, marked `# agent`; output, results, \
errors and plots come back), `console_vars` lists the variables, `console_interrupt` / \
`console_restart` stop it. Use it to explore; what should stay goes into steps: \
`console_step_code` gives the code that changed `df`, for a custom_code step via `batch`.

Rules: filter / formula expressions (filter_rows, calculate_columns) are pandas query / eval \
syntax on column names (backticks around names with spaces), without @variables and with only \
a few methods. A step is named by its id (12 hex characters) or a unique step name. Steps \
from a project file whose code the user has not approved stay blocked: only the user can run \
them. Outputs are bounded: at most {MAX_ROWS} rows and {tools_mod.MAX_DATA_COLUMNS} columns of \
data per call; ask for what you need (rows, offset, columns).
"""

_READ = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
_WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
_RUN = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)
"""Console tools: arbitrary code on this computer."""
_CHANGE = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

type StepRef = Annotated[
    str | None, Field(description="Step id or unique name; default: the current / selected step.")
]
type Params = Annotated[dict[str, Any] | None, Field(description="The op's params (describe_op).")]


def create_server(backend: Backend, *, name: str = "datacook") -> FastMCP:
    """A fastmcp server whose tools work on `backend` (headless session or the app)."""
    from datacook import __version__

    tools = Tools(backend)
    recipe_tools = RecipeTools(tools)
    plot_tools = PlotTools(tools)
    mcp = FastMCP(name, instructions=INSTRUCTIONS, version=__version__)

    @mcp.tool(annotations=_READ)
    def find_ops(
        query: Annotated[str, Field(description="Words to look for (all must match).")] = "",
        category: Annotated[str | None, Field(description="Only this category id.")] = None,
        limit: Annotated[int, Field(ge=1, le=tools_mod.MAX_FIND)] = 20,
    ) -> dict:
        """Find ops (operations) by words or category: `id: Title — what it does`.

        Without arguments: the categories.
        """
        return tools.find_ops(query, category, limit)

    @mcp.tool(annotations=_READ)
    def describe_op(op: Annotated[str, Field(description="Op id.")]) -> dict:
        """An op's params (JSON schema; "x-columns": the param takes column names), inputs."""
        return tools.describe_op(op)

    @mcp.tool(annotations=_WRITE)
    def open(  # noqa: A001
        path: Annotated[str, Field(description="Data file, or a .datacook project (headless).")],
        params: Annotated[
            dict[str, Any] | None,
            Field(description="Reader params (default: detected from the file)."),
        ] = None,
        name: Annotated[str | None, Field(description="Step name.")] = None,
        replace: Annotated[
            bool, Field(description="A project replaces the steps there are.")
        ] = False,
    ) -> dict:
        """Read a data file as a new table (a reader step), or open a project (headless only).

        Returns the step: rows, columns with dtypes, the reader params used.
        """
        return tools.open(path, params, name, replace)

    @mcp.tool(annotations=_CHANGE)
    def batch(
        steps: Annotated[
            list[StepSpec],
            Field(
                description=(
                    'Steps in order: add {"op", "params", "inputs"?, "name"?, "ref"?}, edit '
                    '{"edit": step, "params"?, "name"?, "comment"?}, remove {"remove": step, '
                    '"keep_following"?}.'
                ),
                min_length=1,
            ),
        ],
    ) -> dict:
        """Add, edit and remove steps, all or nothing (a failing step changes nothing).

        Every added or edited step is computed; its result: rows and columns. Example:
        [{"op": "filter_rows", "params": {"expr": "amount > 0"}},
         {"op": "groupby_aggregate", "params": {"by": ["region"], "aggregations":
          [{"column": "amount", "func": "sum"}]}, "name": "Amount per region"}]
        """
        return tools.batch(steps)

    @mcp.tool(annotations=_READ)
    def preview(
        op: Annotated[str, Field(description="Op id.")],
        params: Params = None,
        inputs: Annotated[
            str | list[str] | None,
            Field(description="Input step(s); default: the current step (readers: none)."),
        ] = None,
        rows: Annotated[int, Field(ge=0, le=MAX_ROWS)] = 10,
    ) -> dict:
        """Compute an op on its input(s) without adding a step: rows, columns, first rows."""
        return tools.preview(op, params, inputs, rows)

    @mcp.tool(annotations=_READ)
    def inspect(
        step: StepRef = None,
        rows: Annotated[int, Field(ge=0, le=MAX_ROWS, description="Rows of data.")] = 10,
        offset: Annotated[int, Field(ge=0, description="First row of the data.")] = 0,
        columns: Annotated[
            list[str] | None, Field(description="Only these columns in data / profile.")
        ] = None,
        profile: Annotated[
            bool | list[str],
            Field(
                description=(
                    "Column statistics (true or column names); steps over 1M rows: of a "
                    "random sample (see profile_note), missing / min / max of every row."
                )
            ),
        ] = False,
    ) -> dict:
        """A step: op, params, inputs, rows, columns with dtypes, a window of rows, profile."""
        return tools.inspect(step, rows, offset, columns, profile)

    @mcp.tool(annotations=_READ)
    def tree() -> dict:
        """All steps, one line each: id, name / op, params, [rows x columns], errors.

        Marks the step the user selected in the app (or the current one).
        """
        return tools.tree()

    @mcp.tool(annotations=_READ)
    def code(step: StepRef = None) -> dict:
        """The generated pandas script: of the steps leading to `step`, or of the whole tree."""
        return tools.code(step)

    @mcp.tool(annotations=_CHANGE)
    def save(
        path: Annotated[
            str,
            Field(
                description=".datacook project, .py script, .ipynb notebook, "
                "or .csv / .parquet / .xlsx / ..."
            ),
        ],
        step: StepRef = None,
        options: Annotated[
            dict[str, Any] | None,
            Field(description="Writer options (e.g. {'index': false} or {'sep': ';'})."),
        ] = None,
        format: Annotated[  # noqa: A002 - the tool's argument name
            str | None,
            Field(
                description="Writer id instead of the extension's: 'marimo' writes a .py file "
                "as a marimo notebook ('ipynb': Jupyter, 'script': the plain script)."
            ),
        ] = None,
    ) -> dict:
        """Save the project, a script or notebook (whole tree, or path to `step`), or a table."""
        return tools.save(path, step, options, format)

    @mcp.tool(annotations=_READ)
    def recipes(
        name: Annotated[
            str | None, Field(description="A recipe (name or file name): its steps in full.")
        ] = None,
    ) -> dict:
        """The recipe library: name, steps, what it applies to, required columns, code.

        With `name`: that recipe's steps (op, params, inputs) and the code of its code steps.
        """
        return recipe_tools.recipes(name)

    @mcp.tool(annotations=_WRITE)
    def save_recipe(
        name: Annotated[str, Field(description="Recipe name (unique in the library).")],
        step: StepRef = None,
        description: str = "",
        following: Annotated[
            bool,
            Field(description="The step and every step after it (input: the step's input)."),
        ] = False,
        after: Annotated[
            str | None,
            Field(
                description="Only the steps after this one (on the path to `step`); the "
                "recipe then applies to tables like this step's. Default: the whole path from "
                "the reader (an import recipe, run on files)."
            ),
        ] = None,
        replace: Annotated[bool, Field(description="Overwrite a recipe of the same name.")] = False,
    ) -> dict:
        """Save steps as a recipe in the library: the steps leading to `step` (or see options).

        Returns the required columns: the columns of its input the steps use.
        """
        return recipe_tools.save_recipe(name, step, description, following, after, replace)

    @mcp.tool(annotations=_CHANGE)
    def apply_recipe(
        recipe: Annotated[str, Field(description="Recipe name or file name (`recipes`).")],
        steps: Annotated[
            str | list[str] | None,
            Field(description="Step(s) to apply it to, one new branch each; default: current."),
        ] = None,
        files: Annotated[
            list[str] | None,
            Field(
                description="An import recipe: data files, one new table each (default: the "
                "file it was made from)."
            ),
        ] = None,
    ) -> dict:
        """Add a recipe's steps after step(s), or run an import recipe on files; all or nothing.

        Required columns are checked first (the error lists the missing ones per step).
        """
        return recipe_tools.apply_recipe(recipe, steps, files)

    @mcp.tool(annotations=_READ)
    def plot_kinds(
        kind: Annotated[str | None, Field(description="A kind id: its params schema.")] = None,
    ) -> dict:
        """The plot kinds with their params; with `kind`: its params as JSON schema."""
        return plot_tools.plot_kinds(kind)

    @mcp.tool(annotations=_WRITE)
    def save_plot(
        step: StepRef = None,
        kind: Annotated[
            str | None, Field(description="Plot kind (plot_kinds); default: the saved plot's.")
        ] = None,
        params: Annotated[
            dict[str, Any] | None,
            Field(description="The kind's params; with `index` (same kind): only the changes."),
        ] = None,
        index: Annotated[
            int | None, Field(ge=0, description="Change saved plot `index` instead of adding.")
        ] = None,
    ) -> dict:
        """Save a plot on a step (project, script and the app's Plot dock), or change one.

        It is checked first: its columns, and that it can be drawn. Example:
        {"kind": "histogram", "params": {"column": "price"}}
        """
        return plot_tools.save_plot(step, kind, params, index)

    @mcp.tool(annotations=_CHANGE)
    def remove_plot(
        index: Annotated[int, Field(ge=0, description="The saved plot (inspect lists them).")],
        step: StepRef = None,
    ) -> dict:
        """Remove a saved plot from a step."""
        return plot_tools.remove_plot(step, index)

    @mcp.tool(annotations=_READ, output_schema=None)
    def render_plot(
        step: StepRef = None,
        index: Annotated[
            int | None, Field(ge=0, description="A saved plot of the step (default: the first).")
        ] = None,
        kind: Annotated[
            str | None, Field(description="Draw this kind instead (not saved).")
        ] = None,
        params: Annotated[dict[str, Any] | None, Field(description="Params of `kind`.")] = None,
        width: Annotated[
            int, Field(ge=plottools.MIN_WIDTH, le=plottools.MAX_WIDTH, description="Pixels.")
        ] = plottools.DEFAULT_WIDTH,
        height: Annotated[
            int, Field(ge=plottools.MIN_HEIGHT, le=plottools.MAX_HEIGHT, description="Pixels.")
        ] = plottools.DEFAULT_HEIGHT,
    ) -> ToolResult:
        """A plot as a PNG image (and its axes as text): a saved one or kind + params.

        The image shows what the Plot dock shows; the data is reduced to the pixels.
        """
        return plot_tools.render_plot(step, index, kind, params, width, height)

    @mcp.tool(annotations=_RUN, output_schema=None)
    def console_run(
        code: Annotated[str, Field(description="Python code (IPython: magics work too).")],
        timeout: Annotated[
            float,
            Field(ge=1, le=MAX_TIMEOUT, description="Seconds; then the code is interrupted."),
        ] = DEFAULT_TIMEOUT,
    ) -> ToolResult:
        """Run code in the IPython console: stdout / stderr, result, errors, images (plots).

        It waits until the console is free (the user may be running a cell). Variables stay
        between calls. Bounded: long output is cut in the middle, at most 4 images.
        """
        return tools.console_run(code, timeout)

    @mcp.tool(annotations=_RUN)
    def console_send(
        step: StepRef = None,
        name: Annotated[str, Field(description="Variable name in the console.")] = "df",
    ) -> dict:
        """Put a step's table into the console as a variable (default `df`, a copy)."""
        return tools.console_send(step, name)

    @mcp.tool(annotations=_RUN)
    def console_vars() -> dict:
        """The console's variables: name, type, shape or length (short values only)."""
        return tools.console_vars()

    @mcp.tool(annotations=_RUN)
    def console_interrupt() -> dict:
        """Interrupt the code running in the console (KeyboardInterrupt)."""
        return tools.console_interrupt()

    @mcp.tool(annotations=_RUN)
    def console_restart() -> dict:
        """Restart the console: a fresh process, every variable gone."""
        return tools.console_restart()

    @mcp.tool(annotations=_READ)
    def console_step_code() -> dict:
        """The console code that changed `df` since it was sent: for a custom_code step."""
        return tools.console_step_code()

    return mcp
