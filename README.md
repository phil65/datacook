# DataCook

DataCook is a desktop tool for exploring and transforming tables. Every operation you apply is
recorded as a step in a tree, so an analysis can be branched, replayed, saved as a project or
exported as a Python script or a marimo / Jupyter notebook (and scripts and notebooks can
be edited and read back).

![DataCook main window: tables, step tree, data view, operations and the generated code](https://raw.githubusercontent.com/phil65/datacook/main/docs/img/main-window.png)

What it has:

- **107 operations** in 16 categories: columns, rows, filters, missing values, text, date and
  time, time series (resample, rolling windows, tolerance bands), categories, reshape (pivot,
  unpivot, crosstab), merge / concat, statistics, machine learning (scikit-learn), custom code.
- **Live preview**: every step is edited in a form next to the table; the table shows the
  result before you apply it.
- **Code both ways**: the code of every step is generated from its record; a script or a
  notebook (marimo, Jupyter) exports the whole tree and reads back into steps.
- **Recipes**: save a line of steps and run it on another table or on many files.
- **Readers** for CSV (with auto-detect of separator, encoding, header), Parquet, Excel,
  JSON, Feather / Arrow, SQLite and the clipboard; **plots**; an **IPython console** with the
  table of a step.
- Large tables: data is computed on demand and kept in a cache under a memory budget
  (pandas 3 with Arrow dtypes), so a long tree of steps does not cost a copy per step.

The engine (`datacook.engine`) has no Qt dependency and can be used from Python directly
(see [Engine example](#engine-example)).

## Installation

### Option 1: Standalone executable (no Python required)

Download the binary for your platform from the
[latest GitHub Release](https://github.com/phil65/datacook/releases/latest):

| Platform | File |
|---|---|
| Windows (x86_64) | `datacook-windows-x86_64.exe` |
| macOS (Apple Silicon) | `datacook-macos-arm64` |
| Linux (x86_64) | `datacook-linux-x86_64` |

On first launch, the executable automatically sets up an isolated Python 3.15 environment
with the extras `excel`, `plots`, `console`, `mcp` and `agents` using `uv` (so the Agent dock,
"Serve to agents" and the Console dock work; scikit-learn ops need the Python install below). Built-in management commands:

```bash
datacook self update   # update to the latest PyPI release
datacook self remove   # remove the managed runtime environment
```

*(macOS / Linux: make the downloaded file executable with `chmod +x datacook-*`. Because
binaries are not yet code-signed, Windows SmartScreen or macOS Gatekeeper may ask for
confirmation on first run.)*

### Option 2: With `uv` or `pip` (Python ≥ 3.15)

```bash
# Install as an isolated desktop tool with everything (recommended)
uv tool install "datacook-app[all]"
datacook

# Or run directly without installing
uvx --from "datacook-app[all]" datacook

# Or with pip, only what you need
pip install "datacook-app[excel]"
datacook
```

Extras: `excel` (Excel files), `plots` (draw plots in the Plot dock, pyqtgraph), `gpuplots`
(a second Plot dock renderer on the GPU, fastplotlib: every row of big lines and scatters;
needs a Vulkan / Metal / DirectX 12 adapter, not in the standalone binaries), `console`
(IPython console for a step's table), `sklearn` (clustering and other estimators), `samples`
(sample datasets), `mcp` (serve DataCook to agents, see below), `agents` (the Agent dock: chat
with an ACP agent in the app); `all` = all of these; e.g.
`uv tool install "datacook-app[excel,plots]"`.

## The app

```bash
datacook                              # start with an empty project
datacook project.datacook             # open a project
datacook data.csv                     # open a data file (reader dialog)
uv run python tools/demo_data.py demo # sample data + a demo project in ./demo
```

**Concept.** A project is a tree of *steps*. A root step reads a file; every other step is one
operation (filter, rename, group, merge, ...) applied to its parent(s). Adding a step to a step
that already has children creates a *branch*; a merge takes a second table as its other input.
The steps are stored as typed records (operation + parameters), not as data: tables are
computed when you look at them and kept in a cache under a memory budget, so a long tree of a
large table does not cost a copy per step. The **code** of every step is generated from its
record; the whole tree (or the path to one step) exports as a plain pandas script.

**Notebooks.** File > Export > "marimo notebook…" / "Jupyter notebook…" writes the tree as a
notebook: an imports cell, then one cell per step in tree order, each step in its own
variable (`df_orders`, `df2`, ...) and ending with it, so the notebook shows every table.
In marimo a cell defines its step's variable and uses its parents', so marimo's reactive
graph is the step tree (`marimo edit analysis.py`, `python analysis.py`); step comments
become markdown cells, step names the cell's first comment line. The Jupyter notebook has a
markdown cell (`## <step name>` + comment) before each code cell. File > "Import notebook
or script…" reads marimo and Jupyter notebooks, py:percent (`# %%`) and plain scripts back:
code DataCook generates becomes its steps again; other code becomes "Custom code" steps,
which (like code in a project from someone else) run only after you checked them.

**Getting started.** An empty project shows a start screen: open a data file, open a project,
try a sample dataset (extra `samples`), or pick one of the recent projects and data files. You
can also drop data files or a `.datacook` project from the file manager onto the window.

**Docks** (all follow the selected step; View menu to show / hide them, View > Reset layout
puts them back; the layout is restored on the next start):

| Dock | What |
|---|---|
| Tables (left) | the current tables (the ends of the step lines): name, last step, shape; merge and concat offer them first |
| Steps (left) | the tree: name, shape, size; badges for in memory / in use / computing / error. Right-click: rename, comment, branch, delete |
| Data (center) | the table of the selected step, or the preview of the step being edited. Header click = display-only sort (a row order, no copy); "Add as sort step" turns it into a real step. Right-click a column header: "Transform '<column>'" lists the operations for its type. Right-click a cell: quick steps from its value, by the column's type: keep / remove rows with this value (or with the selected values of the column), keep rows ≥ / ≤ / > / < the value or between the selection's smallest and largest value, on / from / until a day, where the column is missing, fill missing values with it; text: contains / starts with…, replace…; categories: rename…; Copy value View > "Colour numbers by value" (also in the header menu) shades numeric cells by value |
| Operations (right) | every operation in a category tree with search; while adding or editing a step: its form, with a **live preview** of the first rows; Apply commits, Discard / Esc discards |
| Columns (right, tab) | columns of the shown table (type, missing values, size) and statistics of the selected column |
| Recipes (right, tab) | saved recipes: details, run on the selected step, run on files |
| Code (bottom) | the generated script; the selected step's lines are highlighted |
| Messages (bottom, tab) | errors of failing steps (click: go to the step), loads, exports, log |
| Plot (bottom, tab) | plots of the selected step (line, scatter, histogram, box, heatmap; extra `plots`), saved with the step; "Renderer": pyqtgraph or fastplotlib on the GPU (extra `gpuplots`) |
| Groups (bottom, tab) | the groups of the selected step by key columns and / or time windows (1h, 1D, …): rows, start, end, duration, statistics of a column and its correlation with another column per group; the selected groups' rows are marked in the data view; keep / drop / extract the selected groups as steps (also without the key columns), apply a recipe per group, filter groups (also by a condition such as `size > 10 and x_mean < 3`), calculate per group (mean, rank, cumulative sum, …) or get a correlation matrix per group |
| Console (bottom, tab) | IPython in its own process (extra `console`): "Send step" gives the table as `df`, "Add as step" turns console code into a step |
| Status bar | memory: frame cache / budget and process memory (RSS); click for the cached steps and "Free memory" |

![Editing a step: the form with a live preview of the result](https://raw.githubusercontent.com/phil65/datacook/main/docs/img/edit-step.png)

![Recipes: a saved line of steps, run on a step or on files](https://raw.githubusercontent.com/phil65/datacook/main/docs/img/recipes.png)

![Groups: per region and category, with start, end, duration, statistics and a correlation; the selected groups' rows marked in the data view](https://raw.githubusercontent.com/phil65/datacook/main/docs/img/groups.png)

**Memory model.** Only the selected step and its inputs are *pinned* (kept in memory while
shown); every other computed table stays in the LRU cache until the budget (25 % of RAM by
default) needs the room or you free it. Views never copy a table: the data view reads windows
of the cached frame, previews hold only their first rows, the column statistics are computed
on a worker. Undo / redo recompute what they need.

**Keyboard shortcuts.**

| Keys | Action |
|---|---|
| Ctrl+Shift+P | command palette: every operation by name |
| Ctrl+E | edit the selected step (parameters + preview) |
| Esc | cancel the preview |
| F2 / Del (in the tree) | rename / delete the selected step (with its subtree) |
| Shift+Del (in the tree) | delete only the selected step, keep the steps after it |
| Shift+E (in the Groups dock) | extract each selected group without the key columns |
| Ctrl+Z / Ctrl+Shift+Z | undo / redo |
| Ctrl+N / Ctrl+O / Ctrl+S / Ctrl+Shift+S | new / open / save / save as project |
| Ctrl+Shift+O | open a data file |
| F11 | full screen |

The UI is available in English and German (View > Language, switches at runtime).

## Use with agents

<!-- mcp-name: io.github.phil65/datacook -->

**In the app: the Agent dock** (extra `agents`; right side, next to Operations; Ctrl+Shift+A).
Chat with any agent that speaks the [Agent Client Protocol](https://agentclientprotocol.com)
(ACP): pick one from the official ACP registry (Claude Agent, Codex, Gemini CLI, goose,
OpenCode, ...; it starts with `npx`, `uvx` or as a program DataCook downloads once) or add your
own with "Custom…" (a command with its environment, or a URL with HTTP headers; `${VAR}` is
replaced with the environment variable). The agent works on the open project with DataCook's
tools (below), handed to it over the ACP connection itself (MCP-over-ACP; agents without it
get the in-app HTTP server, and agents with neither can only chat). What the agent changes in
one turn (your message until it is done) shows up as one card in the chat ("Agent added 5
steps: Filter rows, Group and aggregate, …") with **Keep** and **Undo** (Undo takes back all of
that turn's changes; if you changed something in between, the card says so), and its new step
is selected so you see the table. Permission requests, the agent's plan, tool calls, thoughts,
its slash commands and the token usage show in the chat; Stop cancels the turn. The session
runs in the project's folder; a new project starts a new chat, and the agent ends with the
window. "Agents may run code" applies (setup dialog or File > Serve to agents…).

**Chat history**: the dock keeps each project's conversations on your computer (your
messages, the agent's answers, the names of its tool calls and the Keep / Undo outcomes; no
table data), in DataCook's user data folder. The History button in the dock's header lists
them: **Continue** picks a conversation up with the same agent where it supports resuming
sessions over ACP (`session/resume`, or `session/load` of ACP v1 agents), so the agent
remembers it; other conversations (another agent, or one that cannot resume) are shown read
only above a new chat ("Earlier conversation, the agent doesn't remember it"). The same menu
turns **Keep chat history** off and has **Clear history of this project** (agents that support
deleting sessions delete their copy too; others may keep their own).

An agent on your computer gets your environment (API keys, `PATH`, ...), except empty API
keys (an empty `ANTHROPIC_API_KEY` would make Claude's agent try it instead of your
subscription). Per agent, the setup dialog can leave out more: **Use the agent's own login**
drops API keys and tokens (`*_API_KEY`, `*_AUTH_TOKEN`, `*_ACCESS_TOKEN`, ...), model
provider endpoints (`ANTHROPIC_BASE_URL`, ...) and provider switches
(`CLAUDE_CODE_USE_BEDROCK`, ...), also from the agent's configured environment, so the agent
logs in with its vendor (login tokens such as `CLAUDE_CODE_OAUTH_TOKEN`, npm tokens and
`GITHUB_TOKEN` stay); **Don't pass these variables** drops the names you list. The rules are
aclientp's (`aclientp.environment`).

DataCook is also an MCP server: an agent (Claude Code, Codex, any MCP client) builds the
analysis with DataCook's ops, and you see the steps and the pandas code they make. The agent
gets few tools: `find_ops` / `describe_op` (the op catalogue with each op's params as JSON
schema), `open` (a data file; reader options are detected), `batch` (add, edit and remove
steps, all or nothing: a failing step changes nothing and the error names it), `preview`,
`inspect` (a step's columns, a window of rows, column statistics), `tree`, `code` and `save`
(project, script, marimo / Jupyter notebook, or a step's table as CSV / Parquet / Excel /
...). Outputs are bounded
(at most 50 rows and 30 columns of data per call), so large tables cost no tokens.

Recipes and plots are tools too: `recipes` (your recipe library, or one recipe's steps),
`save_recipe` (steps as a recipe), `apply_recipe` (after one or more steps, all or nothing,
required columns checked first; an import recipe on files), `plot_kinds`, `save_plot` /
`remove_plot` (plots saved on a step: in the project, the script and the Plot dock) and
`render_plot` (a plot as a PNG the agent can look at; headless it is drawn with matplotlib,
extra `plots`). A recipe with code steps runs only after you approved its code in the app.

With the `console` extra the agent also gets an IPython console: `console_send` (a step's
table as `df`), `console_run` (code with its output, result, errors and plots as images; a
timeout interrupts it), `console_vars`, `console_interrupt`, `console_restart` and
`console_step_code` (the code that changed `df`, to keep it as a custom code step). In the
app this is the Console dock: you see every agent cell as if typed, under a `# agent` line,
and agent cells wait while one of yours runs.

**Headless** (a session of its own, MCP over stdio; extra `mcp`; the standalone binaries are
GUI-only, so use `uvx` here and "Serve to agents" in the binary):

```bash
claude mcp add datacook -- uvx --from "datacook-app[mcp,console,plots,excel]" datacook-app mcp
# with a file opened first, and without code (no code steps, no console):
claude mcp add datacook -- uvx --from "datacook-app[mcp]" datacook-app mcp sales.csv --no-code
```

```json
{
  "mcpServers": {
    "datacook": {
      "command": "uvx",
      "args": ["--from", "datacook-app[mcp,console,plots,excel]", "datacook-app", "mcp"]
    }
  }
}
```

`datacook-app mcp [project.datacook | data file]`: `--no-code` keeps the agent from running
code: no "Custom code" steps and no console tools (allowed by default: an agent you run can
run code on your computer anyway). The headless console is a kernel of its own, started on
first use and ended with the server. `--trust-project-code` runs the code steps of the project given on the command line.
Without it, code from a project file stays blocked unless you approved it in the app; the
agent can read that code but never run it. Filters and formulas only compute on the table's
columns (the same allow-list as for project files). The agent saves its work with `save`
(`analysis.datacook`, `analysis.py`, ...), and you open the project in the app.

**In the app**: File > Serve to agents… serves the open project over streamable HTTP on
127.0.0.1 and shows the line to copy (`claude mcp add --transport http datacook
http://127.0.0.1:8742/mcp --header "Authorization: Bearer …"`) and a JSON config. The agent's
steps appear live in the Steps tree and the Code dock, each of its batches is one step on the
undo stack (Ctrl+Z undoes it), and it sees the step and column you select ("filter this
table"). The status bar shows the server while it runs; the dialog stops it and switches
code off ("Agents may run code": code steps and the console). The token is made once and kept in the settings.

## Engine example

```python
from datacook.engine import Session
from datacook.engine.ops import missing, rows, sources

with Session() as session:
    data = {"a": [3, None, 1], "b": [4, 5, 6]}
    src = session.add(sources.InlineData.record(data=data), name="raw")
    filled = session.add(missing.FillForward.record(), [src])
    branch = session.add(rows.SortRows.record(by=["a"]), [filled])
    other = session.add(rows.Head.record(n=2), [filled])  # a second branch

    print(session.materialize(branch.id))  # computed on demand, cached
    print(session.code())  # the script for the whole tree
    session.update(filled.id, params=missing.FillForward.Params(limit=1))
    # -> `filled`, `branch` and `other` are invalidated and recomputed on request
```

`session.import_script(text)` parses a script back into nodes (statements it does not
recognise become "custom code" steps); `datacook.engine.notebooks` turns the tree into
notebook cells (`cells`, `to_marimo`, `to_ipynb`) and notebooks back into steps (`parse`); `datacook.engine.project` saves and loads the tree as
JSON, and `datacook.engine.formats.FormatRegistry` maps file extensions to readers and
writers.

## Development

```bash
git clone https://github.com/phil65/datacook
cd datacook
uv sync --all-extras    # Python 3.15
uv run pytest
uv run ruff check . && uv run ty check
```

`uv run pytest` runs the app tests offscreen (`QT_QPA_PLATFORM=offscreen`), including a smoke
test of the whole window (`tests/app/test_smoke.py`). See [AGENTS.md](AGENTS.md) for the
layout and conventions, [`src/datacook/app/README.md`](src/datacook/app/README.md) for
the app's internals. [`docs/feature-inventory.md`](docs/feature-inventory.md) lists every
feature of the old app (git tag `pre-rework`) and where it went in the rework.
