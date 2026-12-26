# AGENTS.md

## Overview

DataCook (package `datacook`, PyPI name `datacook-app`) is a desktop tool for interactive data
analysis on tables. Every transformation is recorded as code in a history tree, so a session
can be replayed, branched or exported as a Python script.

**Current state:** released on PyPI as `datacook-app` (import package `datacook`), with
standalone binaries on GitHub releases. The rebuild of the old app (plan: owner's OSS workspace,
`DATACOOK_PLAN.md`, "Status and next steps" at its top) is done: a Qt-free engine (tree of typed
op records, code generated from them and parsed back, frames materialized on demand) with a Qt
app on top (prettyqt + prettyqt.dataframes). 110 ops, recipes, plots, IPython console, an MCP server
(headless and in the app, WP6.2), the in-app agent dock (WP6.3: any ACP agent, DataCook's tools
over MCP-over-ACP), the Groups dock (O4: group table, keep / extract groups, filter groups,
calculate per group, correlations per group, selected groups marked in the data view;
`docs/design/group-browser.md`). Open: the open groups of the feature
inventory (O5 editing in views, O10-O12 autosave / settings / window layout).

`datacook [project.datacook | data file]` (GUI script, or `python -m datacook.app`) starts the
app; `datacook-app mcp [project | data file]` (console script, `python -m datacook.mcp`) serves
a headless session to agents over stdio; `tools/demo_data.py <dir>` writes sample data and a demo project. The old op catalogue
(`methods/`) and plugins are in `legacy/` (to port in phases 4 / 5).

**Feature inventory: `docs/feature-inventory.md`.** Every feature of the old app (tag
`pre-rework` = `978c73cc`, package `processanalyzer`) with its status (ported / planned /
backlog / dropped / open). **Before deleting anything from `legacy/` or porting a phase,
check and update it**: mark rows ported (with the new location), and never remove an old
feature without a row saying where it went or which owner decision dropped it. Old code
(also the GUI deleted in `aa8e9207`): `git show pre-rework:processanalyzer/<path>` (old history: private archive repo, not in this one).

## Layout

- `src/datacook/engine/` (Qt-free; `tests/test_import.py` checks that in a subprocess):
  - `ops/base.py`: `Op` (classmethods `apply(params, *frames)`, `to_code(params, inputs,
    output)`, `from_code(stmt, bound)`; metadata `id`, `title`, `description`, `category`,
    `icon`, `n_inputs` (+ `variadic`: that many or more, concat), `imports`,
    `requires`/`extra`), frozen pydantic `Params`, `OpRecord`
    (op id + params: what nodes and project files store; `Op.upgrade_params` takes params older
    versions saved, when a new check would refuse them). `CallOp` derives all three from
    one pandas call declaration (`method` or `function`, `positional`, `always`, `fixed`,
    `then` = a fixed tail like `.reset_index()` with `finish()` doing it in `apply`), so
    apply and generated code cannot drift. Per-column ops: `ops/series.py` (below).
  - `ops/{sources,columns,rows,missing,values,categorical,combine,reshape,stats,code}.py`: the built-in
    ops; `sources` are readers (`n_inputs = 0`, `extensions`, `format_id`, default
    `dtype_backend="pyarrow"`). Missing-value policy (null vs NaN): `ops/missing.py`
    docstring.
  - `ops/scalars.py`: typed values in params (`value_type`: plain literal or the text of a
    date / time / duration; code `pd.Timestamp("...")`, `datetime.date(y, m, d)`, ...; values
    from cells via `from_python`): "Filter by values / comparison / range" (`ops/rows.py`).
  - `ops/groups.py`: group ops (`get_groups`, `filter_groups`, `filter_groups_expr`,
    `group_transform`, `group_corr`; keys = columns and / or a time window, `pd.Grouper`)
    and the Groups dock's table (`summarize`, with a vectorised per-group correlation) and
    marks (`group_rows`). Design: `docs/design/group-browser.md`.
  - `ops/{strings,dates,timeseries}.py`: text, date / time and time series ops. Column-wise
    ops derive from `ops/series.py`: `ColumnOp` is the one per-column base (columns from
    `columns` or a single `column`, one `df.assign(...)` per step, results replace the
    columns or go to `<column><suffix>` if the params have `suffix`); `SeriesOp` declares
    one call like `CallOp` (`accessor` `str` / `dt` / `cat`, `method`, `function`), with
    `frame_call = True` for frame methods on the selection
    (`df.assign(**df[cols].clip(...))`, `columns=None` = `df.ffill()`). Code recognition
    via `unchain()` + `confirm()`, which regenerates the code and compares syntax trees.
    Ops adding / replacing columns apply with `base.assign_columns()` (`assign` semantics,
    new columns in one `pd.concat`). A column named `self` cannot go through
    `DataFrame.assign` (its own first parameter): the code is then
    `out = df.copy(deep=False)` + `out["self"] = ...` (`base.assign_block()`), which
    `Op.from_block` reads back as the `assign` (`base.unblock()`). The same for new columns
    named `self` (duplicate columns, extract); turning integer columns into floats
    (`values.ints_to_floats_code()`, any column may be `self`) is always a copy + loop block.
  - `timecol.py`: the time column (no DatetimeIndex: time is a column named by params with
    the hint `TIME_COLUMN`, `{"widget": "column", "role": "time"}`); `time_column(session,
    node_id)` = nearest step on the path with a time param, else the first date / time
    column. The params dock pre-fills required time fields of a new step with it.
  - `registry.py`: entry-point registries; groups `datacook.ops` and `datacook.writers`
    (built-ins are registered in `pyproject.toml` the same way). `ops.default_ops()`.
  - `node.py`: immutable `Node` (id, record, parent ids, name, comment, `generation`: from a
    session-wide counter, never reused, also not for a re-added id).
  - `session.py`: `Session` = tree + `FrameCache` (`cache.py`, LRU, budget, pins, shared
    buffers counted once) + events (`events.py`) + executor. **The module docstring is the
    event/threading contract** the app builds on.
  - `restructure.py`: rules for deleting a middle step keeping its children
    (`Session.remove_step` re-parents them via `Session.reparent`, event `MOVED`).
  - `tables.py`: the tables of a session = the ends of its lines of steps (first parents, like
    the Steps tree): `table_ids`, `table_name` (the last name given on the line, else the file
    name), `tree_order`. Derived, nothing stored. Design: `docs/design/tables-dock.md`.
  - `trust.py`: code in project / recipe files (`code_steps` from `Op.user_code`, a
    `fingerprint` of the code); `Session.block_code` / `unblock_code` keep steps whose code
    the user has not approved from running (`CodeBlocked`). `ops/expressions.py`: the check
    that `query` / `eval` expressions (filter rows, calculate columns) only compute on the
    table (no `@`, attributes from an allowlist): they cannot run code, so they are not
    listed as code.
  - `edits.py`: tree edits that can be reverted (`AddStep`, `EditStep`, `RemoveSubtree`,
    `RemoveStep`; `apply_all` reverts the applied ones when one fails): the agent server's
    all-or-nothing batches, and every undo step of the app (`commands.EditsCommand`: one user
    action or one agent batch).
  - `recipes.py`: recipes (op records with relative inputs, `.datacookrecipe` JSON, versioned),
    create from a path / subtree, `plan` / `apply` / `apply_many` / `import_files`, merge,
    `RecipeLibrary` (folder of recipe files). Required columns come from
    `ops.base.column_refs` (the params' column hints).
  - `plots/`: plots as records (`PlotRecord` = kind id + frozen params with column hints),
    `PlotKind.prepare` (frame -> small `PlotData` for the view; `reduce.py`: min / max per
    pixel, density grid, histogram) and `to_code` (pandas / matplotlib), entry point group
    `datacook.plots` (`default_plots()`). Design + backend measurements:
    `docs/design/visualization.md`.
  - `codegen.py` / `parser.py`: script for a node path or the whole tree / back to steps;
    `codegen.render()` / `Session.render_code()` also return each node's line span;
    `codegen.blocks(..., unique=True)`: one variable per step (notebooks).
  - `notebooks.py`: the tree as notebook cells (`cells()`: imports cell + one cell per step,
    defines / uses / cell-local names) -> marimo `.py` (`to_marimo`; names a step binds
    besides its variable get marimo's `_` prefix) or `.ipynb` (`to_ipynb`, nbformat 4.5);
    import (`parse`: marimo / ipynb / py:percent / script -> cells -> one joined script ->
    `parser.parse`; names from the label comment or a markdown heading, comments from
    markdown cells). Imported code is not approved (callers check `trust.code_steps`).
  - `formats.py`: format registry (extension -> reader op / writer + Params + extra) and the
    writers (CSV, Parquet, Excel, script, project, marimo / Jupyter notebook; `.py` by
    extension is the script, the marimo writer is chosen by id: `Writer.by_extension`). `project.py`: JSON project files.
  - `files.py`: `replacing(path)` / `write_text()`: exports write a temporary file and put it in
    place of the old one when they are done (a failed export leaves the old file as it was).
  - `frames.py`: the narrow interface to the dataframe library (summary, window, buffers,
    `ensure_backend`); nothing outside `ops/` and `formats.py` touches pandas directly.
- `src/datacook/app/` (Qt app; **`app/README.md` lists the API docks use**):
  `controllers/app.py` `AppController` owns session, executors, `SessionBridge`
  (`bridge.py`: engine events from any thread -> coalesced GUI-thread signals; FIFO with
  posted done callbacks), `AppState` (`state.py`: current node, column, preview, display,
  settings), `JobRunner` (`jobs.py`: one live job per slot, cancel, stale results dropped),
  `PinBook` (`pins.py`), `CommandController` (`QUndoStack`, `commands.py`), `NodeController`
  / `PreviewController` (the "current" / "preview" `ViewSlot`s, `slots.py`). Docks register
  through `uimodules.py` (`DOCKS` / `install()` in their own module, nothing shared to
  edit); `mainwindow.py` is the shell. Qt-free: `protocols`, `settings`, `trust`, `pins`,
  `eventqueue`, `jobs`, `cellactions` (the data view's cell menu entries), `testing` (`FakeSession`). Memory invariant: views hold full frames
  only of pinned nodes (`app.held_ids() <= app.pins.pinned_ids()`). Docks in `docks/`
  (`tables`, `nodetree`, `dataview`, `params`, `schema`, `code`, `messages`, `recipes`, `groups` (O4; steps from chosen groups: Qt-free `app/groupsteps.py`), `plots`: pyqtgraph from
  the extra `plots` or fastplotlib on the GPU from `gpuplots` (`widgets/plotbackends.py`), `console`: IPython in its own process, extra `console`), widgets in
  `widgets/`, `actions.py` (Steps menu, command palette and the "Transform '<column>'" menu of the column header and the Columns list, from the op registry; `OpActions.start` is the one way to start an op), the "Operations" dock `docks/params.py` (browse: prettyqt's `FilterTree`, groups from `widgets/opbrowser.py`; edit: the params form), `controllers/project.py`
  (File menu, project files, reader dialog, exports, unsaved-changes prompt). The app runs on
  a plain `QApplication` (why: `application.py` docstring).
- `src/datacook/mcp/` (extra `mcp`, fastmcp 4.x; Qt-free): the MCP server. `tools.py` = the
  tools (`find_ops`, `describe_op`, `open`, `batch`, `preview`, `inspect`, `tree`, `code`,
  `save`; outputs bounded by its `MAX_*` constants, English texts via `LazyText.msgid`;
  `Tools.execute` / `execute_edits`: the all-or-nothing core every change goes through; steps
  of a failing batch that the user changed meanwhile stay: `Backend.discard`),
  `recipetools.py` (`recipes`, `save_recipe`, `apply_recipe`: library from
  `Backend.recipe_library()`, required columns checked first, code steps only if the user
  approved them (`Backend.approved`; `--trust-project-code` does not cover recipes) and
  never with `--no-code`), `plottools.py` (`plot_kinds`, `save_plot` / `remove_plot`:
  `edits.SetPlots`, `render_plot`: `PlotKind.prepare` for the image size, then
  `Backend.render_plot`: headless matplotlib `engine/plots/image.py` (extra `plots`), the
  app pyqtgraph `widgets/plotview.render_png`; MCP image content, at most 1200 x 800) on a
  `backend.Backend` (`HeadlessBackend`: own session; the app's `AppBackend`: tree changes on
  the GUI thread, the undo stack, the user's selection); `server.create_server(backend)` =
  the `FastMCP` object (instructions text = the workflow), served over stdio (`cli.py`), HTTP
  (`app/agentserver.py`: File > Serve to agents…, token + Host check, status bar indicator)
  or later over ACP. Trust: project code not approved stays blocked (`--trust-project-code`
  for the file given on the command line), `--no-code` / `AppSettings.agent_code` refuse
  custom code steps and the console tools, expressions go through `ops/expressions.py`.
  Console tools (`console_run`, `console_send`, `console_vars`, `console_interrupt`,
  `console_restart`, `console_step_code`; extra `console`): `mcp/console.py` (`Console`
  protocol, `HeadlessConsole`: a kernel of its own, ended by `Backend.close()`; bounded
  results, images as MCP image content), in the app `app/agentconsole.py` (the Console dock:
  visible `# agent` cells queued behind the user's, `ConsoleView.run_agent`). Tests:
  `tests/test_mcp.py` (in-memory client, stdio round trip), `tests/test_mcp_console.py`
  (headless kernel), `tests/test_mcp_recipes.py`, `tests/test_mcp_plots.py`,
  `tests/app/test_agentserver.py` (HTTP, undo), `tests/app/test_agent_recipes_plots.py`,
  `tests/app/test_agentconsole.py` (visible cells, queue, timeout).
- Agent dock (WP6.3, extra `agents`: aclientp + prettyqt's chat widget): `app/docks/agentchat.py`
  registers it (without the extra: how to get it); `app/agentchat.py` = the dock
  (`AgentChat`: header + prettyqt `ChatWidget`), `AgentController` (agent lifecycle, events ->
  chat, one Keep / Undo card per agent turn (prompt until idle; batches outside a turn, e.g.
  another agent over "Serve to agents", one card each): `undo` = the turn's `EditsCommand`s off
  the undo stack, later agent batches with them, not past a user change; some undone: "Partly
  undone"; history menu: continue (`session/resume`) or show earlier conversations), `ChatAdapter` (ACP v2 session updates ->
  chat entries), `DockBackend` (the `AppBackend` whose `committed` hook makes the cards; its new
  step is always selected). `app/acpclient.py` (Qt-free): `AcpClient` = aclientp v2 client on an
  asyncio thread of its own (spawn / remote transport, `wrap_v1_compat`, `initialize`,
  `session/new` with DataCook's FastMCP server as an `acp` MCP server through
  `aclientp.mcp_fastmcp.FastMCPHandler`, else the "Serve to agents" HTTP server; permissions,
  cancel, login; `session/resume` (no replay), `session/list`, `session/delete`), events as
  dataclasses relayed to the GUI thread by a queued signal. `app/agenthistory.py` (Qt-free):
  the chat history, one JSON file per project key (project file, else the session's folder) in
  `<data dir>/agent-history` (texts, tool call titles, card outcomes, the ACP session id; no
  tool input / output), `AppSettings.agent_history`, agents that refused a resume remembered.
  `app/agentconfig.py` (Qt-free): the choice (`AppSettings.agent` = `registry:<id>` /
  `custom:<id>`, `custom_agents`), ACP registry (`aclientp.registry`), `${VAR}` expansion,
  the local agent's environment (`Launch.environ`: aclientp's `agent_environment`, empty credential
  variables dropped; per agent `AppSettings.agent_env` = `AgentEnvPolicy`: own login = no API keys
  or endpoint overrides, names to drop).
  `app/widgets/agentsetup.py`: setup dialog (registry + your agents, "Custom…").
  Tests: `tests/app/test_agentchat.py` with a scripted ACP v2 agent subprocess
  (`tests/app/fake_acp_agent.py`; sessions in a JSON file with `FAKE_AGENT_STORE` for
  list / resume across processes), `tests/app/test_agenthistory.py` (turn cards, history),
  `tests/test_agenthistory.py` (store, Qt-free), `tests/test_agentconfig.py` (registry mocked).
- `src/datacook/kernel.py` (Qt-free): the console's kernel: command line, `Execution`
  (outputs of one request from the iopub messages), `user_variables` (runs in the kernel),
  `HeadlessKernel` (`jupyter_client`, no Qt; timeout -> interrupt).
- `src/datacook/i18n.py`: `_()` returns a `LazyText` (translated when used as a string, so
  `set_language()` works after import); `N_()` marks pydantic field titles (plain strings,
  translate them in the UI with `translate()`). German catalog in `src/datacook/locales/de`
  (English = source strings); `uv run duty lang` = `tools/gettext_helpers.py scan / compile /
  stats` (GNU gettext; keywords `_` and `N_`; prettyqt.dataframes labels are listed via `N_()` in
  `docks/schema.py`). `tests/test_i18n.py` fails when a msgid has no German translation.
- `src/datacook/core/application.py`: user dirs (platformdirs), resource paths.
- `src/datacook/frameshare.py`: hands a frame to another process through shared memory
  (pickle 5 with out-of-band buffers, private mapping); used by the Console dock.
- `src/datacook/allocator.py`: `configure()` (Arrow system pool, glibc mmap threshold 1 MiB;
  must run before pyarrow is imported: the GUI entry point `datacook.app:main` does it) and
  `release()` (pools' `release_unused` + `malloc_trim`, called by "Free memory"). Without it
  freed frames stay resident (allocator retention, not live references; numbers in the
  module docstring and the workspace plan).
- `src/datacook/constants/iconnames.py`, `resources/`: fonts, theme, sample data (no app logo / icon yet).
- `tools/bench_memory.py`: the plan's memory benchmark on the engine vs raw pandas.
- `tools/bench_lag.py`: GUI lag probe: the real window through open / select / profile /
  scroll / ops / custom code / plots / project / MCP / tree-edit scenarios on 1M-10M rows,
  every event-loop stall > 50 ms with the GUI thread's CPU time (busy vs waiting for the GIL)
  and sampled stacks; `suite --base <worktree>` for before / after. Findings and the fixes:
  `docs/design/large-data.md`.
- `tools/ui_inspect.py`: offscreen Qt UI screenshot and widget-tree inspection harness
  (captures full window, individual docks, named widgets or dialogs at configurable
  sizes/languages/scenarios, plus layout-clipping diagnostics).
- `legacy/`: the old GUI, plugins, app glue, old core and op catalogue (`legacy/methods/`,
  to port in phase 4). Not imported, packaged, linted, type-checked or tested. See
  `legacy/README.md`.

## Where to look

| Task | Location |
| --- | --- |
| Add an op | `src/datacook/engine/ops/` + entry point in `pyproject.toml` + a case in `tests/op_cases.py` / golden code in `tests/test_ops.py` |
| Add a plot kind | `src/datacook/engine/plots/kinds.py` + entry point `datacook.plots` + golden code / data check in `tests/test_plots.py` |
| Plot dock renderers (pyqtgraph / fastplotlib GPU) | `app/widgets/plotbackends.py` (interface, GPU probe), `plotview.py`, `gpuplotview.py` (+ `gpuarrays.py`: arrays built in the prepare job, `gpugraphics.py`: graphics + shader warm-up), `tests/app/test_plot_backends.py`, `tests/app/test_gpu_arrays.py`, `tools/bench_plot_backends.py`, screenshots: `tools/ui_inspect.py --scenario plots-backends` |
| Add a reader / writer | `ops/sources.py` (reader op) / `formats.py` (writer) + entry point |
| Cache, events, threading | `src/datacook/engine/session.py`, `cache.py` |
| App state / sync, a new dock | `src/datacook/app/README.md`, `uimodules.py`, `tests/app/test_flows.py` |
| Whole-app behaviour, memory numbers | `tests/app/test_smoke.py` (smoke test; `DATACOOK_MEMORY_SCENARIO=1` for the 3M-row memory scenario) |
| Recipes, delete a middle step | `engine/recipes.py`, `engine/restructure.py`, `app/docks/recipes.py`, `tests/test_recipes.py`, `tests/app/test_recipes.py` |
| MCP server / agent tools | `src/datacook/mcp/`, `app/agentserver.py`, `app/agentconsole.py`, `kernel.py`, `tests/test_mcp*.py`, `tests/app/test_agent*.py` |
| Agent dock (ACP client, chat, Keep / Undo, history) | `app/agentchat.py`, `app/acpclient.py`, `app/agentconfig.py`, `app/agenthistory.py`, `app/widgets/agentsetup.py`, `tests/app/test_agentchat.py`, `tests/app/test_agenthistory.py` (fake agent: `tests/app/fake_acp_agent.py`) |
| Group ops, Groups dock | `engine/ops/groups.py`, `app/docks/groups.py`, `app/groupsteps.py`, `tests/test_ops_groups.py`, `tests/app/test_groups_dock.py`, screenshots: `tools/ui_inspect.py --scenario groups` / `groups-time` |
| Generated code / code parser | `codegen.py`, `parser.py`, `tests/test_codegen.py` |
| Notebooks (marimo / Jupyter export, import) | `engine/notebooks.py`, `tests/test_notebooks.py` (marimo itself via `uvx marimo@<MARIMO_VERSION>` check + export script; IPython kernel run with the `console` extra) |
| Old ops / readers to port | `legacy/methods/`, `legacy/plugins/`, status in `docs/feature-inventory.md` |
| Old app code (incl. deleted GUI) | `git show pre-rework:processanalyzer/<path>` (old history: private archive repo, not in this one) |

## Commands

```bash
uv sync --all-extras          # setup (Python 3.15)
uv run pytest                 # tests
uv run ruff check . && uv run ruff format --check .
uv run ty check               # type check (warnings fail too)
uv run mknodes build          # docs (README + auto-generated pages)
uv build
uv run duty lang              # gettext: rescan, merge, compile, stats (needs GNU gettext)
uv run python tools/demo_data.py demo   # demo data + project in ./demo
uv run python tools/demo_data.py big --large   # 10M sensor rows + saved plots (big/large.datacook)
uv run datacook-app mcp demo/demo.datacook   # headless MCP server (stdio) on the demo
uv run python tools/ui_inspect.py --scenario all --tree --out /tmp/dc-ui  # UI screenshots
ARROW_DEFAULT_MEMORY_POOL=system uv run python tools/bench_memory.py engine_keep
uv run python tools/bench_lag.py gen --rows 1000000 --dir /tmp/lag   # then: run / suite
```

CI (`.github/workflows/build.yml`, copier-phil65 template): ruff, ruff format, ty, pytest on
3.15 (+ 3.16 allowed to fail), Linux/macOS/Windows; plus `test-free-threaded`: engine tests
and the Qt-free app core tests (`tests/test_app_core.py`) on 3.15t with `PYTHON_GIL=0` (no
Qt installed, allowed to fail). App (Qt) tests go to `tests/app/` (offscreen), which
`tests/conftest.py` skips when PySide6 is missing. Locally:
`uv venv -p 3.15t <dir>`, `uv pip install --no-deps -e .` + the engine deps (see the job).
Docs: `documentation.yml` -> GitHub Pages.

## Conventions

- copier-phil65 template (`.copier-answers.yml`); update with
  `uvx --with copier-templates-extensions copier update --trust --defaults --skip-answered`.
- Op `Params` are frozen pydantic models (`extra="forbid"`); field titles via `N_()`, UI hints
  in `json_schema_extra`: `{"widget": "file" | "code" | "column" | "columns" | "column_map"}`
  (`column` = one column name of the input, `columns` = a list of them, `column_map` = a dict
  keyed by column names; `"input": 1` = the columns come from the second input, default 0;
  `"inputs": [0, 1]` = every listed input must have them, e.g. merge keys: `column_refs`).
  Every field holding column names carries one (the app builds column choosers from it).
  `Op.column_kinds` (dtype kinds from `frames.kind_of_dtype`; `SeriesOp` accessors and time
  columns imply them) and `Op.column_menu` decide where an op appears in a column's
  "Transform" menu (`ops.base.column_target`); `ops.base.field_kinds(op, field)` gives the
  kinds per column param, and the form lists columns of other kinds disabled.
  `Op.value_columns` names the columns a value field (`bool | int | float | str`) belongs
  to: what is typed for text columns is text (`ValueEditor`, `app/widgets/valueeditors.py`).
  Form hints (prettyqt's `PydanticForm`, >= 1.75; DataCook adds no names of its own besides
  its `widget`s, `app/widgets/paramsform.py`): `"choices": [[value, label], ...]` (+
  `"editable": True`), `"none_text"` (`int | None` spin box, its minimum is `None`: `ge=1`
  when 0 means `None`), `"empty_as_none"` (`list[str] | None`), `"section":
  ops.base.MORE_OPTIONS` (the one collapsible "More options" section of the less used
  fields), `"when": {field: [values]}` shows a
  field only while those fields (the ones the model has) hold one of the values
  (algorithm-specific options, `estimators._when`); a `list[Model]` field whose model has
  only simple fields (`str`, numbers, `bool`, `Literal`; e.g. `Aggregation`) gets
  prettyqt's row editor (`ModelListEditor`: `examples` of a `str` field = editable combo,
  `"placeholder_format": "{column}_{func}"`, `"column"` cells from our `"column"`
  factory). Form error texts are prettyqt's plain texts (msgids listed in
  `PRETTYQT_LABELS` of `app/widgets/paramsform.py`, translated in our catalog) plus our
  wordings for the column / file / code editors (`app/errortext.py`); a validator's
  `ValueError` text is shown as is, so translate it (`_()`).
  Every op needs: apply == exec of its generated code, `parse(to_code) == record`, golden
  code (see `tests/test_ops.py`).
- Generated code: one block per step (`# <name or title>` + code, blank line between). The
  parser reads blocks; a block with any unknown statement becomes one `CustomCode` step.
  Each op's code is one statement (`out = <expr of the inputs>`; a few are a block, read by
  `Op.from_block`) that no other op recognises: the parser tries ops in registry order and
  the first match wins. A call the op cannot express is no match and becomes custom code (a
  `CallOp` with keywords its Params lack, more positional arguments than it declares or
  without its `fixed` keywords; a `ColumnOp` expression with keywords its Params lack); a
  matched call with an invalid value is a `ParseError`, one with a value of another kind
  (`labels=False` for a list) is custom code, too. One column name for a
  `columns`-widget list param is read as a one-element list (pandas treats both alike).
- No defensive copies: pandas 3 copy-on-write. Ops never mutate inputs (`CustomCode` gets a
  shallow copy). Ops that use randomness take a seed (`Sample.random_state`, default 0) so a
  recomputed node gives the same result.
- Conventional commits (commitizen hook). The version lives only in `pyproject.toml`.

## Pitfalls

- The engine must not import Qt (subprocess test). Keep pandas behind `frames.py` / ops.
- pytest runs with `-p no:logfire`: logfire's pytest plugin (docs group, via mknodes) plus
  pytest-qt's PySide6 import hook break pydantic's lazy imports at collection time.
- Entry points are read from the installed metadata: after adding an op to `pyproject.toml`
  run `uv sync` (the editable install is rebuilt) or the registry will not see it.
- `astype` with numpy dtype names (`"float32"`) leaves the pyarrow world; use
  `"float32[pyarrow]"` etc. to keep arrow memory sharing.
- Arrow memory: with the default pyarrow pool (jemalloc/mimalloc) RSS keeps freed memory;
  `ARROW_DEFAULT_MEMORY_POOL=system` for measurements.
- The GPU plot stack (`rendercanvas`, `fastplotlib`, `pygfx`, `wgpu`) is imported only after
  the `QApplication` exists and only when the user picks it (`plotbackends.probe_gpu` on the
  view pool): `rendercanvas.qt` switches Qt to XWayland if imported before the app on
  Wayland, and the import costs ~2 s (`test_the_app_does_not_import_the_gpu_stack_until_asked`).
  The probe also imports fastplotlib (once the app exists) and draws every graphic kind
  off screen to compile their shaders (`gpugraphics.warm_up`); a new graphic kind or
  material option in `gpuplotview` goes through `gpugraphics` so the warm-up draws it too
  (`test_the_warm_up_compiles_the_shaders_of_the_view`).
  fastplotlib positions are float32: `gpuarrays` builds them relative to an origin.
- New UI strings: add the German translation (`uv run duty lang`, edit
  `locales/de/LC_MESSAGES/datacook.po`, compile) or `test_german_catalog_is_complete` fails.
- Tests that close a `MainWindow` with unsaved changes rely on the autouse fixture in
  `tests/app/conftest.py` (no modal Save? dialog); outside it, set
  `window.project.ask_save_changes`.
- Cyclic gc runs only on the GUI thread (`prettyqt.utils.guithreadgc`, enabled in
  `application.main` and for the app tests by a package-scoped autouse fixture in
  `tests/app/conftest.py`): an automatic collection on a worker frees Qt objects of closed
  windows off the GUI thread and crashes the process. A script or test that builds the app
  outside both needs `guithreadgc.enable()` too.
- License: MIT (`LICENSE`, `license = "MIT"` in pyproject.toml).
