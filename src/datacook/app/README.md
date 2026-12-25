# datacook.app: core API for docks and widgets

Design: `DATACOOK_APP_DESIGN.md` (owner's OSS workspace). This file lists what a dock /
widget uses. Rule of thumb: **docks own widgets only**; they read the session, `AppState`
and the view slots, write `AppState` and call controllers. They never call
`Session.add/update/remove/pin/unpin` and never hold a full frame of their own.

## Registering a dock (no shared file to edit)

`uimodules.UI_MODULES` already lists every planned module (`docks.dataview`, `docks.tables`,
`docks.nodetree`, `docks.code`, `widgets.memoryindicator`, `docks.params`, `actions`,
`controllers.project`, `docks.schema`, `docks.messages`, `docks.recipes`, `docks.plots`, `docks.groups`, `docks.console`,
`agentserver`, `docks.agentchat`). Missing modules are skipped, so a
work package only creates its module. A module may define:

```python
from datacook.app.uimodules import DockSpec
from datacook.i18n import _


def create(app: AppController, window: MainWindow) -> QWidget: ...


DOCKS = (DockSpec("nodetree", _("Steps"), "left", create),)
# area: "left" | "right" | "bottom" | "central" | "status"; tabify_with="<dock id>";
# stretch=<n>: share of the height among the docks stacked in the left / right area


def install(app: AppController, window: MainWindow) -> None:
    """Optional; runs after all docks exist: menus, toolbar, shortcuts."""
    window.menu("file").addAction(...)  # keys: file, edit, view, steps, help
```

`window.docks[id]` (QDockWidget), `window.widgets[id]` (what `create` returned). Dock titles
are re-read with `str(spec.title)` on `app.state.language_changed`; a dock widget with own
texts connects to that signal itself (`retranslate()`).

## Modules (what each WP added)

| Module | What | Hooks / API for tests and other docks |
|---|---|---|
| `docks/nodetree.py` | Steps tree (`NodeTreeModel`: ids + structure only; badges, shape, size); rename (F2), comment, branch, delete (Del), delete one step keeping the following steps (Shift+Del) | `widget.model.index_of(id)`, `widget.view`, `widget.remove_step(id)`, `widget.extra_actions` (more context menu entries) |
| `docks/tables.py` | Tables dock (above Steps): the end of every line of steps (`engine/tables.py`: `table_ids`, `table_name`), rows touched only where they changed; rename (F2); no selection while the current step is a middle step; never computes a frame | `widget.model.ids()`, `widget.model.index_of(id)`, `widget.view`, `widget.edit_name()` |
| `docks/dataview.py` | central data view: one `DataFrameViewer` per slot ("node", "preview"), overlays for slot states ("Code not run yet" with "Check code…" = `app.code_review_requested`), display-only sort (permutation on the view pool), "Add as sort step"; the cell menu (right click: steps from the cell's value, `cellactions.py` (Qt-free): direct steps with a name, one undo step each, or `OpActions.start` with values filled in; only the clicked / selected cells are read, Arrow's null count, no column scan; preview: Copy only); the start screen (`widgets/startscreen.py`) while the project has no steps; View > "Colour numbers by value" (`AppSettings.color_scale`) | `view.page`, `view.viewer`, `view.is_sorting()`, `view.add_sort_step()`, `view.cell_menu(row, column)` (model positions; actions `cell-<key>`), `view.cell_info(row, column)`, `view.run_cell_action(entry)`, `view.start` (`StartScreen`: buttons, `recent_entries(kind)`, `recent_buttons`), `view.is_start_shown()`, `view.set_color_scale()` |
| `docks/code.py` | code pane (`CodeController`: one render per event-loop turn, span of the current step highlighted, error markers) | `pane.editor` |
| `widgets/memoryindicator.py` | status bar: cache / budget / RSS, menu of cached steps, "Free memory" | — |
| `widgets/opbrowser.py` | the ops as prettyqt `FilterTree` groups (one closed group per category; `search_text(op)` = keywords: English texts, id, pandas call) | `op_groups(ops)`, `op_item(op)`, `search_text(op)` |
| `docks/params.py` | `ParamsPanel`, the "Operations" dock (id `params`): browse state (prettyqt `FilterTree`, groups from `widgets/opbrowser.py`: search field + category tree of every op, "Recently used", ops that cannot start greyed with the reason; one click / Enter starts) and edit state (`ParamsForm` of the open preview, column editors from `widgets/columnchooser.py` with columns of kinds the field cannot take disabled (`engine.ops.base.field_kinds`), rows for `list[Model]` fields (prettyqt's `ModelListEditor`, column cells from the same factory), live preview, Apply / Discard, "← Operations" back link). A new step holds back the errors of untouched fields (prettyqt's `defer_errors=True`; Apply stays disabled, the status line says what is still needed; Apply / Enter shows them all); error texts from prettyqt plus ours for the column / file / code editors (`errortext.py`, Qt-free) | `panel.browser` (`FilterTree`: `set_filter()`, `visible_ids(group)`, `item_row(id, group)`, `get_item(id)`, `activate(id)`), `panel.is_browsing()`, `panel.start_op(id)`, `panel.back()`, `panel.confirm_back` (also asked by `app.preview.may_discard()`: another op or edit, New, Open, Close), `panel.form.set_value()`, `panel.apply()`, `panel.cancel()`, `panel.needed_text()`, `form.visible_errors()`, `form.reveal_errors()`, `form.is_field_shown(name)` |
| `actions.py` | `OpActions` (object name `op-actions`, `window.op_actions`): one `QAction` per op (`op-<id>`), Steps menu by category, command palette (Ctrl+Shift+P), Edit step (Ctrl+E), Discard preview (Enter / Esc: the params dock and the preview table); `column_menu(column)` = "Transform '<column>'" of the data view header and the Columns list (ops by `engine.ops.base.column_target` and the column's dtype kind, column filled in); `blocker(app, op)` = why an op cannot start; records added ops in `AppSettings.recent_ops` | `ops.start(op_id, prefill=)`, `ops.choose_input` / `choose_inputs` (other inputs of a merge / concat; default: `widgets/tablechooser.py`, tables first, "Show all steps"), `ops.record_recent(id)` |
| `controllers/project.py` | `ProjectController` (`window.project`): New / Open / Save (As), recent projects and data files (`recent_files()`, `recent_data_files()`), Open data (`widgets/readerdialog.py`), exports (CSV / Parquet / Excel / script, `export_notebook()`: marimo / Jupyter), `import_notebook()` (notebook or script -> steps, one undo step, the same code check as opening a project), unsaved-changes prompt on close, window title; code from files: a project with custom code not approved yet (`trust.py`, `AppSettings.trusted_code`) asks first (`widgets/codetrust.py`: Run code / Open without running / Cancel), "without running" blocks those steps in the session until `run_blocked_code()` (connected to `app.code_review_requested`: the data view's "Check code…"); an edit preview of a blocked step does not run | dialog hooks: `ask_open_path`, `ask_save_path`, `confirm_discard`, `ask_save_changes`, `exec_dialog`, `ask_writer_params`, `ask_code_trust`; `run_blocked_code()`, `blocked_code()` |
| `docks/schema.py` | Columns dock: `SchemaModel` of the displayed slot, column statistics on the view pool, categories; a hint while no column is selected; a column row's context menu = "Transform '<column>'" (`OpActions.column_menu`, current step only) | `widget.profile`, `widget.hint`, `widget.column_menu(column)` |
| `docks/messages.py` | Messages dock: `app.notify()`, failing steps, `datacook` log records; View > Language (`application.LanguageMenu`) | — |
| `docks/recipes.py` | Recipes dock (right, tab with Operations) + Steps > Recipes: `RecipeController` (`window.recipes`): save a step path / subtree as recipe, apply to the current or chosen steps (required columns checked first; unknown schemas computed on the view pool, slot "recipe-check"), run an import recipe / on files, library (rename, description, delete, merge, import, export); one undo macro per apply | `controller.create()`, `apply(recipe, targets)`, `apply_to_chosen()`, `import_files()`, `allow_code(recipe)` (code not approved yet: asks), `library` (`engine.recipes.RecipeLibrary`); hooks `ask_text`, `ask_paths`, `ask_save_path`, `ask_targets`, `confirm`, `ask_code_trust` |
| `docks/plots.py` | Plot dock (bottom, tab with Code): one `PlotRecord` (engine `plots`) of the displayed frame, kind combo + `ParamsForm`, follow selected column, zoom re-prepares for the visible range (view pool, slot "plot"), Fit, Copy code (`plots.plot_script`); saved plots of the current node (`Node.plots`: Save / Delete, the saved combo; a shown saved plot takes the form's edits, undoable); renderers (`widgets/plotbackends.py`: the `PlotCanvas` interface, `BACKENDS`, `probe_gpu`): `widgets/plotview.py` (pyqtgraph, extra `plots`) and `widgets/gpuplotview.py` (fastplotlib, extra `gpuplots`; every row of a line / scatter up to `AppSettings.gpu_plot_points`), chosen in the "Renderer" combo (`AppSettings.plot_backend`), each created on its first plot | `dock.set_kind(id)`, `dock.set_params(**fields)`, `dock.set_backend(id)`, `dock.active_backend()`, `dock.record`, `dock.view` (the shown `PlotCanvas`: `data`, `items()`, `grab_image()`; pyqtgraph's `view_box`), `dock.views`, `dock.code()`, `dock.set_shown()`, `dock.save()`, `dock.select_saved(i)`, `dock.remove_saved()`, `dock.saved_index` |
| `docks/groups.py` | Groups dock (bottom, tab with Code; O4): keys = "Group by" columns and / or the time column with a window, statistics of a column; the group table (`engine.ops.groups.summarize` on the view pool, slot "groups", at most 10,000 groups, display-only sort); "Correlation with" (a column per group); Keep / Drop selected (one `get_groups` step, selected), Extract each (one step per group; without keys: Shift+E), "Keep groups where" (`filter_groups_expr` form), selected groups' rows marked in the data view (prettyqt.dataframes row marks, slot "group-marks"), Apply recipe per group (`window.recipes.apply` on the extracted steps), Filter groups… / Calculate per group… and double click (`OpActions.start` with the keys filled in); steps from groups: `app/groupsteps.py` (Qt-free; one exact `get_groups` step, also for time windows); actions only while the table is that of the current step and keys (`dock.is_current()`) | `dock.set_options(by=, time_column=, window=, stats_column=, corr_column=)`, `dock.extract(drop_keys=)`, `dock.filter_by_condition(text)`, `dock.update_marks()`, `dock.marks()`, `dock.table` (`GroupTable`), `dock.model` / `dock.view`, `dock.select_rows(rows)`, `dock.selected()`, `dock.keep(invert=)`, `dock.extract()`, `dock.apply_recipe(recipe)`, `dock.start_op(op_id)`, `dock.freq()`, `dock.is_current()`, hook `confirm` |
| `docks/console.py` | Console dock (bottom, tab with Code; extra `console`): an IPython process of its own (`widgets/consoleview.py`, qtconsole), started when first shown. "Send step" (also Steps menu / step context menu) gives it the current step's table as `df` through shared memory (`datacook.frameshare`, written on the view pool, slot "console"); "Add as step" opens a "Custom code" preview after the sent step with the cells that changed something since (`consolelog.CellLog.step_code()`, Qt-free). No table comes back from the console: the step runs the code | `dock.send()`, `dock.add_step()`, `dock.restart()`, `dock.sent_node`, `dock.agent_sent(...)`, `dock.view` (`ConsoleView`: `log_cells`, `load_table(path, name, on_done)`, agents: `run_agent(execution, on_done)` (visible, `# agent`, queued behind running cells), `cancel_agent()`, `evaluate(expr, on_done)`, `is_ready`) |
| `application.py` | `create_window()`, `main()` (`datacook [project \| data file]`), `set_language()` / `choose_language()` | `open_paths(window, paths)` (command line and dropped files: one project first, recipes, then data files) |
| `agentserver.py` | File > "Serve to agents…": the session as an MCP server (`datacook.mcp`, extra `mcp`) over streamable HTTP on 127.0.0.1 (`AppSettings.agent_port`, bearer token `agent_token`, Host / Origin check); `AppBackend`: tool calls on the server's threads, tree changes on the GUI thread (`bridge.post`), each batch one undo step (`commands.push_applied`), `tree` / `inspect` see `state.current` / `column`; status bar indicator + connect dialog (snippets to copy, Stop, "Agents may run code" = `agent_code`: code steps and the console tools; `agentconsole.py`: the console tools on the Console dock); recipe and plot tools: the Recipes dock's library (`recipes_changed` refreshes its list), an agent's plot on the current step is shown in the Plot dock (`PlotDock.select_saved`), `render_plot` images come from `widgets/plotview.render_png` (an off-screen `PlotView` on the GUI thread) | `window.widgets["agents"]` (`AgentIndicator`: `server` = `AgentServer`: `start()`, `stop()`, `running`, `url`, `token`, `last_change`, signal `committed(edits, undo command)` per batch; `show_dialog()` -> `AgentDialog`) |
| `docks/agentchat.py`, `agentchat.py` | Agent dock (right, tab with Operations; extra `agents`, else a hint how to get it; Ctrl+Shift+A): chat with an ACP v2 agent (`acpclient.AcpClient`: aclientp on an asyncio thread of its own, events to the GUI thread through a queued signal) chosen in the setup dialog (`widgets/agentsetup.py`: ACP registry + custom agents, `AppSettings.agent` / `custom_agents`; per local agent its environment policy `agent_env`: `Launch.environ` = aclientp's `agent_environment`, empty credential variables never passed; a change restarts the agent). DataCook's MCP tools reach the agent over MCP-over-ACP (`DockBackend`, an `AppBackend`), else over the "Serve to agents" HTTP server. Each agent turn (prompt until idle): one Keep / Undo card for all its batches (`AgentController.undo`: the turn's batches and later agent batches off the undo stack, newest first, never past a user change; cards follow Edit > Undo / Redo, "Partly undone" when only some are); batches outside a turn (another agent over HTTP) a card each; each batch's new step selected. History (`agenthistory.py`): each conversation kept per project (`AppSettings.agent_history`); the header's History menu continues one with ACP `session/resume` or shows it read-only above a fresh session; Clear history. A new / opened project (`app.project_reset`) ends the chat session; the agent ends with the window | `window.widgets["agentchat"]` (`AgentChat`: `chat` (prettyqt `ChatWidget`), `history_menu` / `fill_history_menu()`, `controller` (`AgentController`: `submit(text)`, `start()`, `cancel()`, `new_chat()`, `stop_agent()`, `phase`, `tools`, `cards` (`BatchCard`: `commands`, `turn`, `state`), `undo(card)`, `keep(card)`, `cwd()`, `history` (`HistoryStore`), `conversations()`, `can_continue(c)`, `open_conversation(c)`, `clear_history()` (hook `confirm_clear`), `set_keep_history(on)`), `show_setup()` -> `AgentSetupDialog` (`keys()`, `select(key)`, `add_custom()`, hook `edit_custom`, `own_login` / `drop_env` / `env_value()`)) |
| `mainwindow.py` | the shell: docks from the specs, menus, title; window layout saved on close / restored (`AppSettings.window_geometry` / `window_state`), View > Full screen (F11) / Reset layout; files dropped from the OS (`open_files`, after the drop event) | `window.save_layout()`, `restore_layout()`, `reset_layout()`, `set_fullscreen()`, `open_files(paths)` |

The first dock of a tab group is the visible tab (Code before Messages, Operations before
Columns). Initial dock sizes: `mainwindow.DOCK_SIZES`.

## Language switch (`application.py`)

`set_language(app, code | None)` switches the gettext catalog, Qt's `QTranslator` (qtbase)
and `app.state.language`; `choose_language(app, code | None)` also stores the choice in the
settings file (`None` = system language). View > Language (`LanguageMenu`, installed by
`docks.messages`) calls it and `retranslate()`s every `PydanticForm` in the window; other
widgets with own texts connect to `app.state.language_changed`. Give prettyqt.dataframes models /
widgets `translate=datacook.i18n.translate`.

## `app: AppController` (`controllers/app.py`)

| Attribute | What |
|---|---|
| `app.session` | `SessionLike` (engine `Session`): `get`, `nodes`, `roots`, `children`, `ancestors`, `descendants`, `summary`, `error`, `memory`, `is_cached`, `render_code` — lock-protected, cheap on the GUI thread. Read only. |
| `app.state` | `AppState` (below) |
| `app.bridge` | `SessionBridge`: GUI-thread signals for engine events |
| `app.commands` | `CommandController`: every mutation, undoable |
| `app.nodes` | `NodeController`: `nodes.slot` = the "current" `ViewSlot`; `recompute()` |
| `app.preview` | `PreviewController`: `preview.slot` = the "preview" `ViewSlot` |
| `app.jobs` | `JobRunner`: `running_ids()`, `submit_view(slot, fn, *args, on_done=)` (view pool) |
| `app.pins` | `PinBook`: `pinned_ids()` (tree badge "pinned") |
| `app.held_ids()` | nodes whose full frame a view holds (invariant: ⊆ `pins.pinned_ids()`) |
| `app.free_memory()` | drop every unpinned cached frame (memory indicator "Free memory") |
| `app.release_frames(frames)` | free frames on the release thread (the session and the view slots hand over every frame they drop: freeing a large frame on the GUI thread is a stall, ~0.15 s per GiB); `flush_released()` waits for it (tests) |
| `app.notify(text, level, node_id)` | user message -> `message_posted(Message)` (messages dock) |
| `app.new_project()` | empty tree + undo history (project controller) |
| signals | `jobs_changed()` (job indicator, "computing" badges), `message_posted(Message)`, `project_reset()` (`new_project()`: File > New / Open emptied the tree and the undo history), `closing()` (stop what the dock runs itself), `code_review_requested()` ("Check code…" of a step whose code from a file did not run yet) |

## `app.state: AppState` (`state.py`, GUI thread)

Properties with a `<name>_changed` signal, emitted only on a real change:
`current` (node id; `current_changed(old, new)`), `column`, `preview` (`PreviewSpec`: mode
`add|edit`, `op_id`, `target`, `inputs`, `params`), `display` (`"node" | "preview"`: what the
data view and schema dock show), `sort` (`SortSpec(column, descending)`: display-only sort,
reset on selection change), `settings` (`AppSettings`, `update_settings(**changes)`),
`language` (`language_changed`: retranslate).

## `app.bridge: SessionBridge` (`bridge.py`)

Signals (tuples of ids, coalesced per event-loop turn, events of outdated generations
dropped): `nodes_added`, `nodes_removed` (incl. descendants; may name ids a view never saw),
`nodes_changed` (params / name / comment), `nodes_moved` (new parents: a middle step was
deleted or restored; `nodes_invalidated` follows), `nodes_invalidated`, `nodes_materialized`,
`nodes_evicted`, `node_error(id, exc)` (the failing step), `memory_changed()`,
`structure_reset()` (> 200 events at once: rebuild from `session.nodes()`), `drained()`.
`bridge.post(fn, *args)` runs `fn` on the GUI thread (any thread may call it).

## View slots (`slots.py`)

`ViewSlot.holder` is a long-lived prettyqt.dataframes `DataFrameHolder`: bind a viewer / models to it
once (`DataFrameViewer(app.nodes.slot.holder)`), never call `holder.set_df` yourself.
`slot.state_changed(state)`; `slot.state` (`SlotState`: `empty`, `loading`, `ready`, `stale`,
`evicted`, `error`), `node_id`, `generation`, `summary` (last known shape for overlays),
`error`, `error_node` (failing step, may be an ancestor: "Go to step"), `message` (overlay text,
e.g. "computing full result…"). The data view shows `app.nodes.slot` or `app.preview.slot`
depending on `app.state.display`.

## `app.commands: CommandController` (`controllers/command.py`)

`add_node(record, parents=(), name=, comment=, node_id=) -> id` (root, step or branch), `remove_subtree(id)`,
`remove_step(id)` (delete one step, its children move to its parent; raises
`engine.restructure.StepError` with a translated reason for sources / merges / missing columns),
`edit_params(id, record)`, `rename(id, name)`, `set_comment(id, text)` (consecutive edits merge),
`add_plot(id, plot_record) -> index`, `edit_plot(id, index, plot_record)` (consecutive edits of
one plot merge), `remove_plot(id, index)` (saved plots: `Node.plots`),
`with macro(text):` (one undo step), `push_applied(edits, text)` (engine edits that already ran, e.g. an agent's batch: one undo step), `undo()`, `redo()`, `clear()`, `is_clean()` / `set_clean()`
(saved state), `undo_stack` (`createUndoAction` / `createRedoAction`; the main window already
has Undo / Redo in the Edit menu). A failing command raises and is not put on the stack (the
redo history stays). After `add_node`, select the new node with `app.state.current = id` if wanted.

## `app.preview: PreviewController` (`controllers/preview.py`)

`start_add(op_id, inputs, params=None, prefill=None)` (readers: `inputs=()`; `prefill`:
some form values to start with, `PreviewSpec.prefill`), `start_edit(node_id)`,
`set_params(params | None)` from the form's (debounced) value signal, `commit() -> id`
(without params: `params_reader()`, the form's current input, if the params dock set it),
`cancel()`, signals `started(spec)` (a user start: the params dock raises, focuses and
flashes itself), `applied(spec, id)` (`commit()` pushed the step) and `committed(id)`. The form follows `app.state.preview_changed` (e.g. reload
after undo changed the edited step). Previews are not on the undo stack.

The edit state is visible in three places while `app.state.preview` is open: the params
dock's header ("New step: …" / "Editing step n: …"), the data view's preview bar
("Preview — not applied yet", Apply / Discard) and the step tree (the edited step, or a
placeholder row for the new one, marked pending). Enter applies and Esc discards while the
params dock or the preview table has the focus (`keyPressEvent` of those widgets: keys a
field uses itself, like Enter in a code editor, stay with the field).

## Testing

`datacook.app.testing.FakeSession` (Qt-free): requests stay pending until
`fake.complete(req, frame)` / `fake.fail(req, exc, failing=)`; `fake.put(id, frame)` caches a
frame, `fake.evict(*ids)`, `fake.pending(id)`, `fake.pending_previews()`, `fake.pin_counts()`.
`tests/app/conftest.py`: `app` fixture (`AppController(FakeSession)`, debounce 0), `drain(app)`
(deliver the bridge queue), `check_invariant(app)`. Qt-free modules (`protocols`, `settings`, `trust`,
`pins`, `eventqueue`, `jobs`, `consolelog`, `testing`) are tested in `tests/test_app_core.py`, which also runs
in the free-threaded CI job. `tests/app/test_smoke.py` drives the real `MainWindow` with every
module (reader dialog, ops via actions + form, branch, preview edit, undo / redo, display sort,
script export run in a subprocess, save / open); `DATACOOK_MEMORY_SCENARIO=1` adds a 3M-row
memory scenario.
