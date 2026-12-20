# Large data: where the GUI lags

Status: measurements and fixes, 2026-12-15 (branch `perf/gui-lag`, PR #95); the GPU
renderer 2026-12-16 (branch `perf/gpu-prepare`, #97). Tool:
`tools/bench_lag.py`. Machine: 16 cores, 26 GB RAM, shared with other jobs (load 4-5), so
single numbers are noisy: tables give medians of 3 runs (1M rows) and 2 runs (10M rows).

## Summary

- **The app is mostly responsive at 10M rows.** Reading (Parquet 0.9 s, CSV 11 s), column
  statistics (up to 3 s), the header sort (2 s), scrolling, filters, sorts, group-by and
  the pyqtgraph plots of sorted data run on workers and never stall the event loop for more
  than ~120 ms. The engine's design (jobs on threads, reduce before drawing) works.
- **Python code on a worker freezes the GUI.** A custom code step with a Python loop over
  10M rows froze the window for **4.0 s** (of 4.4 s), a `.map(lambda ...)` for **1.2 s**.
  The worker holds the GIL; the GUI thread needs it for every Qt callback into Python
  (painting a table calls `data()` per cell). Fixed partly (GIL switch interval 1 ms:
  **4.0 s -> 0.8 s**, 1.2 s -> 0.7 s); the full fix is a process worker (proposal 1).
- **Freeing frames ran on the GUI thread.** Free memory, editing an early step and File >
  New / Open dropped GBs of frames on the GUI thread: 0.25-0.4 s busy, 1.1 s on project
  open. Now a release thread frees them (GUI busy time of "Free memory" 398 ms -> 12 ms),
  and it frees them piece by piece, because one frame's deallocation holds the GIL for
  all of it (Free memory 285-362 -> 65-79 ms, below). File > New still waits ~0.4 s
  ([#98](https://github.com/phil65/datacook/issues/98)).
- **Full garbage collections took 150 ms on the GUI thread** (~250,000 start-up objects;
  the app collects only on the GUI thread). `gc.freeze()` after start-up: **~0 ms**.
- **Plots that draw a lot stall in paint:** an unsorted line (pyqtgraph, 200,000 zigzag
  points) 0.1-0.8 s per repaint and zoom: now 20,000 points with a hint, no stall. The GPU
  renderer stalled 0.5-0.8 s per 10M-point plot and ~0.2-0.5 s compiling shaders: now
  its arrays are built on the view pool and the shaders compile in the warm-up after the
  GPU probe ([#97](https://github.com/phil65/datacook/issues/97), section below).
- Agent (MCP) tool calls cause no stall: they compute on the server thread. `inspect` with
  `profile=true` took 19 s on 10M rows: now 2.7 s (a 1M-row sample).

## How it is measured

`tools/bench_lag.py run --rows N --dir DIR` drives the real `MainWindow` (offscreen, all
docks, the app's default settings) through the scenarios listed in its docstring. A
`LagMonitor` runs a 10 ms timer on the GUI thread: a gap over 50 ms is a *stall*. For each
stall it records the GUI thread's CPU time in that gap: CPU about equal to the gap means
the GUI thread was busy (work on the GUI thread); much less means it waited (for the GIL
held by a worker, or a lock). gc pauses on the GUI thread are counted separately. With
`--stacks` a watchdog thread samples the GUI thread's and the workers' stacks during
stalls; `--profile <scenario>` runs cProfile. `suite --base <worktree>` runs the same
script on another checkout before each run (A/B). Data: `bench_perf.make_table` (ids,
ints and floats with missing values, 20 cities, 100k-1M customers, timestamps), a 10-step
chain (fill, filter, calculate, text, date parts, sort, group-by, merge, pivot).

"max" = longest stall, "total" = sum of all stalls in the scenario, in ms; "wall" = time
until the result is on screen. Before the fixes (`origin/main` 36da878):

| Scenario | 1M max / total | 10M max / total | 10M wall | Cause |
|---|---|---|---|---|
| Open Parquet (dialog + read) | 0 / 0 | 0 / 0 | 0.9 s | - |
| Open CSV (dialog + read) | 90 / 117 | 71 / 71 | 11 s | reader dialog widgets (GUI, size-independent) |
| Select a step (3 scenarios) | 64 / 64 | 0 / 0 | 0.8-8 s | gc (45-61 ms of it) |
| Column statistics (4 kinds) | 0 / 0 | 0 / 0 | 0.4-3 s | - |
| Scroll middle / end / top | 0 / 0 | 0 / 0 | 0.01 s | - |
| Header sort (display only) | 0 / 0 | 0 / 0 | 2.0 s | - |
| Sort, filter, group-by: preview / Apply | 0-55 | 0-118 | 0.1-5.5 s | table repaint, column widths (prettyqt.dataframes) |
| Custom code `.map(lambda)`: preview | 265 / 265 | 1174 / 2257 | 3.1 s | GIL held by the worker |
| Custom code Python loop: preview | 480 / 480 | 4033 / 4387 | 4.4 s | GIL held by the worker (+ 0.8-1.5 s gc on the GUI thread) |
| Line plot, sorted x (+ zoom) | 0 / 0 | 0 / 0 | 0.4 s | - |
| Line plot, unsorted x | 111 / 207 | 140 / 242 | 0.2 s | pyqtgraph paint of 200,000 points |
| Zoom into the unsorted line | 632 / 1041 | 728 / 1076 | 1.1 s | the same paint, twice |
| Scatter, histogram, heatmap (pyqtgraph) | 0 / 0 | 0 / 0 | 0.2-1.2 s | - |
| Switch to the GPU renderer | 194 / 436 | 172 / 396 | 2.5 s | importing fastplotlib (known, ~2 s) |
| GPU line / unsorted line | 88 / 88 | 616-832 | 0.9 s | positions + buffers of 10M points on the GUI thread |
| GPU scatter | 0 / 0 | 544 / 785 | 2.4 s | the same |
| GPU histogram (first one) | 192 / 192 | 212 / 251 | 0.4 s | shader compile (pygfx, jinja2 templates) |
| Save project | 0 / 0 | 0 / 0 | 0.0 s | - |
| Open project (recomputes the last step) | 468 / 558 | 1083 / 4944 | 9 s | frames freed on the GUI thread (1.1 s), GIL (custom code) |
| MCP `inspect` + profile, `preview`, `batch`, `render_plot` | 0-73 | 0 / 0 | 0.2-20 s | - (server thread) |
| Edit an early step (descendants recompute) | - | 258 / 442 | 9 s | frames freed on the GUI thread |
| Free memory | 68 / 68 | 407 / 407 | 0.4 s | `allocator.release` + freeing on the GUI thread |
| File > New | 0 / 0 | 361 / 361 | 0.4 s | frames freed on the GUI thread |

The edit row comes from `--scenarios code,tree` runs (one per side); the suite's own edit
scenario timed out in some runs and is left out of its medians.

## Causes

1. **GIL held by Python code on a worker.** The GUI thread waited (GUI CPU 14-224 ms of a
   1-4 s stall). Two mechanisms: (a) every Qt -> Python call (a model's `data()` per
   painted cell, a slot, a timer) must take the GIL, and a busy worker hands it over only
   after the switch interval (5 ms by default): a repaint of a small Python table model
   took 300-470 ms instead of 6 ms in a micro benchmark; (b) long C sections that never
   release it (`map_infer` over 10M values, building a column from a 10M-element list). (b)
   cannot be shortened from the app.
2. **Freeing on the GUI thread.** `Session.remove` / `update` / `drop` discarded cached
   frames under the session lock on the calling thread; freeing 2 GiB takes ~0.3 s
   (measured: 290 ms Arrow-backed, 203 ms numpy-backed). On another thread it does not
   block the main thread (longest gap 1 ms in the same measurement).
3. **Full gc of the start-up heap.** `guithreadgc` runs every automatic collection on the
   GUI thread; a full one walks ~250,000 objects: 146-155 ms (measured after the window is
   shown). It also runs collections the worker's allocations trigger: 0.8-1.5 s in the
   10M Python loop (the 10M-element list is traversed by each young collection).
4. **Paint cost of many points.** pyqtgraph paints a 1-px line with a path; for points in
   random x order every segment crosses the plot: 20,000 points 138 ms, 50,000 points
   210-470 ms, 200,000 points 400-500 ms per repaint (sorted x: 35-120 ms). The GPU
   renderer builds a 10M x 3 float32 array and the graphic's buffers on the GUI thread.
5. **Per-frame GUI work in prettyqt.dataframes** (50-110 ms per newly shown frame: column widths
   from formatted cells, the first visible block formatted on the GUI thread). Small and
   size-independent; not worth a change now.

## Fixed in this branch

| Fix | Scenario (10M unless noted) | Before | After |
|---|---|---|---|
| GIL switch interval 1 ms (`application.tune_interpreter`) | Python loop preview, max / total | 4033 / 4387 ms | 775 / 1605 ms |
| | `.map(lambda)` preview, max / total | 1174 / 2257 ms | 732 / 1198 ms |
| | wall time of those (throughput) | 4.4 s / 3.1 s | 5.5 s / 2.5 s (noise: 4.4-6.6 s per run) |
| | micro benchmark: repaint of a Python table model, busy worker | 300-470 ms | 110-135 ms |
| `gc.freeze()` after the window is shown | full collection on the GUI thread | 146-155 ms | 0.0 ms |
| | 1M select scenarios (gc in the stall) | 64 / 52 ms | 0 / 0 ms |
| Release thread for dropped frames (`Session(release=...)`, `ViewSlot.release`, `AppController.release_frames`) | Free memory, GUI busy time | 398 ms | 12 ms |
| | Free memory, longest stall (`code,tree` run / full suite) | 401 / 407 ms | 118 / 377 ms |
| | Edit an early step, max / total (`code,tree` run) | 258 / 442 ms | 0 / 0 ms |
| | Open project, max / total | 1083 / 4944 ms | 717 / 1692 ms |
| | File > New (full suite) | 361 ms | 340 ms |
| | 2nd A/B (`plots,mcp,tree`, 2 runs each): Free memory / File > New / edit, max | 281 / 236 / 239 ms | 233 / 209 / 240 ms |
| Free frames piece by piece on the release thread (`frames.free_in_pieces`: index, column arrays, Arrow chunks, a GIL switch point after each) and drop all of "Free memory"'s frames under one lock hold (`Session.drop(*ids)`); 2026-12-16, after #95, load 13-38 | Free memory, max (2 runs each) | 362 / 285 ms | 65 / 79 ms |
| | Edit an early step, max | 746 / 296 ms | 139 / 115 ms |
| | File > New, max | 518 / 414 ms | 491 / 354 ms (unchanged: #98) |
| Unsorted-x line: at most 20,000 points (was 200,000), hint in the Plot dock's status line and in `render_plot`'s note: "x is not sorted: 20,000 of N rows drawn, sort by x for the full line" | show the plot, max / total | 147 / 244 ms | 0 / 0 ms |
| | zoom into it, max / total | 781 / 1140 ms | 27 / 27 ms (one run 0, one 54) |
| MCP `inspect(profile=True)`: a random sample of 1M rows (seed 0) when longer; missing / min / max / true stay exact (every row), `distinct_in_sample` / `top_in_sample` / mean / std of the sample; `profile_note` says so | 9 columns, wall time | 19.0 s | 2.7 s |
| Reference cycle future -> done callback -> request / job -> future (`Request.add_done_callback`, `JobRunner`): a computed frame waited for the cyclic gc and was freed by it on the GUI thread; now a one-shot callback. And a finished job's request (its future holds the result) goes to the release thread too (`JobRunner(release=...)`): under load the job finished after the step was removed and the GUI thread dropped the frame's last reference | found by the test of review finding 1 (`weakref.finalize` records the thread) | freed on `MainThread` | freed on `datacook-release` |

The release thread removed the GUI thread's own work but not the whole stall: after "Free
memory" and File > New the GUI still waited 0.2-0.25 s with its CPU nearly idle (12-32 ms)
while the release thread freed GBs. Native stack samples (`py-spy record --native --idle
--threads` around the bench, 2026-12-16) showed why:

- The GUI thread sat in CPython's GIL wait (`pthread_cond_timedwait` under `take_gil`):
  inside `free_memory`'s own loop (`Session.drop` -> `_Lock.__exit__`, right after it had
  handed the previous frame over) and in Python callbacks such as the agent dock's
  `_refresh_cards` after `QUndoStack::clear` (File > New).
- The release thread meanwhile ran pyarrow's `ChunkedArray` deallocation: Arrow buffer
  destructors and one `munmap` per buffer (`allocator.configure` maps every buffer of
  1 MiB and more on its own), all inside the C deallocation that dropping the frame's last
  reference starts. It never returns to bytecode, so it never hands the GIL over: one 10M
  frame holds it for 0.1 s and more.
- That is also why freeing one frame at a time with pauses did not help (Free memory
  174-177 ms, File > New 217-225 ms): the unit has to be smaller than a frame.
- Not the kernel's memory-map lock alone: a micro benchmark freeing the 10M chain's frames
  on a thread while the main thread allocates stalls it at most 37 ms.

Fix: `frames.free_in_pieces` takes each frame's index, column arrays and Arrow chunks
first, drops the frame (cheap while the pieces are referenced), then drops the pieces one
at a time with `time.sleep(0)` after each, so a waiting GUI thread gets the GIL between
two `munmap` batches of one column chunk. "Free memory" drops all its frames under one lock
hold (`Session.drop(*ids)`), so its loop no longer waits behind each hand-over. Numbers in
the table above. File > New still waits ~0.4 s with the same low GUI CPU: a second cause,
open in [#98](https://github.com/phil65/datacook/issues/98).

The switch interval only matters while another thread wants the GIL, so an idle GUI costs
the worker nothing; the wall times above did not change beyond the noise. 0.2 ms helped a
little more at 1M (Python loop 390 -> 203-236 ms) but takes more switches; 1 ms is the
measured middle.

## GPU renderer: arrays off the GUI thread, shaders in the warm-up (#97)

Branch `perf/gpu-prepare`. What the GUI thread did per GPU plot, found with a shader-cache
trace and cProfile:

- `_positions`: the (n, 3) float32 array (10M points: ~1 s under load), and fastplotlib
  copied it again in `VertexPositions` (`BufferManager` copies every array: 120 MB, 1-3 s
  of page faults on the loaded machine).
- Shader compiles (5-40 ms each). The warm-up after the probe drew plain pygfx objects:
  other variants than fastplotlib's (no directional light, other alpha modes, no pick
  output), so it saved nothing for the plots. And fastplotlib 0.7 adds an ambient +
  directional light pair with every `MeshGraphic` (never removed): each histogram / bar /
  box plot changed the light set and recompiled every shader of the plot (the "first GPU
  histogram" row above), and the lights piled up.

Now: `gpuarrays.build(PlotData)` (numpy only) runs in the prepare job when the GPU draws:
positions, rectangle meshes, outlines, RGBA images and the origin (the lower data bound:
it depends on the data only, the camera stays on the GUI thread). fastplotlib gets the
positions as a ready `pygfx.Buffer` (no copy). The probe imports fastplotlib on the view
pool (the app exists by then) and draws every graphic kind of the view off screen with the
same functions as the view (`gpugraphics`); the figure has its one light pair from the start
and the pairs meshes bring are dropped. After the probe no plot kind compiles a shader on
the GUI thread (test); before, 11 compiles.

GUI-thread CPU per scenario (`gui_cpu_all_ms`: from the action until 0.2 s after the plot
is on screen, stalls or not; it includes ~50-90 ms of the benchmark's own event-loop
polling), `suite --scenarios plots --repeat 2` against `main` (b5b0dd9), both runs per
side. Load average 8-14 (1M) and 19-21 (10M) on 16 cores, other agents running:

| Scenario | 1M before | 1M after | 10M before | 10M after |
|---|---|---|---|---|
| Switch to the GPU renderer (probe) | 1484 / 2725 | 1213 / 785 | 2499 / 1530 | 1117 / 1068 |
| GPU line (sorted x: every row) | 286 / 385 | 226 / 165 | 683 / 399 | 275 / 321 |
| GPU unsorted line (20,000 points) | 136 / 204 | 176 / 98 | 413 / 327 | 156 / 171 |
| GPU scatter (every row) | 208 / 247 | 249 / 157 | 1186 / 1125 | 790 / 544 |
| GPU histogram (first one) | 419 / 490 | 239 / 128 | 885 / 667 | 329 / 282 |
| GPU heatmap | 158 / 214 | 303 / 132 | 357 / 178 | 288 / 246 |

Longest stall at 10M (medians): switch 927 -> 131 ms, line 308 -> 144 ms, scatter 551 ->
297 ms, histogram 548 -> 140 ms. The 1M scatter / heatmap rows are within the noise. What
stays on the GUI thread at 10M (cProfile of the scatter): the upload (`write_buffer`) and
waiting for the GPU (`poll_func`, ~1 s under load: the offscreen Qt platform reads every
frame back; on a screen it presents without the readback), plus the plot form of the new
kind (0.4 s, not GPU).

## Proposals

Built in PR #95: 2 (unsorted lines) and 6 (MCP profile); 4 built later (2026-12-16).
Built in `perf/gpu-prepare`: 3.
The others are issues now.

1. **Process worker for Python-heavy steps**
   ([#96](https://github.com/phil65/datacook/issues/96); medium effort, the only full fix
   for cause 1). Run `custom_code` (and later per-row `apply` / `map` ops; an op flag like
   `Op.holds_gil`) in a warm forkserver process: inputs through shared memory
   (`datacook.frameshare`, already used by the Console dock), the result back the same way.
   Expected: the 4 s / 1.2 s stalls go to ~0 (estimate), plus the GUI-thread gc of
   cause 3. Cost: copying the input into shared memory (about the frame's size; not
   measured here), process start once. PySide6 has no free-threaded wheels and
   numpy / pyarrow do not load in subinterpreters, so a process is the way.
2. **Unsorted line plots draw less**: done (20,000 points + hint; table above). Markers or
   a density for unsorted x would be the next step if someone needs more.
3. **GPU renderer: prepare positions on the view pool and warm the shaders**: done
   (section above). Was: ([#97](https://github.com/phil65/datacook/issues/97); medium). Build the float32
   positions in the prepare job (it runs on the view pool already) and compile the graphic
   kinds' shaders once after the GPU probe. Expected: the 0.5-0.8 s stall at 10M points
   becomes the upload only (not measured), the first-time 0.2 s shader stall moves to the
   probe. Renderer is opt-in and not in the binaries yet.
4. **Free frames in pieces**: per frame no gain; per column / Arrow chunk it fixes Free
   memory and editing an early step (above). File > New is still open (#98).
5. **prettyqt.dataframes: show a new frame without GUI-thread formatting**
   ([prettyqt#223](https://github.com/phil65/prettyqt/issues/223), ex cutepandas#3; upstream, small gain):
   format the first visible block and compute column widths on the view pool before the
   swap. 50-110 ms per newly shown frame today.
6. **MCP `inspect(profile=True)` on 10M rows**: done (sample; table above).

Not needed for responsiveness, by these measurements: lazy readers or polars (reads cause
no stalls; they matter for memory), chunked views (scrolling a 10M-row table never
stalled), a process worker for pandas ops (they release the GIL well enough).

## Reproduce

```bash
uv run python tools/bench_lag.py gen --rows 10000000 --dir /tmp/lag
uv run python tools/bench_lag.py run --rows 10000000 --dir /tmp/lag --stacks --json out.json
uv run python tools/bench_lag.py suite --rows 1000000 --dir /tmp/lag --repeat 3 \
    --base ~/dev/.oss-worktrees/<main checkout with .venv>
```

10M rows need 1.3 GB of files and ~5 GB of RAM (RSS of a full run: 5.2 GB); run one at a
time. `--stacks` is for diagnosis: its sampling thread deadlocked 2 of ~20 runs.
