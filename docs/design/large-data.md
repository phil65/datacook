# Large data: where the GUI lags

Status: measurements and first fixes, 2026-12-15 (branch `perf/gui-lag`). Tool:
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
  open. Now a release thread frees them (GUI busy time of "Free memory" 398 ms -> 12 ms).
- **Full garbage collections took 150 ms on the GUI thread** (~250,000 start-up objects;
  the app collects only on the GUI thread). `gc.freeze()` after start-up: **~0 ms**.
- **Plots that draw a lot stall in paint:** an unsorted line (pyqtgraph, 200,000 zigzag
  points) 0.1-0.6 s per repaint and zoom; the GPU renderer 0.5-0.8 s per 10M-point plot
  and ~0.2 s to compile shaders the first time a plot kind is shown. Proposals 2 and 3.
- Agent (MCP) tool calls cause no stall: they compute on the server thread.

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
| Sort, filter, group-by: preview / Apply | 0-55 | 0-118 | 0.1-5.5 s | table repaint, column widths (cutepandas) |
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
5. **Per-frame GUI work in cutepandas** (50-110 ms per newly shown frame: column widths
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

What is left after "Free memory" and File > New is a wait (GUI CPU 12-23 ms of 118-377
ms) while the release thread frees GBs. The GUI thread does not wait for the GIL there in
the micro benchmark, so this is probably the kernel's memory-map lock (unmapping and page
faults contend): an estimate, not measured. Freeing in smaller steps could shorten it.

The switch interval only matters while another thread wants the GIL, so an idle GUI costs
the worker nothing; the wall times above did not change beyond the noise. 0.2 ms helped a
little more at 1M (Python loop 390 -> 203-236 ms) but takes more switches; 1 ms is the
measured middle.

## Proposals (not built; ranked by gain for effort)

1. **Process worker for Python-heavy steps** (medium effort, the only full fix for cause
   1). Run `custom_code` (and later per-row `apply` / `map` ops; an op flag like
   `Op.holds_gil`) in a warm forkserver process: inputs through shared memory
   (`datacook.frameshare`, already used by the Console dock), the result back the same way.
   Expected: the 4 s / 1.2 s stalls go to ~0 (estimate), plus the GUI-thread gc of
   cause 3. Cost: copying the input into shared memory (about the frame's size; not
   measured here), process start once. PySide6 has no free-threaded wheels and
   numpy / pyarrow do not load in subinterpreters, so a process is the way.
2. **Unsorted line plots draw less** (cheap; owner's call on what to show). `MAX_UNSORTED =
   200_000` costs 0.1-0.6 s per repaint and per zoom. Options: lower it to 20,000 (138 ms
   measured) or show markers / a density for unsorted x with a hint "sort by x for a
   line". Engine constant (`plots/kinds.py`), also used for agent images.
3. **GPU renderer: prepare positions on the view pool and warm the shaders** (medium).
   Build the float32 positions in the prepare job (it runs on the view pool already) and
   compile the graphic kinds' shaders once after the GPU probe. Expected: the 0.5-0.8 s
   stall at 10M points becomes the upload only (not measured), the first-time 0.2 s
   shader stall moves to the probe. Renderer is opt-in and not in the binaries yet.
4. **Free frames in pieces** (small, uncertain). If the remaining 120-380 ms wait after
   "Free memory" / File > New is the memory-map lock, freeing frame by frame with short
   pauses on the release thread would spread it. Measure first.
5. **cutepandas: show a new frame without GUI-thread formatting** (upstream, small gain):
   format the first visible block and compute column widths on the view pool before the
   swap. 50-110 ms per newly shown frame today.
6. **MCP `inspect(profile=True)` on 10M rows takes 20 s** (agent latency, no GUI stall):
   profile a sample, or the columns asked for only.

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
