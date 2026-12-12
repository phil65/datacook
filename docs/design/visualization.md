# Visualization: backends, measurements, design

Status: research note and prototype (WP5.1 "plots"), 2026-12-11. Prototype: branch
`autorun/visualization` (engine `datacook.engine.plots`, dock `datacook.app.docks.plots`).

## Summary

- **Reduce in the engine, draw little.** The plot data is reduced to the view before any
  widget sees it: min / max per pixel column for lines, a points-per-pixel grid for big
  scatters, bins for histograms, `value_counts` / `groupby` for bars. For 10M rows this
  costs 5 ms (line), 170 ms (density grid) and about 100 ms (histogram) in numpy, and the
  widget gets at most about 5,000 points or one image. At that size every backend
  measured here, except QtGraphs, draws in 20 to 100 ms. Once the data is reduced, the
  backend choice matters much less.
- **Recommended backend: pyqtgraph** (MIT, 4 MB, numpy only, plain QWidget). It is the
  fastest backend here for reduced data (23 ms first render, about 10 ms update for 10k
  line points), and it has pan / zoom, date axes, images and bars. Added as the optional
  extra `plots`.
- **Do not use QtGraphs 2D or QtCharts.** QtGraphs is the slowest by far (scatter: 3.7 s
  and 1.1 GB for 10,000 points; line: 16 s for 1M points) and needs QML. QtCharts is
  deprecated and slow without its OpenGL mode. Both Qt C++ modules are licensed **GPL-3.0
  or commercial**, not LGPL (the PySide6 wheel metadata only says LGPL).
- **Plots are records with code**, like steps: a `PlotRecord` (kind id + frozen pydantic
  params with the usual column hints) on a node; `prepare()` (engine, Qt-free, view pool)
  gives `PlotData`; `to_code()` gives pandas / matplotlib code, so "Copy code" produces a
  runnable script (the steps + the plot). Kinds come from the entry point group
  `datacook.plots`.

![The prototype Plot dock on 2M rows: line (min / max per pixel), scatter (density),
histogram, bar](img/plot-dock.png)

## Options measured

Machine: Ryzen 7 7840-class laptop (16 threads, Radeon 780M iGPU), Linux, Python 3.15.2,
PySide6 6.12.1, numpy 2.5, pandas 3.1, pyarrow 26. `QT_QPA_PLATFORM=offscreen`: Qt still
gets a **hardware** OpenGL context through EGL here (`glGetString(GL_RENDERER)` = "AMD
Radeon 780M"), so the GPU paths (QtGraphs / QtQuick RHI, QtCharts OpenGL series, vispy)
really ran on the GPU. fastplotlib ran on wgpu's offscreen canvas (Vulkan, the same GPU).
Under Xvfb the GL context is llvmpipe (software), so measuring under Xvfb would have been
unfair to the GPU backends. Other work was running on the machine at the same time:
expect about ±30 % noise. Treat the numbers as orders of magnitude.

Harness: `tools/bench_plots.py` (one subprocess per case, 120 s timeout, killed above 6 GB
RSS). Per backend / kind / point count it measures: *first render* (create the item and
hand over the data, then force a render: `QWidget.grab()`, `FigureCanvas.draw()`,
`QQuickWidget.grabFramebuffer()`, `SceneCanvas.render()`, `canvas.draw()`), *update* (new
y values of the same size, then render), *pan / zoom* (x range set to the middle 10 %,
then render), and the resident memory the backend adds. All numbers are milliseconds;
cells are "first render / update / pan-zoom".

**Line** (`x` = row number, `y` = random walk, float64):

| backend | 10,000 | 1,000,000 | 10,000,000 | +RSS (largest that ran) |
|---|---:|---:|---:|---:|
| QtGraphs 2D (QQuickWidget) | 209 / 100 / 33 | 16,441 / 8,198 / 2,749 | killed > 6 GB | 469 MB (1M) |
| QtCharts (raster) | 37 / 13 / 6 | 1,572 / 1,687 / 582 | 15,179 / 11,335 / 5,928 | 2,026 MB (10M) |
| QtCharts (OpenGL series) | 206 / 6 / 6 | 379 / 61 / 17 | 1,384 / 537 / 124 | 320 MB (10M) |
| pyqtgraph | 23 / 10 / 10 | 257 / 142 / 105 | 1,626 / 1,615 / 586 | 430 MB (10M) |
| pyqtgraph + own downsampling | 25 / 7 / 6 | 37 / 22 / 13 | 162 / 79 / 17 | 14 MB (10M) |
| matplotlib (QtAgg) | 39 / 26 / 20 | 111 / 86 / 35 | 524 / 522 / 59 | 340 MB (10M) |
| vispy (GL) | 105 / 5 / 5 | 128 / 7 / 4 | 229 / 55 / 15 | 113 MB (10M) |
| fastplotlib (wgpu) | 841 / 6 / 6 | 958 / 26 / 16 | 1,712 / 175 / 84 | 132 MB (10M) |

**Scatter** (correlated normal x / y, 3 px markers):

| backend | 10,000 | 100,000 | 1,000,000 | 10,000,000 |
|---|---:|---:|---:|---:|
| QtGraphs 2D | 3,683 / 2,902 / 173 (1.1 GB) | killed > 6 GB | – | – |
| QtCharts (raster) | 601 / 33 / 4 | 72,372 / 389 / 168 | > 120 s | – |
| QtCharts (OpenGL series) | 267 / 8 / 7 | 257 / 12 / 5 | 308 / 56 / 15 | 1,485 / 632 / 83 |
| pyqtgraph | 95 / 38 / 7 | 757 / 385 / 19 | 10,853 / 4,586 / 139 | > 120 s |
| matplotlib (`plot(..., marker=".")`) | 20 / 16 / 15 | 31 / 24 / 16 | 197 / 181 / 46 | 2,238 / 1,563 / 359 |
| vispy (GL markers) | 87 / 10 / 9 | 44 / 8 / 2 | 97 / 69 / 3 | 1,438 / 786 / 29 |
| fastplotlib | 861 / 6 / 4 | 1,819 / 20 / 22 | 831 / 14 / 10 | 1,607 / 108 / 98 |

**Histogram of 10M values** (the engine bins, 100 bars drawn): every backend takes 15 to
100 ms. The binning dominates (below).

What the numbers say:

- **QtGraphs 2D** builds its geometry on the CPU: line series become QtQuick shape paths,
  and the default scatter markers cost about 100 KB of memory per point. Even 10,000
  scatter points take 3.7 s and 1.1 GB. It is GPU-rendered, but the per-point CPU work
  makes it the slowest option measured. The 2D API also only exists in QML (`GraphsView`);
  QtGraphsWidgets has only the 3D graphs.
- **QtCharts** without OpenGL scales badly: scatter with 100k points takes 72 s, and a
  10M line takes 15 s and 2 GB. Its OpenGL series mode is fast (lines and scatter only,
  no bars), but the module is deprecated in favour of QtGraphs, and `QWidget.grab()`
  misses the OpenGL overlay (the harness grabs the overlay's framebuffer separately).
- **pyqtgraph** is the fastest of all for small data (about 10k points). Raw scatter
  costs about 7.5 µs per point (100k: 0.75 s), so big scatters need the density grid
  below. Its own `setDownsampling(mode="peak") + setClipToView` makes 10M-point lines
  interactive (162 / 79 / 17 ms), which confirms the min / max approach. That built-in
  only works for lines and only inside pyqtgraph, so the prototype does the same
  reduction in the engine instead.
- **matplotlib** is better than its reputation (Agg simplifies paths; markers via
  `plot()`; `ax.scatter` would be much slower). But it re-renders the whole figure on
  every pan step (20 to 60 ms) and costs 80 MB of dependencies plus 0.4 s of import time.
  It is the right target for the **generated code**, not for the interactive view.
- **vispy / fastplotlib** (GPU) handle 10M raw points interactively (pan: 15 to 100 ms).
  But they are canvases, not chart widgets: axes, ticks, legends, date axes and bar
  charts are DIY (vispy) or young (fastplotlib 0.7: no bar graphic, Qt integration
  through rendercanvas, 0.8 s to the first frame because wgpu has to start). They only
  win when the raw points are handed over, which engine-side reduction makes unnecessary.
- **Vega-Lite / plotly in QtWebEngine**: not benchmarked for rendering. Handing over the
  data alone rules them out for big frames: `json.dumps` of 1M x values takes 160 ms,
  before the browser parses and draws anything. WebEngine is also an extra Chromium
  process. A possible later use: small aggregated "report" charts, or HTML export.

### Dependency weight, import time, license

Import time: a fresh process imports `PySide6.QtWidgets` + the backend (best of 3). Sizes
are the installed files of the wheels the backend adds to datacook's environment (PySide6,
numpy, pandas, pyarrow are already there).

| backend | adds to the env | import (QtWidgets alone: 85 ms) | license |
|---|---:|---:|---|
| QtGraphs / QtCharts / QtDataVisualization | 0 (in `PySide6-Addons`, 155 MB, already a dependency) | 99 / 78 ms | Qt module: **GPL-3.0 or commercial**; PySide6 bindings: LGPL-3.0 / GPL |
| QtWebEngine | 0 (`PySide6-WebEngine`, 266 MB, already a dependency) | 100 ms | LGPL-3.0 / GPL / commercial |
| pyqtgraph 0.14 | 4 MB (pyqtgraph, colorama) | 329 ms (135 ms after the app's own imports) | MIT |
| matplotlib 3.11 | 80 MB (matplotlib, fonttools, pillow, kiwisolver, contourpy, ...) | 417 ms | matplotlib license (PSF-style, BSD-compatible) |
| vispy 0.17 | 21 MB (vispy, freetype-py, kiwisolver, hsluv) | 259 ms | BSD-3-Clause |
| fastplotlib 0.7 | 27 MB (fastplotlib, pygfx, wgpu, rendercanvas, uharfbuzz, ...) | 694 ms | Apache-2.0 (pygfx, wgpu: BSD-2) |

Licensing detail: Qt's own SBOM for the C++ modules (`qtgraphs-6.11.3.spdx`,
`qtcharts-6.11.3.spdx`, checked in the KDE 6.11 runtime on this machine) declares
`LicenseRef-Qt-Commercial OR GPL-3.0-only` for Qt Graphs and Qt Charts. The Qt docs
header says the same for Qt Graphs ("Commercial or GPLv3"). The PySide6 wheel's
`License-Expression: LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` (and its SBOM for the
binding `.so` files) only covers the bindings. datacook's own code would stay MIT (MIT is
GPL-compatible), but a distributed datacook that uses these modules is GPL-3.0 as a whole.
Anyone building something closed on top of it would need a Qt commercial license. The
prototype therefore uses no QtGraphs / QtCharts, and the app keeps importing only LGPL Qt
modules.

## Data reduction (engine, numpy)

10M rows, float64, numpy, best of 3 (`tools/bench_plots.py aggregate`, plus
`datacook.engine.plots.reduce` on the same data):

| step | time | result size |
|---|---:|---|
| pandas `double[pyarrow]` column → numpy (no nulls) | 0.006 ms (zero-copy) | – |
| same with one null (`to_numpy(na_value=nan)`) | 136 ms (copy) | – |
| `is_sorted(x)` (choose the reduction) | 3 ms | – |
| finite min / max | 4 ms (pyarrow `min_max`: 41 ms) | – |
| `minmax_line`, whole range, 1,200 px | 4.5 ms | ≤ 4,800 points |
| `minmax_line`, zoomed to 10 % | 0.3 ms | ≤ 4,800 points |
| `density` 1,200 × 700 grid (`bincount`) | 120 to 170 ms | 840k cells (an image) |
| `np.histogram2d` for the same grid | 1,524 ms | (10× slower: not used) |
| `histogram`, 100 bins (`np.histogram` with an explicit range) | 55 to 105 ms | 100 bars |
| random sample of 100k rows | 4 ms | (not used: sampling hides outliers) |

Strategies:

- **Lines (sorted x)**: M4-style min / max per pixel column (`reduce.minmax_line`): per
  bucket the first, min, max and last point. At that width it draws the same as all points
  (spikes stay, unlike sampling). x must be sorted (a time column, the row number);
  checked once per column and memoized. Zooming re-runs it for the visible range on the
  view pool (about 30 ms after the 80 ms debounce for 10M rows), so detail follows the zoom.
- **Lines with unsorted x**: no pixel buckets possible (the row order is the line).
  `reduce.stride` keeps every k-th row (≤ 200k points), and the status says so.
- **Scatter**: up to `max_points` (default 20,000) in the view → real markers, else a
  points-per-pixel grid (`reduce.density`, one `bincount` per chunk of 256k rows, so
  no full-length temporaries) drawn as an image with a log
  colour scale. This is the datashader idea without datashader. Zooming in far enough
  brings the markers back.
- **Histogram**: `np.histogram` over the finite range. The edges are identical to
  `Series.plot.hist(bins=...)` (tested).
- **Bar**: `value_counts()` / `groupby(...).agg()` in pandas (pyarrow strings:
  `value_counts` on 10M rows ≈ 150 ms in the app), top N, then optionally sorted by label.
- Not done yet: datetime x with nulls (it works, but the conversion copies), GPU
  aggregation, and caching reduced results across nodes.

In the app (10M-row Parquet, prototype dock, offscreen): line 180 ms, scatter (density)
330 ms to 1.4 s, histogram 180 ms, bar 150 ms from choosing the plot to the drawn result;
zoom about 110 ms including the 80 ms debounce. The first plot of a column is the
expensive one; switching plots on the same columns reuses the memoized arrays.

## Design

```
engine (Qt-free)                                app (Qt)
----------------                                --------
PlotRecord(plot_id, params) ── PlotKind ──┐     PlotDock (docks/plots.py)
  params: frozen pydantic,                │       kind combo + ParamsForm (column choosers)
  column hints like op params             │       follows AppState.display / current / column
PlotKind.prepare(params, PlotSource, View)│──▶    jobs.submit_view("plot", prepare, ...)
  -> PlotData(layers=XY | Bins |          │       PlotView (widgets/plotview.py, pyqtgraph)
     Category | Density, bounds, note)    │         draws layers, emits view_changed(View)
PlotKind.to_code(params, var) -> code ────┘       "Copy code" = plot_script(script, node, record)
registry: entry points "datacook.plots"
reduce.py: minmax_line / stride / density / histogram (numpy only)
frames.plot_values / category_values (the only pandas access)
```

- **Records, not widgets.** A plot is `PlotRecord(plot_id, params)` (`to_json` /
  `from_json`), exactly like `OpRecord`. Params are frozen pydantic models with the same
  `json_schema_extra` column hints (`"column"`, `"columns"`), so the dock reuses
  `ParamsForm` and the column choosers, and recipes / renames could follow column
  references later (`ops.base.column_refs` works on them unchanged). An empty column
  chooser counts as "not set".
- **Plot kinds as plugins.** `PlotKind` (id, title, icon, `Params`, `primary` = the field
  "follow selected column" fills, `zoomable`, `imports`, `prepare`, `to_code`,
  `defaults`) is registered in the entry point group `datacook.plots` (`default_plots()`).
  The built-ins are `line`, `scatter`, `histogram`, `bar`. A third-party kind (box plot,
  scatter matrix, regression) returns the existing layer types, so the renderer needs no
  change.
- **Everything is code.** `to_code` produces pandas plotting calls (matplotlib backend,
  one figure per plot: `fig, ax = plt.subplots()` + `df.plot.line(x=..., y=[...], ax=ax)`)
  on the node's script variable (`codegen.Script.variables`). `plot_script()` returns
  steps + plot + `plt.show()`. Tests run the generated code against a recording pandas
  plotting backend (`tests/plot_backend.py`, no matplotlib needed) and check that it plots
  the same data `prepare` computes (bins, bar labels / heights), like the op rule "apply ==
  exec of the code". The interactive view shows the reduced data. The script plots all
  rows, and matplotlib's path simplification keeps that fast (table above).
- **Where the work runs.** `prepare` runs on the view pool (`JobRunner` slot "plot"). A
  newer request replaces the old one, and stale results (other frame, record or view) are
  dropped. `PlotSource` memoizes the float64 columns, their ranges and sortedness for the
  shown frame, and is dropped as soon as the slot's frame changes. Each prepare first
  drops the columns the previous one did not use (`PlotSource.sweep`), so following the
  selected column through a wide 10M-row table does not pile up 80 MB copies. The dock holds no frame
  of its own (memory invariant unchanged). The renderer (and the pyqtgraph import, about
  0.15 s) is only created when the first plot is drawn.
- **Hidden tabs do no work.** The dock follows `QDockWidget.visibilityChanged`. Qt 6
  keeps the widgets of a tab that is not current `isVisible()`, so the old
  `isVisible()` check did nothing. The same bug in the Columns dock was fixed on main
  (7c30904).
- **Without pyqtgraph** (no `plots` extra) the dock still edits plots and copies their
  code, and it says which extra to install.

### What belongs where

- **cutepandas** (dataframe-in-Qt, Qt-free `frames` layer): `reduce.py` is generic (numpy
  in, small arrays out), and so is a `FrameSource.plot_values(column)` next to
  `value_range` / `describe`. A `FramePlotWidget` bound to a `DataFrameHolder` (like the
  viewer and models) would let any cutepandas user plot a column with the same reduction.
  Candidates once the API settles: move `reduce` + `plot_values` to `cutepandas.frames`,
  and maybe the pyqtgraph renderer as an optional `cutepandas[plots]` widget.
- **prettyqt**: nothing needed. Its `charts/` wrappers are QtCharts (deprecated, GPL); a
  pyqtgraph wrapper does not belong in a generic Qt wrapper library.
- **datacook**: records, kinds, codegen integration, the dock, project / recipe
  persistence.

### Next steps (not in the prototype)

1. Persist plots: `plots: [{node, plot, params, name}]` in the project file, undoable
   add / edit / remove commands, plots in the exported script (after their node's block).
   The engine already has `PlotRecord.to_json` / `from_json` and `plot_script`.
2. Several plots: a plot list per node (tabs in the dock, or one dock per plot), plus
   "plot this column" from the Columns dock context menu.
3. More kinds, from the old app (`docs/feature-inventory.md`): box plot (quartiles in the
   engine → a new `BoxLayer`), scatter matrix (small multiples of density grids),
   correlation heatmap (`DensityLayer`-like image with labels), regression line, cluster
   colouring.
4. Colour by a category column (scatter: one layer per category up to N, then "other").
5. Theme: pyqtgraph colours follow the Qt palette (light / dark); date axis labels use the
   system locale, not the app language.

## Reproducing

```bash
uv venv -p 3.15 ~/vizbench && VIRTUAL_ENV=~/vizbench uv pip install \
    "pyside6==6.12.1" numpy pandas pyarrow pyqtgraph matplotlib vispy fastplotlib
QT_QPA_PLATFORM=offscreen ~/vizbench/bin/python tools/bench_plots.py run --out results.json
~/vizbench/bin/python tools/bench_plots.py table results.json
~/vizbench/bin/python tools/bench_plots.py aggregate
~/vizbench/bin/python tools/bench_plots.py imports
```
