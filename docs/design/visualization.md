# Visualization: backends, measurements, design

Status: research note and prototype (WP5.1 "plots"), 2026-12-11. Prototype: branch
`autorun/visualization` (engine `datacook.engine.plots`, dock `datacook.app.docks.plots`).
Round 2 (branch `autorun/visualization-2`): saved plots (project files, exported script),
colour by category, box plot, heatmap; the kinds table below. Round 3 (2026-12-15, branch
`feat/fastplotlib-backend`): fastplotlib as a second, switchable renderer of the Plot dock
([GPU renderer](#gpu-renderer-fastplotlib)).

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
- **A GPU renderer next to it** (round 3): fastplotlib (wgpu) in the same dock, chosen in a
  "Renderer" combo, optional extra `gpuplots`. It gets *every row* of a line or scatter up
  to `AppSettings.gpu_plot_points` (10M), so zooming shows the real points at once and
  needs no new reduction. All six kinds draw in both renderers. The agent images and
  standalone binaries keep pyqtgraph / matplotlib.
- **Plots are records with code**, like steps: a `PlotRecord` (kind id + frozen pydantic
  params with the usual column hints) on a node; `prepare()` (engine, Qt-free, view pool)
  gives `PlotData`; `to_code()` gives pandas / matplotlib code, so "Copy code" produces a
  runnable script (the steps + the plot). Kinds come from the entry point group
  `datacook.plots`.

![The prototype Plot dock on 2M rows: line (min / max per pixel), scatter (density),
histogram, bar](img/plot-dock.png)

## Plot kinds

What each kind computes in the engine and what its generated code calls. Timings: `prepare`
on a 10M-row arrow frame (`tools/bench_plots.py kinds`: timestamp, two float columns, a
30-value Zipf-like category column `g`, a 12-value one `h`), view 1200 × 700 px. *Cold* is
the first plot of these columns (column conversion, group codes), *warm* a re-prepare on
the memoized columns (another parameter, Fit), *zoomed* a pan / zoom re-prepare. Peak is
the peak of the cold prepare's allocations (tracemalloc; numpy reports to it). Load
average about 3 on 16 threads, ±30 %.

| kind | engine (reduction) | generated code | cold | warm | zoomed | peak |
|---|---|---|---:|---:|---:|---:|
| line | min / max per pixel column (sorted x), else every k-th row | `df.plot.line(x=, y=[...])` | 42 ms | 6 ms | 0.3 ms | 153 MB ¹ |
| line, colour by `g` (8 groups) | per group min / max; zoom gathers only the group rows in view | loop: `df[df[g].isin([name])].plot.line(color=f"C{i}")` | 540 ms | 106 ms | 6 ms | 191 MB |
| scatter (density) | markers up to 20k points, else points per pixel (`bincount`) | `df.plot.scatter(x=, y=, s=2)` | 167 ms | 130 ms | 72 ms | 23 MB |
| scatter, colour by `g` | markers per group, else points per pixel and group, one RGBA image | loop like line, rest grey (`"0.6"`) | 632 ms | 298 ms | 139 ms | 216 MB |
| histogram | `np.histogram` over the finite range | `df[c].plot.hist(bins=)` | 99 ms | 82 ms | – | 10 MB |
| bar | `value_counts` / `groupby().agg()`, top N | the same pandas calls + `.plot.bar()` | 138 ms | 140 ms | – | 0 MB |
| box, one box | quartiles from a 2M sample (exact up to 2M values), whiskers and outliers from all values | `ax.boxplot([df[c].dropna()])` | 132 ms | 126 ms | – | 111 MB |
| box by `g` (10 boxes) | the same per group (rows from the memoized group codes) | `ax.boxplot([df.loc[df[g].isin([n]), c].dropna() for n in top])` | 692 ms | 269 ms | – | 163 MB |
| heatmap `g` × `h`, rows | cells from both axes' group codes, `bincount` | `groupby([y, x]).size().unstack()` + `ax.imshow` | 596 ms | 99 ms | – | 210 MB |
| heatmap `g` × `h`, mean(w) | the same, `Series.groupby(cell id).mean()` | `groupby([y, x])[v].mean().unstack()` + `ax.imshow` | 736 ms | 191 ms | – | 234 MB |

¹ Mostly the timestamp column as float64 seconds (80 MB) and its temporaries; numeric
arrow columns without nulls are not copied.

- **Cold costs are the group codes.** `value_counts` + arrow `index_in` on a 10M-row string
  column take about 400 ms; they are memoized in `PlotSource` (`groups`, `group_rows`), so
  another aggregation, more / fewer boxes of the same column or a zoom does not pay
  them again. The heatmap was 6.5 s with the generated code's string-key
  `groupby([y, x])`; computing cells from the codes and grouping by an integer cell id
  gives the same table (tested) in 0.2 to 0.7 s.
- **Colour by category** (`color`, `groups` ≤ 10 = matplotlib's tab10 cycle): the most
  frequent values (`value_counts()`, as in the code) get a colour each; other values and
  nulls are "other" (grey markers; no line, since a line through rows of unrelated groups
  means nothing). Lines with sorted x cut each group's row numbers to the view's row slice
  (`searchsorted` on the ascending row numbers), so zooming costs what the view shows (6 ms).
  Long data sorted by group, then time, has unsorted x overall but sorted x per group; it
  still gets min / max buckets. A big coloured scatter is `reduce.group_density`: one
  `bincount` over group × cell per 2M-row chunk (about 1.6× a plain density), drawn as
  one RGBA image whose cells mix the groups' colours, more opaque with more points.
- **Box plot** statistics follow matplotlib's `boxplot` (whis = 1.5; tested against its
  rules): exact quartiles up to `reduce.EXACT_QUANTILES` = 2M values per box, else from a
  seeded random sample of 2M (rank error about 0.03 % of the values, 1 sigma; the status
  line says so). Whiskers and outlier counts always use all values (`np.min(where=)`, no
  copies); at most 1000 outliers per box are drawn, the most extreme ones (status line).
- **Heatmap** is a pivot of two category columns (top N values per axis), counts or an
  aggregate of a value column, with label ticks and a colour bar; axes sorted like
  `groupby` sorts keys. Two continuous columns are the scatter's density; binned numeric
  axes are not done (below).

Screenshots (offscreen grabs of the dock, synthetic sensor data):

![Line coloured by sensor: 7 sensors, 5 groups drawn, min / max per pixel](img/plot-line-colour.png)

![The same zoomed to two weeks: each group's rows in view, unreduced](img/plot-line-colour-zoom.png)

![Scatter of 2M points coloured by sensor: points per pixel and group](img/plot-scatter-colour.png)

![Box plot of temperature per sensor, 2M rows](img/plot-box.png)

![Heatmap: mean temperature per weekday and hour, 2M rows](img/plot-heatmap.png)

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
- **Saved plots** are node metadata like name and comment: `Node.plots` (plot records),
  set with `Session.update(node, plots=...)` (event CHANGED, nothing invalidated). The
  project file stores them per node (`"plots": [{"plot": ..., "params": ...}]`, left out
  when empty). The exported script (File > Export script, the script writer's "Include
  plots") puts each plot's code right after its step's block, where the step's variable
  holds that step's frame even when later steps reuse the variable, and ends with
  `plt.show()`; importing such a script skips the plot blocks. In the app the edits are
  undoable (`CommandController.add_plot / edit_plot / remove_plot`, consecutive edits of
  one plot merge), and undoing a deleted step brings its plots back. The dock lists the
  current node's plots; selecting a node with plots shows its first one; a shown saved
  plot takes the form's edits, and "follow selected column" only drives the unsaved plot
  (clicking through columns must not edit a saved plot).
- **Plots as images for agents** (MCP `render_plot`): `prepare` for a view of the image's
  size, then a renderer of `PlotData`: in the app the dock's `PlotView` off screen
  (`plotview.render_png`, GUI thread), headless matplotlib (`engine/plots/image.py`, Agg +
  `Figure`, no `pyplot` state; matplotlib is in the `plots` extra, which also makes the
  generated plot code runnable). Not the generated code on the whole frame: drawing the
  reduced data costs what the pixels cost (a 10M-row scatter is a density image), and the
  agent sees what the user sees in the dock. Palette: `plots.COLORS` / `MUTED`, shared.

## GPU renderer (fastplotlib)

Round 3: fastplotlib 0.7.0 (pygfx 0.17, wgpu-py 0.33 = wgpu-native: Vulkan / Metal / DX12,
rendercanvas 3.1 for Qt) as a second renderer of the Plot dock, side by side with
pyqtgraph. Python 3.15: every wheel of the stack is pure Python or abi3 (uharfbuzz,
freetype-py, wgpu-native bundled), nothing blocks 3.15. On 3.16 cffi has no wheel yet and
fails to build (already the case on main, through other dependencies).

```
app/widgets/plotbackends.py   PlotCanvas (protocol: data, view(), show_data(), fit(),
                              clear(), grab_image(), LAYERS, view_changed), BACKENDS,
                              probe_gpu() (adapter + device + warm-up, any thread)
app/widgets/plotview.py       PlotView: pyqtgraph (unchanged drawing, + palette changes)
app/widgets/gpuplotview.py    GpuPlotView: fastplotlib Figure on a rendercanvas QRenderWidget
engine View.raw_points        "the renderer draws up to N points itself": line / scatter hand
                              over every row (PlotData.exact), no reduction, no copy
```

- **Every layer type draws** (`GpuPlotView.LAYERS` = all seven). fastplotlib 0.7 has no bar
  or box graphic: bars, histogram bins and boxes are rectangles in one flat `MeshGraphic`,
  outlines / medians / whiskers one `LineGraphic` of NaN-separated segments, outliers a
  `ScatterGraphic`. Densities and the heatmap are RGBA `ImageGraphic`s (viridis, empty
  cells transparent), scaled onto the data ranges. Category labels are explicit ruler
  ticks; a time axis is a tick formatter (UTC: the naive timestamps as they are). Legend
  and colour bar are small Qt widgets over / next to the canvas. A layer type it did not
  know would go to pyqtgraph with a note (`plotbackends.can_draw`); none does today.
- **float32 on the GPU.** Positions are float32: epoch seconds (1.7e9) would be rounded to
  about two minutes. The view draws relative to an origin (the lower data bound) and the
  rulers add it back (`Axes.offset`). Building the (n, 3) float32 array is the one copy
  (12 bytes per point, with the subtraction in float64 inside the ufunc); the y values come
  zero-copy from the arrow column (`PlotSource`), as before. fastplotlib copies every array
  it is given; `gpugraphics.vertices` hands it ours as a ready `pygfx.Buffer` instead.
- **Off the GUI thread** ([#97](https://github.com/phil65/datacook/issues/97)). The arrays
  (positions, rectangle meshes, outlines, RGBA images) and the origin come from
  `gpuarrays.build(PlotData)`, which the prepare job runs on the view pool when the GPU
  draws; the origin depends on the data only (`x_bounds` is the full range also for a
  zoomed re-prepare), the camera (fit, or the kept ranges moved by the origin change) stays
  on the GUI thread. The GUI thread creates the graphics and uploads the buffers at the
  next draw.
- **Full resolution.** `View.raw_points` (the dock: `AppSettings.gpu_plot_points` for the
  GPU, 0 for pyqtgraph): a line with `rows x columns <= raw_points`, or a scatter with
  `rows <= raw_points`, hands over every row (`PlotData.exact`, status "every row, drawn by
  the GPU"); the dock then skips the re-prepare on zoom. Above it the GPU gets the same
  reduced data as pyqtgraph, and a zoomed scatter shows markers up to `raw_points` points
  in view instead of `max_points`.
- **Loading.** Nothing of the GPU stack is imported until the user picks the renderer:
  `rendercanvas.qt` moves the app to XWayland when imported before the `QApplication`
  exists (Wayland, no `QT_QPA_PLATFORM`), and the import takes about 2 s. `probe_gpu()` runs
  on the view pool: imports wgpu + pygfx, enumerates adapters, creates pygfx's shared device,
  then (the `QApplication` exists by then) imports fastplotlib and draws every graphic kind
  of the view once on rendercanvas' offscreen canvas (`gpugraphics.warm_up`, built with the
  same functions as the view). That warm-up matters: the first frame of a process costs
  about 2 s, three quarters of it cffi parsing wgpu-native's C struct declarations on their
  first use (pycparser); and every shader variant compiles the first time it is drawn
  (5-40 ms each: jinja2 templating + the driver). The variant depends on the material
  options and on the scene's lights, so an earlier warm-up with plain pygfx objects missed
  all of them (0.2 s on the first GPU histogram). fastplotlib 0.7 also adds a light pair
  with every mesh and never removes it, which recompiled every shader of the plot with each
  histogram / bar / box plot: the figure gets its one pair from the start and
  `gpugraphics.add` drops the extra ones. After the probe no plot kind compiles a shader on
  the GUI thread (`test_the_warm_up_compiles_the_shaders_of_the_view`). Meanwhile the dock
  says "Loading GPU plots…".
- **Adapter.** The combo item's tooltip names it ("AMD Radeon 780M Graphics (RADV PHOENIX)
  (Vulkan)"); a CPU adapter (lavapipe / llvmpipe, WARP) is labelled "software rendering".
  No adapter, or a stack that fails to load: the item is disabled with the reason, pyqtgraph
  draws, the status line says why, the setting stays (the next start tries again). A plot
  the GPU renderer fails to draw goes to pyqtgraph (re-prepared, never every row), the next
  plot tries the GPU again.
- **Theme.** GPU text does not see the Qt palette: background, rulers, grid and legend are
  set from it, also on a palette change (pyqtgraph now follows palette changes too).
- **Rulers.** fastplotlib places its rulers from the size of their labels, known only after
  a frame was drawn; the view draws settle frames after new data and fits again while the
  measured margins change (else long category labels end up over a heatmap). fastplotlib
  draws both rulers across the whole viewport, crossing at the margins (negative ticks
  below the x ruler); the view starts them at their crossing, like a plot frame.
- **Drawing on request only.** fastplotlib's draw function asks for the next frame at its
  end, so a figure re-renders (and is read back) continuously, also idle or hidden: about
  18 frames a second here, each a full upload-free render of up to 10M points plus the
  read-back. The view sets its own draw function (`_render(draw=False)`): frames come from
  Qt paint / resize, `request_draw` (new data, settle frames) and the controllers' pan /
  zoom; idle: 0 frames.
- **Presenting.** rendercanvas' Qt widget renders off screen and paints the read-back image
  (`"bitmap"` present, its default on Qt): it composes like any widget in docks and tabs,
  and `grab()` works (screenshots, `grab_image`).

![The same plots of the demo project in both renderers (`tools/ui_inspect.py --scenario
plots-backends`): line over time, scatter coloured by category, histogram, bar, box plot,
heatmap](img/plot-backends.png)

### Measurements

`tools/bench_plot_backends.py` (one subprocess per case; Radeon 780M iGPU, RADV / Vulkan,
offscreen Qt; load average 7 to 13 from other work, ±30 %). *prepare*: the kind's prepare
for a 1200 × 700 view (pyqtgraph: reduced; fastplotlib: every row). *first frame*: prepare +
`show_data` + one rendered frame, after the probe (which runs off the GUI thread in the
app; its time in brackets). *zoom step*: median of 20 random 10 % windows, rendered
(pyqtgraph: the dock's re-prepare for the window + redraw; fastplotlib: the camera only).
*+RSS*: resident memory the plot added (process RSS; GPU memory on this iGPU is not in it).

| renderer | kind | rows | points drawn | prepare | first frame | zoom step | +RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| pyqtgraph | line | 1M | 4,652 (min / max) | 10 ms | 26 ms | 11 ms | 45 MB |
| fastplotlib | line | 1M | 1,000,000 | 8 ms | 217 ms (probe 2.4 s) | 19 ms | 49 MB |
| pyqtgraph | scatter | 1M | 788,514 cells | 53 ms | 106 ms | 24 ms | 70 MB |
| fastplotlib | scatter | 1M | 1,000,000 | 11 ms | 264 ms (probe 2.4 s) | 20 ms | 49 MB |
| pyqtgraph | line | 10M | 4,652 (min / max) | 280 ms | 325 ms | 33 ms | 43 MB |
| fastplotlib | line | 10M | 10,000,000 | 57 ms | 688 ms (probe 2.6 s) | 85 ms | 152 MB |
| pyqtgraph | scatter | 10M | 788,514 cells | 1,311 ms | 1,460 ms | 423 ms | 60 MB |
| fastplotlib | scatter | 10M | 10,000,000 | 44 ms | 1,674 ms (probe 4.0 s) | 74 ms | 152 MB |

Software rendering (Mesa's lavapipe, `PYGFX_WGPU_ADAPTER_NAME=llvmpipe`, what a machine
without a GPU or the Linux CI runner gets): unusable for full resolution at these sizes,
hence `plotbackends.SOFTWARE_RAW_POINTS` = 200k on a CPU adapter (reduced data draws fine).

| renderer | kind | rows | first frame | zoom step | +RSS |
|---|---|---:|---:|---:|---:|
| fastplotlib, lavapipe | line | 1M | 2,854 ms | 390 ms | 930 MB |
| fastplotlib, lavapipe | scatter | 1M | 1,332 ms | 201 ms | 189 MB |
| fastplotlib, lavapipe | line | 10M | 32,356 ms | 6,814 ms | 2,715 MB |
| fastplotlib, lavapipe | scatter | 10M | 8,440 ms | 2,003 ms | 625 MB |

In the app with the large demo (`tools/demo_data.py <dir> --large`: 10M sensor rows,
Parquet, saved plots; the measuring script drives `MainWindow` off screen; "load + plot"
includes reading the Parquet file and, for fastplotlib, the GPU probe at first use; RSS of
the whole process):

| step | pyqtgraph | fastplotlib |
|---|---:|---:|
| select "Readings": load 10M rows + saved line | 1.5 s, 5,200 points | 5.2 to 7.4 s (probe ~3 s), every row |
| histogram, 10M | 0.6 s | 0.9 s |
| heatmap mean per sensor × weekday, 10M | 2.4 s | 3.6 to 4.7 s |
| back to the line (time column converted again) | 0.4 s | 1.3 s ¹ |
| "2M sample": scatter coloured by sensor | 0.8 s, density image | 1.0 s, 2M markers |
| process RSS after the line | 807 MB | 1,034 MB |

¹ The time column conversion both pay, then 0.22 s to build and upload 10M positions and
0.17 s per frame (the first frame plus one settle frame for the ruler labels). Histogram /
heatmap times are the engine's (the same work for both renderers; the differences are
noise from the machine's load, average 7 to 13).

What the numbers say:

- **Lines: the reduction stays the faster path**, the GPU the more exact one. min / max per
  pixel draws the same picture at that zoom, and a pyqtgraph zoom step (re-prepare + draw)
  is 11 to 33 ms plus the dock's 80 ms debounce. The GPU draws every row at 20 ms (1M) to
  85 ms (10M) per frame: smooth up to a few million rows, about 12 frames a second at 10M on
  this iGPU, and no wait for the detail after a zoom.
- **Scatters are where the GPU wins.** A big scatter in pyqtgraph is a density image
  (points per pixel), re-binned on every zoom (0.4 s at 10M), and real markers only appear
  below `max_points` in view. The GPU draws 10M markers at 74 ms per frame and keeps them
  while panning.
- **Memory**: 12 bytes per point in the process (the float32 positions) plus the same on the
  GPU; 10M points: about 150 MB more than the reduced path. That, and frame times around
  80 ms at 10M, set the default limit `gpu_plot_points` = 10M.
- **First use costs 2.5 to 4 s** (probe, off the GUI thread), each later first frame 0.2 to
  0.7 s for 1M to 10M points (upload). pyqtgraph has no such start-up cost.

### fastplotlib gaps (0.7.0)

No bar / box / area graphic (meshes here), no legend or colour bar widget (Qt here), no
date axis (a formatter on uniform ticks: tick positions are not on day / month
boundaries), rulers that need a drawn frame before they know their label size (settle
frames) and run across the whole viewport (clipped here), a draw function that renders
continuously (replaced here), a subplot laid out with a
negative size in a canvas under about 40 px (wgpu rejects every frame; minimum canvas size
here), no zero-size buffers (empty lines / scatters are skipped here), the subplot title row takes 24 px even when empty, `Figure.add_animations` warns
for bound methods without a parameter, `Figure.export` needs imageio (not a dependency;
`grab()` here), pygfx pinned to 0.17 (0.18 is current), `Figure.show()` flips the y axis
when an image is present at that moment (not used here: the figure is shown empty).
Hover readout and image export: neither renderer has them in the dock today.

### What belongs where

- **prettyqt.dataframes** (ex cutepandas) (dataframe-in-Qt, Qt-free `frames` layer): `reduce.py` is generic (numpy
  in, small arrays out), and so is a `FrameSource.plot_values(column)` next to
  `value_range` / `describe`. A `FramePlotWidget` bound to a `DataFrameHolder` (like the
  viewer and models) would let any prettyqt.dataframes user plot a column with the same reduction.
  Candidates once the API settles: move `reduce` + `plot_values` to `prettyqt.dataframes.frames`,
  and maybe the pyqtgraph renderer as an optional `prettyqt[dataframes]` plot widget.
- **prettyqt**: nothing needed. Its `charts/` wrappers are QtCharts (deprecated, GPL); a
  pyqtgraph wrapper does not belong in a generic Qt wrapper library.
- **datacook**: records, kinds, codegen integration, the dock, project / recipe
  persistence.

### Next steps

Done in round 2: saved plots (project, exported script, undo), several plots per node
(the saved list), colour by category, box plot, heatmap.

1. "Plot this column" from the Columns dock context menu; a plot badge in the node tree.
2. More kinds: scatter matrix (small multiples of density grids over up to ~5 columns,
   sampled), correlation heatmap (a `MatrixLayer` of `df.corr()`), regression line.
3. Heatmap with binned numeric axes (the density binning per axis; the generated code
   then needs the same bin edges, e.g. `np.histogram2d` with explicit edges).
4. Recipes do not carry plots yet, and importing an exported script drops its plots
   (skipped, not read back into `Node.plots`).
5. Theme: pyqtgraph colours follow the Qt palette (light / dark); date axis labels use the
   system locale, not the app language; the "other" group label is not translated (it is
   also the label in the generated code).

## Reproducing

```bash
uv venv -p 3.15 ~/vizbench && VIRTUAL_ENV=~/vizbench uv pip install \
    "pyside6==6.12.1" numpy pandas pyarrow pyqtgraph matplotlib vispy fastplotlib
QT_QPA_PLATFORM=offscreen ~/vizbench/bin/python tools/bench_plots.py run --out results.json
~/vizbench/bin/python tools/bench_plots.py table results.json
~/vizbench/bin/python tools/bench_plots.py aggregate
~/vizbench/bin/python tools/bench_plots.py imports
```
