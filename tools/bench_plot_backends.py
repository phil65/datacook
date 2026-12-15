"""Plot dock renderers on large data: pyqtgraph (reduced) vs fastplotlib (every row, GPU).

    QT_QPA_PLATFORM=offscreen uv run python tools/bench_plot_backends.py [--rows 1000000 10000000]

Software rendering (Mesa's lavapipe, as on a machine without a GPU or the CI runner):
`PYGFX_WGPU_ADAPTER_NAME=llvmpipe ... --backends fastplotlib` (restricting the Vulkan
drivers is not enough: wgpu then takes the GPU through OpenGL).

One subprocess per case (backend x kind x rows), so the resident memory a case adds is its
own. Per case, the way the Plot dock does it:

- *prepare*: `PlotKind.prepare` for the view (pyqtgraph: reduced to the pixels;
  fastplotlib: `View.raw_points` = every row, no reduction),
- *first frame*: `show_data` + render + grab (fastplotlib: after `probe_gpu`, which runs
  off the GUI thread in the app; its time is listed separately),
- *zoom step*: one pan / zoom to a random 10 % window, rendered. pyqtgraph re-prepares
  for the new range (what the dock does after its 80 ms debounce, not counted here),
  fastplotlib only moves the camera. Median of 20 steps,
- *+RSS*: resident memory after the first frame minus before the frame was made.

Data: a random walk over a sorted x (line) and correlated normal x / y (scatter), as
`double[pyarrow]` columns of a pandas frame like the app's.
"""

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time


def _rss_mb() -> float:
    with pathlib.Path("/proc/self/status").open(encoding="ascii") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def run_case(backend: str, kind_id: str, rows: int) -> dict[str, float]:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from prettyqt.qt import QtWidgets

    app = QtWidgets.QApplication([])
    import numpy as np
    import pandas as pd

    from datacook.app.widgets import plotbackends
    from datacook.engine.plots import PlotSource, View, default_plots

    rng = np.random.default_rng(0)
    x = rng.standard_normal(rows)
    frame = pd.DataFrame({
        "t": np.arange(rows, dtype=np.float64),
        "v": np.cumsum(rng.standard_normal(rows)),
        "x": x,
        "y": 0.6 * x + 0.8 * rng.standard_normal(rows),
    }).astype("double[pyarrow]")
    result: dict[str, float] = {}
    if backend == "fastplotlib":
        t = time.perf_counter()
        plotbackends.probe_gpu()
        result["probe_ms"] = (time.perf_counter() - t) * 1000
    source = PlotSource(frame)
    kind = default_plots()[kind_id]
    params = kind.Params(x="t", y=["v"]) if kind_id == "line" else kind.Params(x="x", y="y")
    rss0 = _rss_mb()
    canvas = plotbackends.BACKENDS[backend].canvas_class()()
    canvas.resize(1200, 700)
    canvas.show()
    app.processEvents()
    raw = rows if backend == "fastplotlib" else 0
    t0 = time.perf_counter()
    size = canvas.view(ranges=False)
    data = kind.prepare(params, source, View(size.width, size.height, raw_points=raw))
    t1 = time.perf_counter()
    canvas.show_data(data, fit=True)
    if backend == "fastplotlib":
        canvas.canvas.force_draw()  # one frame (`grab_image` renders the settle frames too)
        canvas.grab()
    else:
        canvas.grab_image()
    t2 = time.perf_counter()
    result |= {
        "prepare_ms": (t1 - t0) * 1000,
        "first_frame_ms": (t2 - t0) * 1000,
        "points": data.points,
        "rss_mb": _rss_mb() - rss0,
    }
    (x0, x1), (y0, y1) = data.x_bounds, data.y_bounds
    steps = []
    for _ in range(20):
        a = rng.uniform(x0, x1 - (x1 - x0) / 10)
        xr, yr = (a, a + (x1 - x0) / 10), (y0, y1)
        if kind_id == "scatter":
            b = rng.uniform(y0, y1 - (y1 - y0) / 10)
            yr = (b, b + (y1 - y0) / 10)
        t = time.perf_counter()
        if backend == "fastplotlib":
            canvas.set_ranges(xr, yr)
            canvas.canvas.force_draw()
        else:
            view = View(size.width, size.height, xr, yr)
            zoomed = kind.prepare(params, source, view)
            canvas.show_data(zoomed, fit=False)
            canvas.view_box.setRange(xRange=xr, yRange=yr, padding=0)
            canvas.grab()
        steps.append((time.perf_counter() - t) * 1000)
    result["zoom_ms"] = statistics.median(steps)
    canvas.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, nargs="+", default=[1_000_000, 10_000_000])
    parser.add_argument("--case", nargs=3, metavar=("BACKEND", "KIND", "ROWS"))
    parser.add_argument("--backends", nargs="+", default=["pyqtgraph", "fastplotlib"])
    args = parser.parse_args()
    if args.case:
        backend, kind_id, rows = args.case
        print(json.dumps(run_case(backend, kind_id, int(rows))))
        return
    print("| backend | kind | rows | points drawn | prepare | first frame | zoom step | +RSS |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for rows in args.rows:
        for kind_id in ("line", "scatter"):
            for backend in args.backends:
                cmd = [sys.executable, __file__, "--case", backend, kind_id, str(rows)]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                if proc.returncode:
                    print(f"| {backend} | {kind_id} | {rows:,} | failed: {proc.stderr[-200:]!r} |")
                    continue
                r = json.loads(proc.stdout.strip().splitlines()[-1])
                probe = f" (+ probe {r['probe_ms']:,.0f})" if "probe_ms" in r else ""
                print(
                    f"| {backend} | {kind_id} | {rows:,} | {r['points']:,} "
                    f"| {r['prepare_ms']:,.0f} ms | {r['first_frame_ms']:,.0f} ms{probe} "
                    f"| {r['zoom_ms']:,.0f} ms | {r['rss_mb']:,.0f} MB |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
