"""Plot backend benchmark (research for `docs/design/visualization.md`).

Measures, per backend, plot kind and point count: building the plot (handing the data to
the widget), the first render, a data update (new y values, same size) and a pan / zoom
(x range set to the middle 10 %), each followed by a forced render, plus the resident
memory the backend adds. Every case runs in its own subprocess (timeout per case), so a
backend that hangs or eats memory does not spoil the others.

The extra plotting libraries are not datacook dependencies; run it in a throwaway env:

    uv venv -p 3.15 /tmp/vizbench && VIRTUAL_ENV=/tmp/vizbench uv pip install \
        "pyside6==6.12.1" numpy pandas pyarrow pyqtgraph matplotlib vispy fastplotlib
    QT_QPA_PLATFORM=offscreen /tmp/vizbench/bin/python tools/bench_plots.py run \
        --out results.json && python tools/bench_plots.py table results.json

Rendering is forced the way each toolkit allows it offscreen: `QWidget.grab()` (QtCharts,
pyqtgraph), `FigureCanvas.draw()` + `grab()` (matplotlib), `QQuickWidget.grabFramebuffer()`
(QtGraphs), `SceneCanvas.render()` (vispy), `canvas.draw()` (fastplotlib, wgpu offscreen).
With `QT_QPA_PLATFORM=offscreen` Qt still gets a hardware OpenGL context (EGL), so the GPU
paths (QtGraphs, QtCharts OpenGL series, vispy) run on the GPU here.

Subcommands: `run` (the matrix), `case <backend> <kind> <n>` (one case, JSON on stdout),
`aggregate` (engine-side data preparation timings), `kinds` (datacook's plot kinds:
`prepare` on a 10M-row frame, cold / warm / zoomed, with peak memory; runs in the project
env: `uv run python tools/bench_plots.py kinds`), `imports` (import time per backend),
`table <results.json>` (markdown).
"""

import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np


W, H = 1200, 700
BINS = 100
BACKENDS = (
    "qtgraphs",
    "qtcharts",
    "qtcharts-gl",
    "pyqtgraph",
    "pyqtgraph-ds",
    "matplotlib",
    "vispy",
    "fastplotlib",
)
KINDS = ("line", "scatter", "hist")
SIZES = (10_000, 100_000, 1_000_000, 10_000_000)


def rss_mb() -> float:
    with open("/proc/self/statm") as f:  # noqa: PTH123
        pages = int(f.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def make_data(kind: str, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if kind == "line":
        return np.arange(n, dtype=np.float64), np.cumsum(rng.standard_normal(n))
    if kind == "scatter":
        x = rng.standard_normal(n)
        return x, 0.5 * x + rng.standard_normal(n)
    # hist: the engine bins the values, the backend draws BINS bars
    values = rng.standard_normal(n)
    counts, edges = np.histogram(values, bins=BINS)
    return edges, counts.astype(np.float64)


# --- backends ------------------------------------------------------------------------------
class Backend:
    """build(kind, x, y) -> render() -> update(y2) -> pan(x0, x1)."""

    def __init__(self, qapp: Any) -> None:
        self.qapp = qapp

    def build(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def render(self) -> None:
        raise NotImplementedError

    def update(self, y: np.ndarray) -> None:
        raise NotImplementedError

    def pan(self, x0: float, x1: float) -> None:
        raise NotImplementedError

    def snapshot(self, path: Path) -> None:
        """Save what the last render produced (to check that it drew the data)."""
        self.widget.grab().save(str(path))


class PyQtGraph(Backend):
    def __init__(self, qapp: Any, *, downsample: bool = False) -> None:
        super().__init__(qapp)
        import pyqtgraph as pg

        pg.setConfigOptions(antialias=False)
        self.pg = pg
        self.widget = pg.PlotWidget(background="w")
        self.widget.resize(W, H)
        self.widget.show()
        if downsample:
            self.widget.setDownsampling(auto=True, mode="peak")
            self.widget.setClipToView(True)

    def build(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        pg = self.pg
        self.kind, self.x = kind, x
        if kind == "line":
            self.item = self.widget.plot(x, y, pen=pg.mkPen("b", width=1))
        elif kind == "scatter":
            self.item = self.widget.plot(
                x, y, pen=None, symbol="o", symbolSize=3, symbolPen=None, symbolBrush="b"
            )
        else:
            self.item = pg.BarGraphItem(x0=x[:-1], x1=x[1:], height=y, brush="b")
            self.widget.addItem(self.item)

    def render(self) -> None:
        self.qapp.processEvents()
        self.widget.grab()

    def update(self, y: np.ndarray) -> None:
        if self.kind == "hist":
            self.item.setOpts(height=y)
        else:
            self.item.setData(self.x, y)
        self.render()

    def pan(self, x0: float, x1: float) -> None:
        self.widget.setXRange(x0, x1, padding=0)
        self.render()


class Matplotlib(Backend):
    def __init__(self, qapp: Any) -> None:
        super().__init__(qapp)
        import matplotlib as mpl

        mpl.use("QtAgg")
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(W / 100, H / 100), dpi=100)
        self.ax = self.fig.add_subplot()
        self.canvas = self.widget = FigureCanvasQTAgg(self.fig)
        self.canvas.resize(W, H)
        self.canvas.show()

    def build(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        self.kind, self.x = kind, x
        if kind == "line":
            (self.art,) = self.ax.plot(x, y, lw=0.8)
        elif kind == "scatter":
            # plot() with markers: the fast path (ax.scatter is far slower for many points)
            (self.art,) = self.ax.plot(x, y, ls="none", marker=".", ms=1)
        else:
            self.art = self.ax.stairs(y, x, fill=True)

    def render(self) -> None:
        self.canvas.draw()
        self.canvas.grab()

    def update(self, y: np.ndarray) -> None:
        if self.kind == "hist":
            self.art.set_data(values=y)
        else:
            self.art.set_ydata(y)
        self.ax.relim()
        self.ax.autoscale_view()
        self.render()

    def pan(self, x0: float, x1: float) -> None:
        self.ax.set_xlim(x0, x1)
        self.render()


class QtCharts(Backend):
    def __init__(self, qapp: Any, *, opengl: bool = False) -> None:
        super().__init__(qapp)
        from PySide6 import QtCharts as qc  # noqa: N813

        self.qc = qc
        self.opengl = opengl
        self.chart = qc.QChart()
        self.chart.legend().hide()
        self.view = self.widget = qc.QChartView(self.chart)
        self.view.resize(W, H)
        self.view.show()

    def build(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        qc = self.qc
        self.kind, self.x = kind, x
        self.ax, self.ay = qc.QValueAxis(), qc.QValueAxis()
        if kind == "hist":
            self.series = qc.QBarSeries()
            self.series.setBarWidth(1.0)
            self.set = qc.QBarSet("count")
            self.set.append(y.tolist())
            self.series.append(self.set)
            self.chart.addSeries(self.series)
            cats = qc.QBarCategoryAxis()
            cats.append([f"{v:.2f}" for v in x[:-1]])
            self.ax = cats
        else:
            self.series = qc.QLineSeries() if kind == "line" else qc.QScatterSeries()
            if kind == "scatter":
                self.series.setMarkerSize(3)
                self.series.setBorderColor(self.series.color())
            self.series.setUseOpenGL(self.opengl)
            self.series.appendNp(x, y)
            self.chart.addSeries(self.series)
            self.ax.setRange(float(x.min()), float(x.max()))
        self.ay.setRange(float(y.min()), float(y.max()))
        self.chart.addAxis(self.ax, self.qc_align("bottom"))
        self.chart.addAxis(self.ay, self.qc_align("left"))
        self.series.attachAxis(self.ax)
        self.series.attachAxis(self.ay)

    @staticmethod
    def qc_align(where: str) -> Any:
        from PySide6.QtCore import Qt

        return Qt.AlignmentFlag.AlignBottom if where == "bottom" else Qt.AlignmentFlag.AlignLeft

    def _gl_widget(self) -> Any:
        """The QOpenGLWidget QChartView adds for OpenGL series (`grab()` misses it)."""
        from PySide6.QtOpenGLWidgets import QOpenGLWidget

        return self.view.findChild(QOpenGLWidget)

    def render(self) -> None:
        self.qapp.processEvents()
        self.view.grab()
        if self.opengl and (gl := self._gl_widget()) is not None:
            gl.grabFramebuffer()

    def snapshot(self, path: Path) -> None:
        from PySide6 import QtGui

        image = self.view.grab().toImage()
        if self.opengl and (gl := self._gl_widget()) is not None:
            painter = QtGui.QPainter(image)
            painter.drawImage(gl.geometry().topLeft(), gl.grabFramebuffer())
            painter.end()
        image.save(str(path))

    def update(self, y: np.ndarray) -> None:
        if self.kind == "hist":
            for i, v in enumerate(y.tolist()):
                self.set.replace(i, v)
        else:
            self.series.replaceNp(self.x, y)
        self.ay.setRange(float(y.min()), float(y.max()))
        self.render()

    def pan(self, x0: float, x1: float) -> None:
        if self.kind == "hist":
            self.ay.setRange(0, float(self.set.at(BINS // 2)) / 2)
        else:
            self.ax.setRange(x0, x1)
        self.render()


QML = """
import QtQuick
import QtGraphs
GraphsView {
    objectName: "view"
    axisX: %(axis_x)s
    axisY: ValueAxis { objectName: "ay" }
    %(series)s
}
"""


class QtGraphs(Backend):
    def __init__(self, qapp: Any) -> None:
        super().__init__(qapp)
        from PySide6 import QtGraphs as qg, QtQuickWidgets  # noqa: N813

        self.qg = qg
        self.widget = QtQuickWidgets.QQuickWidget()
        self.widget.setResizeMode(QtQuickWidgets.QQuickWidget.ResizeMode.SizeRootObjectToView)
        self.widget.resize(W, H)
        self.widget.show()

    def build(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        from PySide6 import QtCore

        qg = self.qg
        self.kind, self.x = kind, x
        if kind == "hist":
            series = 'BarSeries { objectName: "s"; barWidth: 1.0; BarSet { objectName: "set" } }'
            axis_x = 'BarCategoryAxis { objectName: "ax" }'
        else:
            typ = "LineSeries" if kind == "line" else "ScatterSeries"
            series = f'{typ} {{ objectName: "s" }}'
            axis_x = 'ValueAxis { objectName: "ax" }'
        qml = QML % {"axis_x": axis_x, "series": series}
        self.widget.setSource(QtCore.QUrl())
        component_data = qml.encode()
        self.widget.engine().clearComponentCache()
        # setContent needs a component; load from data via a temp url
        path = Path(os.environ.get("TMPDIR", "/tmp")) / f"bench_qtgraphs_{os.getpid()}.qml"
        path.write_bytes(component_data)
        self.widget.setSource(QtCore.QUrl.fromLocalFile(str(path)))
        if self.widget.status() != self.widget.Status.Ready:
            msg = f"QML failed: {[e.toString() for e in self.widget.errors()]}"
            raise RuntimeError(msg)
        root = self.widget.rootObject()
        self.ax = root.findChild(QtCore.QObject, "ax")
        self.ay = root.findChild(QtCore.QObject, "ay")
        if kind == "hist":
            self.set = root.findChild(qg.QBarSet, "set")
            self.set.append(y.tolist())
            self.ax.setCategories([f"{v:.2f}" for v in x[:-1]])
        else:
            self.series = root.findChild(qg.QXYSeries, "s")
            self.series.appendNp(x, y)
            self.ax.setMin(float(x.min()))
            self.ax.setMax(float(x.max()))
        self.ay.setMin(float(min(0.0, y.min())))
        self.ay.setMax(float(y.max()))

    def render(self) -> None:
        self.qapp.processEvents()
        self.widget.grabFramebuffer()

    def snapshot(self, path: Path) -> None:
        self.widget.grabFramebuffer().save(str(path))

    def update(self, y: np.ndarray) -> None:
        if self.kind == "hist":
            self.set.setValues(y.tolist())
        else:
            self.series.replaceNp(self.x, y)
        self.ay.setMin(float(min(0.0, y.min())))
        self.ay.setMax(float(y.max()))
        self.render()

    def pan(self, x0: float, x1: float) -> None:
        if self.kind == "hist":
            self.ay.setMax(float(self.set.at(BINS // 2)) / 2)
        else:
            self.ax.setMin(x0)
            self.ax.setMax(x1)
        self.render()


class Vispy(Backend):
    def __init__(self, qapp: Any) -> None:
        super().__init__(qapp)
        import vispy
        from vispy import scene

        vispy.use(app="pyside6")
        self.scene = scene
        self.canvas = scene.SceneCanvas(size=(W, H), show=False, bgcolor="white")
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.PanZoomCamera()

    def build(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        scene = self.scene
        self.kind, self.x = kind, x
        if kind == "hist":
            self.visual = scene.Mesh(*self._bars(x, y), color="blue", parent=self.view.scene)
            self.view.camera.set_range(x=(x[0], x[-1]), y=(0, y.max()))
            return
        pos = np.column_stack([x, y]).astype(np.float32)
        if kind == "line":
            self.visual = scene.Line(pos=pos, color="blue", method="gl", parent=self.view.scene)
        else:
            self.visual = scene.Markers(parent=self.view.scene)
            self.visual.set_data(pos, size=3, edge_width=0, face_color="blue")
        self.view.camera.set_range(x=(x.min(), x.max()), y=(y.min(), y.max()))

    @staticmethod
    def _bars(edges: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(counts)
        verts = np.zeros((n * 4, 2), np.float32)
        verts[0::4] = np.column_stack([edges[:-1], np.zeros(n)])
        verts[1::4] = np.column_stack([edges[1:], np.zeros(n)])
        verts[2::4] = np.column_stack([edges[1:], counts])
        verts[3::4] = np.column_stack([edges[:-1], counts])
        base = np.arange(n)[:, None] * 4
        faces = np.concatenate([[*base, 0, 1, 2], [*base, 0, 2, 3]]).astype(np.uint32)
        return verts, faces

    def render(self) -> None:
        self.canvas.render()

    def snapshot(self, path: Path) -> None:
        from vispy.io import write_png

        write_png(str(path), self.canvas.render())

    def update(self, y: np.ndarray) -> None:
        if self.kind == "hist":
            verts, faces = self._bars(self.x, y)
            self.visual.set_data(vertices=verts, faces=faces, color="blue")
        elif self.kind == "line":
            self.visual.set_data(pos=np.column_stack([self.x, y]).astype(np.float32))
        else:
            pos = np.column_stack([self.x, y]).astype(np.float32)
            self.visual.set_data(pos, size=3, edge_width=0, face_color="blue")
        self.render()

    def pan(self, x0: float, x1: float) -> None:
        self.view.camera.set_range(x=(x0, x1))
        self.render()


class Fastplotlib(Backend):
    def __init__(self, qapp: Any) -> None:
        super().__init__(qapp)
        import fastplotlib as fpl

        self.fig = fpl.Figure(size=(W, H), canvas="offscreen")
        self.plot = self.fig[0, 0]

    def build(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        self.kind, self.x = kind, x
        if kind == "hist":
            raise NotImplementedError("no bar graphic")
        data = np.column_stack([x, y]).astype(np.float32)
        if kind == "line":
            self.graphic = self.plot.add_line(data, thickness=1, colors="blue")
        else:
            self.graphic = self.plot.add_scatter(data, sizes=3, colors="blue")
        self.fig.show()

    def render(self) -> None:
        self.fig.canvas.draw()

    def snapshot(self, path: Path) -> None:
        from PySide6 import QtGui

        img = np.ascontiguousarray(np.asarray(self.fig.canvas.draw())[..., :4])
        h, w = img.shape[:2]
        fmt = QtGui.QImage.Format.Format_RGBA8888
        QtGui.QImage(img.data, w, h, w * 4, fmt).save(str(path))

    def update(self, y: np.ndarray) -> None:
        self.graphic.data[:, 1] = y.astype(np.float32)
        self.render()

    def pan(self, x0: float, x1: float) -> None:
        cam = self.plot.camera
        cam.width = x1 - x0
        cam.local.x = (x0 + x1) / 2
        self.render()


def make_backend(name: str, qapp: Any) -> Backend:  # noqa: PLR0911
    match name:
        case "pyqtgraph":
            return PyQtGraph(qapp)
        case "pyqtgraph-ds":
            return PyQtGraph(qapp, downsample=True)
        case "matplotlib":
            return Matplotlib(qapp)
        case "qtcharts":
            return QtCharts(qapp)
        case "qtcharts-gl":
            return QtCharts(qapp, opengl=True)
        case "qtgraphs":
            return QtGraphs(qapp)
        case "vispy":
            return Vispy(qapp)
        case "fastplotlib":
            return Fastplotlib(qapp)
    msg = f"unknown backend {name!r}"
    raise ValueError(msg)


def run_case(backend: str, kind: str, n: int, save: Path | None = None) -> dict[str, Any]:
    from PySide6 import QtWidgets

    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    x, y = make_data(kind, n)
    _, y2 = make_data(kind, n, seed=1)
    if kind == "scatter":  # keep x; new y
        y2 = 0.5 * x + y2 - 0.5 * _
    plot = make_backend(backend, qapp)
    qapp.processEvents()
    base = rss_mb()
    result: dict[str, Any] = {"backend": backend, "kind": kind, "n": n}
    t0 = time.perf_counter()
    plot.build(kind, x, y)
    t1 = time.perf_counter()
    plot.render()
    t2 = time.perf_counter()
    result |= {"build_ms": (t1 - t0) * 1e3, "first_ms": (t2 - t0) * 1e3}
    result["rss_mb"] = rss_mb() - base
    updates = []
    for _i in range(3):
        t = time.perf_counter()
        plot.update(y2 if _i % 2 == 0 else y)
        updates.append(time.perf_counter() - t)
    result["update_ms"] = min(updates) * 1e3
    lo, hi = float(x[0]), float(x[-1])
    mid, span = (lo + hi) / 2, (hi - lo) / 20
    pans = []
    for _i in range(3):
        t = time.perf_counter()
        plot.pan(mid - span * (1 + _i * 0.1), mid + span * (1 + _i * 0.1))
        pans.append(time.perf_counter() - t)
    result["pan_ms"] = min(pans) * 1e3
    result["rss_end_mb"] = rss_mb() - base
    if save is not None:
        plot.snapshot(save)
    return result


def _run_watched(cmd: list[str], timeout: float, max_rss_mb: float) -> tuple[int, str, str, str]:
    """Run a case; kill it past `timeout` seconds or `max_rss_mb` resident memory."""
    import tempfile

    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, text=True)
        start, limit = time.monotonic(), ""
        while proc.poll() is None:
            time.sleep(0.05)
            try:
                with open(f"/proc/{proc.pid}/statm") as f:  # noqa: PTH123
                    rss = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
            except OSError, ValueError, IndexError:
                rss = 0.0
            if rss > max_rss_mb:
                limit = f">{max_rss_mb / 1024:.0f} GB RSS"
            elif time.monotonic() - start > timeout:
                limit = f">{timeout:.0f}s"
            if limit:
                proc.kill()
                proc.wait()
                break
        out.seek(0)
        err.seek(0)
        return proc.returncode, out.read(), err.read(), limit


def run_matrix(
    backends: list[str],
    kinds: list[str],
    sizes: list[int],
    timeout: float,
    max_rss_mb: float = 6144,
) -> list[dict[str, Any]]:
    results = []
    for backend in backends:
        for kind in kinds:
            skip = False
            for n in sizes if kind != "hist" else sizes[-1:]:
                if skip:
                    results.append({"backend": backend, "kind": kind, "n": n, "error": "skipped"})
                    continue
                cmd = [sys.executable, __file__, "case", backend, kind, str(n)]
                code, stdout, stderr, limit = _run_watched(cmd, timeout, max_rss_mb)
                if limit:
                    res = {"backend": backend, "kind": kind, "n": n, "error": limit}
                    skip = True  # larger sizes will not be cheaper
                else:
                    lines = [ln for ln in stdout.splitlines() if ln.startswith("{")]
                    if code or not lines:
                        err = (stderr.strip().splitlines() or ["?"])[-1][:200]
                        res = {"backend": backend, "kind": kind, "n": n, "error": err}
                    else:
                        res = json.loads(lines[-1])
                print(json.dumps(res), file=sys.stderr, flush=True)
                results.append(res)
    return results


# --- engine-side preparation -------------------------------------------------------------
def aggregate_timings(n: int = 10_000_000, width: int = W, height: int = H) -> dict[str, float]:
    """Data preparation the engine would do before a backend sees the data."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc

    rng = np.random.default_rng(0)
    y = np.cumsum(rng.standard_normal(n))
    x = np.arange(n, dtype=np.float64)
    s = pd.Series(pa.array(y), dtype=pd.ArrowDtype(pa.float64()))
    res: dict[str, float] = {}

    def timed(name: str, fn: Any, repeat: int = 3) -> Any:
        best, out = float("inf"), None
        for _ in range(repeat):
            t = time.perf_counter()
            out = fn()
            best = min(best, time.perf_counter() - t)
        res[name] = best * 1e3
        return out

    timed("arrow_to_numpy", lambda: s.to_numpy(dtype=np.float64, na_value=np.nan))
    timed("arrow_min_max", lambda: pc.min_max(s.array._pa_array))
    timed("numpy_min_max", lambda: (np.nanmin(y), np.nanmax(y)))

    def minmax_decimate() -> tuple[np.ndarray, np.ndarray]:
        # equal-count buckets on a sorted x (row order): reshape + min / max per bucket
        k = n // width
        body = y[: k * width].reshape(width, k)
        return body.min(axis=1), body.max(axis=1)

    timed("minmax_decimate_line", minmax_decimate)
    sx = rng.standard_normal(n)
    sy = 0.5 * sx + rng.standard_normal(n)

    def density() -> np.ndarray:
        ix = ((sx - sx.min()) * ((width - 1) / (sx.max() - sx.min()))).astype(np.intp)
        iy = ((sy - sy.min()) * ((height - 1) / (sy.max() - sy.min()))).astype(np.intp)
        return np.bincount(iy * width + ix, minlength=width * height).reshape(height, width)

    timed("density_bincount_scatter", density)
    timed("histogram2d_scatter", lambda: np.histogram2d(sx, sy, bins=(width, height)), repeat=1)
    v = rng.standard_normal(n)
    timed("np_histogram_100", lambda: np.histogram(v, bins=BINS))

    def bincount_hist() -> np.ndarray:
        lo, hi = v.min(), v.max()
        idx = np.minimum(((v - lo) * (BINS / (hi - lo))).astype(np.intp), BINS - 1)
        return np.bincount(idx, minlength=BINS)

    timed("bincount_hist_100", bincount_hist)
    timed("sample_100k", lambda: y[rng.choice(n, 100_000, replace=False)], repeat=1)
    timed("json_1M_points", lambda: json.dumps({"x": x[:1_000_000].tolist()}), repeat=1)
    return res


def kind_frame(n: int) -> Any:
    """The `kinds` benchmark frame: arrow columns like a Parquet file read by datacook."""
    import pandas as pd

    rng = np.random.default_rng(0)
    names = np.array([f"group{i:02d}" for i in range(30)])
    weights = 1.0 / np.arange(1, 31)  # Zipf-like: a few big groups, a long tail
    frame = pd.DataFrame({
        "t": pd.date_range("2020-01-01", periods=n, freq="s"),
        "v": np.cumsum(rng.standard_normal(n)),
        "w": rng.standard_normal(n),
        "g": names[rng.choice(30, n, p=weights / weights.sum())],
        "h": names[rng.integers(0, 12, n)],
    })
    frame["u"] = frame["w"] * 0.5 + rng.standard_normal(n)
    return frame.convert_dtypes(dtype_backend="pyarrow")


def kind_cases() -> list[tuple[str, Any, Any]]:
    """(label, plot record, zoomed view or None) per measured kind / option."""
    from datacook.engine.plots import View
    from datacook.engine.plots.kinds import (
        BarPlot,
        BoxPlot,
        HeatmapPlot,
        HistogramPlot,
        LinePlot,
        ScatterPlot,
    )

    zoom_x = (1.6e9, 1.6e9 + 3600.0)  # one hour of 10M seconds from 2020-01-01
    return [
        ("line", LinePlot.record(x="t", y=["v"]), View(W, H, zoom_x)),
        (
            "line, colour by g (8 groups)",
            LinePlot.record(x="t", y=["v"], color="g"),
            View(W, H, zoom_x),
        ),
        ("scatter (density)", ScatterPlot.record(x="w", y="u"), View(W, H, (0, 0.5), (0, 0.5))),
        (
            "scatter, colour by g (density)",
            ScatterPlot.record(x="w", y="u", color="g"),
            View(W, H, (0, 0.5), (0, 0.5)),
        ),
        ("histogram", HistogramPlot.record(column="w", bins=100), None),
        ("bar (value counts)", BarPlot.record(x="g"), None),
        ("box, one box (sampled quartiles)", BoxPlot.record(column="w"), None),
        ("box by g (10 boxes)", BoxPlot.record(column="w", by="g"), None),
        ("heatmap g x h, rows", HeatmapPlot.record(x="g", y="h"), None),
        ("heatmap g x h, mean(w)", HeatmapPlot.record(x="g", y="h", value="w", agg="mean"), None),
    ]


def kind_timings(n: int = 10_000_000) -> list[dict[str, Any]]:
    """Prepare timings and memory of datacook's plot kinds on an `n`-row frame.

    Per kind: cold prepare (fresh `PlotSource`: column conversion, groups), warm prepare
    (memoized columns, as after a parameter change), zoomed prepare, and the peak of
    Python-tracked allocations (numpy reports to tracemalloc) of the cold prepare.
    """
    import tracemalloc

    from datacook.engine.plots import PlotSource, View, default_plots

    frame = kind_frame(n)
    rows = []
    for label, record, zoom in kind_cases():
        kind = default_plots()[record.plot_id]
        view = View(W, H)
        source = PlotSource(frame)
        tracemalloc.start()
        t = time.perf_counter()
        data = kind.prepare(record.params, source, view)
        cold = time.perf_counter() - t
        _size, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        warm = _best(kind.prepare, record.params, source, view)
        zoomed = _best(kind.prepare, record.params, source, zoom) if zoom is not None else None
        rows.append({
            "kind": label,
            "cold_ms": cold * 1e3,
            "warm_ms": warm * 1e3,
            "zoom_ms": None if zoomed is None else zoomed * 1e3,
            "peak_mb": peak / 2**20,
            "points": data.points,
            "note": data.note,
        })
        print(json.dumps(rows[-1]), file=sys.stderr)
    return rows


def _best(fn: Any, *args: Any, repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t)
    return best


def kinds_table(rows: list[dict[str, Any]]) -> str:
    out = [
        "| kind | cold prepare | warm | zoomed | peak memory (cold) | drawn |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        zoom = "-" if r["zoom_ms"] is None else f"{r['zoom_ms']:.0f} ms"
        out.append(
            f"| {r['kind']} | {r['cold_ms']:.0f} ms | {r['warm_ms']:.0f} ms | {zoom} "
            f"| {r['peak_mb']:.0f} MB | {r['points']:,} |"
        )
    return "\n".join(out)


IMPORTS = {
    "qt-widgets (baseline)": "from PySide6 import QtWidgets",
    "qtgraphs": "from PySide6 import QtWidgets, QtQuickWidgets, QtGraphs",
    "qtcharts": "from PySide6 import QtWidgets, QtCharts",
    "pyqtgraph": "from PySide6 import QtWidgets; import pyqtgraph",
    "matplotlib": "from PySide6 import QtWidgets; import matplotlib.figure; "
    "from matplotlib.backends import backend_qtagg",
    "vispy": "from PySide6 import QtWidgets; import vispy.scene",
    "fastplotlib": "from PySide6 import QtWidgets; import fastplotlib",
    "qtwebengine": "from PySide6 import QtWidgets, QtWebEngineWidgets",
}


def import_timings(repeat: int = 3) -> dict[str, float]:
    res = {}
    for name, stmt in IMPORTS.items():
        best = float("inf")
        for _ in range(repeat):
            code = f"import time; t=time.perf_counter(); {stmt}; print(time.perf_counter()-t)"
            out = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=False
            )
            with contextlib.suppress(ValueError):
                best = min(best, float(out.stdout.strip().splitlines()[-1]))
        res[name] = best * 1e3
    return res


def table(results: list[dict[str, Any]]) -> str:
    head = "| backend | kind | n | first render ms | update ms | pan/zoom ms | +RSS MB |"
    rows = [head, "|---|---|---:|---:|---:|---:|---:|"]
    for r in results:
        if "error" in r:
            rows.append(f"| {r['backend']} | {r['kind']} | {r['n']:,} | {r['error']} | | | |")
            continue
        rows.append(
            f"| {r['backend']} | {r['kind']} | {r['n']:,} | {r['first_ms']:.0f} "
            f"| {r['update_ms']:.0f} | {r['pan_ms']:.0f} | {r['rss_end_mb']:.0f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    case = sub.add_parser("case")
    case.add_argument("backend")
    case.add_argument("kind")
    case.add_argument("n", type=int)
    case.add_argument("--save", type=Path, help="PNG of the plot after the pan")
    run = sub.add_parser("run")
    run.add_argument("--backends", nargs="*", default=list(BACKENDS))
    run.add_argument("--kinds", nargs="*", default=list(KINDS))
    run.add_argument("--sizes", nargs="*", type=int, default=list(SIZES))
    run.add_argument("--timeout", type=float, default=120)
    run.add_argument("--max-rss-mb", type=float, default=6144)
    run.add_argument("--out", type=Path)
    sub.add_parser("aggregate")
    kinds = sub.add_parser("kinds")
    kinds.add_argument("--rows", type=int, default=10_000_000)
    sub.add_parser("imports")
    tab = sub.add_parser("table")
    tab.add_argument("path", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    match args.cmd:
        case "case":
            print(json.dumps(run_case(args.backend, args.kind, args.n, args.save)))
        case "run":
            results = run_matrix(
                args.backends, args.kinds, args.sizes, args.timeout, args.max_rss_mb
            )
            if args.out:
                args.out.write_text(json.dumps(results, indent=1))
            print(table(results))
        case "aggregate":
            print(json.dumps(aggregate_timings(), indent=1))
        case "kinds":
            print(kinds_table(kind_timings(args.rows)))
        case "imports":
            print(json.dumps(import_timings(), indent=1))
        case "table":
            print(table(json.loads(args.path.read_text())))


if __name__ == "__main__":
    main()
