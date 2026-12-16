"""GUI lag probe: where the event loop stalls on large data, and why.

usage:
  python tools/bench_lag.py gen --rows 1000000 --dir DIR    # DIR/data_<rows>.{csv,parquet}
  python tools/bench_lag.py run --rows N --dir DIR [--scenarios a,b] [--json F] [--stacks]
  python tools/bench_lag.py suite --rows N --dir DIR [--repeat 3] [--json F] [--base WT]
      `run` once per repeat in fresh processes; medians per scenario; `--base WORKTREE`
      runs the same scenarios on another checkout (its .venv) before each run: A/B

`run` drives the real MainWindow (offscreen, every dock) through the scenarios below while a
`LagMonitor` watches the event loop:

- a 10 ms timer on the GUI thread: a gap > 50 ms between two ticks is a *stall*;
- per stall: the GUI thread's CPU time (`time.thread_time` in the tick) against the gap.
  CPU ~ gap: the GUI thread was busy (work on the GUI thread); CPU << gap: it waited, for the
  GIL held by a worker (or a lock);
- per scenario also the GUI thread's whole CPU time from the action to the end of its tail
  (`gui_cpu_all_ms`, stalls or not: less noisy than stall times on a loaded machine);
- with `--stacks`, a watchdog thread samples the GUI thread's stack (`sys._current_frames`,
  every 5 ms) while the timer is late, and the workers' stacks (who holds the GIL?). A
  stall in C code that holds the GIL gets no samples until it ends (the stack then shows
  the Python line that called it). Diagnosis only: it deadlocked 2 of ~20 runs;
- cyclic gc runs on the GUI thread (`guithreadgc`, as in the app): their pauses are counted.

Scenarios (each waits until its result is on screen):
  open_parquet / open_csv   File > Open data: reader dialog preview, then the full read shown
  select_*                  select steps of a 10-step chain (data view shows rows)
  profile_*                 Columns dock statistics of a float / string / timestamp column
  scroll_*                  scroll the data view to the middle / end (paint + prefetch)
  display_sort              header sort (permutation on the view pool, applied on the GUI)
  preview_* / apply_*       params-form preview, then Apply (sort, filter, group-by, a lambda
                            map in custom code, a Python loop in custom code)
  plot_*                    Plot dock: line, scatter, histogram, heatmap (pyqtgraph), zoom;
                            the same on fastplotlib if `gpuplots` is installed
  project_save / project_open
  mcp_*                     agent tool calls (MCP `inspect` with profile, `preview`, `batch`,
                            `render_plot`) from a worker thread, as the HTTP server runs them

The machine's load shows in the numbers: run heavy sizes one at a time.
`QT_QPA_PLATFORM=offscreen` and a private settings dir (XDG) are set.
"""

import argparse
from collections import Counter
import contextlib
import dataclasses
import gc
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

TOOLS = pathlib.Path(__file__).parent
sys.path.insert(0, str(TOOLS))

import bench_perf  # noqa: E402


THRESHOLD = 0.05
"""A timer gap longer than this is a stall (s)."""
TICK_MS = 10
SAMPLE_S = 0.005
INTERESTING = ("datacook", "cutepandas", "prettyqt", "pyqtgraph", "fastplotlib", "pygfx")


# --- the monitor ---------------------------------------------------------------------------
@dataclasses.dataclass
class Stall:
    label: str
    gap: float
    cpu: float
    gc: float
    samples: Counter[str]
    workers: Counter[str]

    def kind(self) -> str:
        busy = (self.cpu + 0.0) / self.gap
        if busy > 0.6:  # noqa: PLR2004
            return "gui"
        if busy < 0.3:  # noqa: PLR2004
            return "wait"
        return "mixed"

    def to_json(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "gap_ms": round(self.gap * 1000, 1),
            "gui_cpu_ms": round(self.cpu * 1000, 1),
            "gc_ms": round(self.gc * 1000, 1),
            "kind": self.kind(),
            "stack": self.samples.most_common(4),
            "workers": self.workers.most_common(3),
        }


def _where(frame: Any) -> str:
    """`innermost interesting frame <- innermost frame` of a stack."""
    leaf = frame
    inner = None
    while frame is not None:
        name = frame.f_code.co_filename
        if inner is None and any(part in name for part in INTERESTING):
            inner = frame
        frame = frame.f_back

    def fmt(f: Any) -> str:
        path = pathlib.Path(f.f_code.co_filename)
        return f"{path.parent.name}/{path.name}:{f.f_lineno} {f.f_code.co_name}"

    if inner is None or inner is leaf:
        return fmt(leaf)
    return f"{fmt(inner)} <- {fmt(leaf)}"


class LagMonitor:
    """Event-loop lag of the GUI thread (create and start on the GUI thread)."""

    def __init__(self, *, sample: bool = False) -> None:
        from prettyqt.qt import QtCore

        self.sample = sample
        """Sample stacks (`--stacks`; off in suites: `sys._current_frames` from the watchdog
        deadlocked the process twice in ~20 runs, inside a Qt call that re-entered Python)."""
        self.gui = threading.get_ident()
        self.label = ""
        self.stalls: list[Stall] = []
        self._lock = threading.Lock()
        self._last = time.perf_counter()
        self._last_cpu = time.thread_time()
        self._samples: Counter[str] = Counter()
        self._workers: Counter[str] = Counter()
        self._gc = 0.0
        self._gc_start = 0.0
        self._stop = threading.Event()
        self.timer = QtCore.QTimer()
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self.tick)
        gc.callbacks.append(self._on_gc)
        self._thread = threading.Thread(target=self._watch, name="lag-watchdog", daemon=True)

    def start(self) -> None:
        self.reset()
        self.timer.start()
        if self.sample:
            self._thread.start()

    def stop(self) -> None:
        self.timer.stop()
        self._stop.set()
        gc.callbacks.remove(self._on_gc)

    def reset(self) -> None:
        with self._lock:
            self._last = time.perf_counter()
            self._last_cpu = time.thread_time()
            self._samples = Counter()
            self._workers = Counter()
            self._gc = 0.0

    def _on_gc(self, phase: str, _info: dict[str, Any]) -> None:
        if threading.get_ident() != self.gui:
            return
        if phase == "start":
            self._gc_start = time.perf_counter()
        else:
            self._gc += time.perf_counter() - self._gc_start

    def tick(self) -> None:
        now = time.perf_counter()
        cpu = time.thread_time()
        with self._lock:
            gap = now - self._last
            if gap > THRESHOLD:
                self.stalls.append(
                    Stall(
                        self.label,
                        gap,
                        cpu - self._last_cpu,
                        self._gc,
                        self._samples,
                        self._workers,
                    )
                )
            self._last = now
            self._last_cpu = cpu
            self._samples = Counter()
            self._workers = Counter()
            self._gc = 0.0

    def _watch(self) -> None:
        while not self._stop.wait(SAMPLE_S):
            if time.perf_counter() - self._last < THRESHOLD * 0.8:
                continue
            frames = sys._current_frames()
            gui = frames.get(self.gui)
            names = {t.ident: t.name for t in threading.enumerate()}
            with self._lock:
                if gui is not None:
                    self._samples[_where(gui)] += 1
                for ident, frame in frames.items():
                    name = names.get(ident, "?")
                    if ident in (self.gui, threading.get_ident()) or "lag-" in name:
                        continue
                    where = _where(frame)
                    if "threading.py" in where and "wait" in where:
                        continue  # idle pool thread
                    if "thread.py" in where and "_worker" in where.split(" <- ")[-1]:
                        continue
                    if "coreutils.py" in where:  # rendercanvas' scheduler: a queue wait
                        continue
                    self._workers[f"{name.rsplit('_', 1)[0]}: {where}"] += 1


# --- driving the app ---------------------------------------------------------------------------
class Driver:
    def __init__(self, args: argparse.Namespace) -> None:
        from datacook import allocator

        allocator.configure()
        from prettyqt.qt import QtWidgets
        from prettyqt.utils import guithreadgc

        from datacook.app.controllers import AppController
        from datacook.app.mainwindow import MainWindow
        from datacook.app.settings import AppSettings

        self.args = args
        self.qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        guithreadgc.enable()
        settings = AppSettings()  # the app's defaults (debounce, threads, budget)
        self.app = AppController(settings=settings)
        self.window = MainWindow(self.app)
        self.window.resize(1400, 900)
        self.window.project.ask_save_changes = lambda: "discard"
        self.window.project.confirm_discard = lambda: True
        self.window.show()
        self.qapp.processEvents()
        from datacook.app import application

        self.tuned = hasattr(application, "tune_interpreter")
        if self.tuned:
            application.tune_interpreter()  # what `main` does after the window is shown
        self.monitor = LagMonitor(sample=args.stacks)
        self.results: dict[str, dict[str, Any]] = {}
        self.nodes: dict[str, Any] = {}

    # --- helpers -------------------------------------------------------------------------
    def wait(self, cond: Any, timeout: float = 180.0) -> None:
        """Run the event loop until `cond()` (checked every 2 ms)."""
        from prettyqt.qt import QtCore

        if cond():
            return
        loop = QtCore.QEventLoop()
        poll = QtCore.QTimer()
        poll.setInterval(2)
        end = time.perf_counter() + timeout
        failed: list[str] = []

        def check() -> None:
            if cond():
                loop.quit()
            elif time.perf_counter() > end:
                failed.append("timeout")
                loop.quit()

        poll.timeout.connect(check)
        poll.start()
        loop.exec()
        poll.stop()
        if failed:
            msg = "timeout"
            raise TimeoutError(msg)

    def settle(self, seconds: float = 0.3) -> None:
        """Let late events (prefetch, repaint, gc) happen outside any scenario."""
        self.monitor.label = ""
        end = time.perf_counter() + seconds
        self.wait(lambda: time.perf_counter() > end)

    def measure(self, label: str, action: Any, cond: Any, tail: float = 0.2) -> None:
        """Run `action()`, wait for `cond()` plus `tail` seconds; stalls are `label`'s."""
        self.settle()
        before = len(self.monitor.stalls)
        self.monitor.reset()
        self.monitor.label = label
        profiler = None
        if label in self.args.profile.split(","):
            import cProfile

            profiler = cProfile.Profile()  # the GUI thread only (the thread that enables it)
            profiler.enable()
        t0 = time.perf_counter()
        cpu0 = time.thread_time()
        try:
            action()
            self.wait(cond)
        except Exception as e:  # noqa: BLE001 - recorded, the next scenario runs
            self.results[label] = {"error": f"{type(e).__name__}: {e}"}
            print(f"{label}: {type(e).__name__}: {e}", file=sys.stderr)
            return
        dt = time.perf_counter() - t0
        end = time.perf_counter() + tail
        self.wait(lambda: time.perf_counter() > end)
        cpu_all = time.thread_time() - cpu0
        if profiler is not None:
            import pstats

            profiler.disable()
            stats = pstats.Stats(profiler, stream=sys.stderr)
            print(f"--- cProfile of {label} (GUI thread) ---", file=sys.stderr)
            stats.sort_stats("cumulative").print_stats(30)
        self.monitor.tick()  # a stall still open at the end
        stalls = [s for s in self.monitor.stalls[before:] if s.label == label]
        self.results[label] = {
            "wall_s": round(dt, 3),
            "max_stall_ms": round(max((s.gap for s in stalls), default=0) * 1000, 1),
            "stall_total_ms": round(sum(s.gap for s in stalls) * 1000, 1),
            "stalls": len(stalls),
            "gui_cpu_ms": round(sum(s.cpu for s in stalls) * 1000, 1),
            "gui_cpu_all_ms": round(cpu_all * 1000, 1),
            "gc_ms": round(sum(s.gc for s in stalls) * 1000, 1),
        }
        if self.args.stacks:
            worst = sorted(stalls, key=lambda s: -s.gap)[:3]
            self.results[label]["worst"] = [s.to_json() for s in worst]
        r = self.results[label]
        print(
            f"{label:28s} wall {r['wall_s']:7.3f}s  max {r['max_stall_ms']:7.1f}ms  "
            f"total {r['stall_total_ms']:8.1f}ms  n {r['stalls']:3d}  "
            f"gui-cpu {r['gui_cpu_ms']:8.1f}ms  gc {r['gc_ms']:6.1f}ms",
            file=sys.stderr,
        )

    @property
    def slot(self) -> Any:
        return self.app.nodes.slot

    def rows_shown(self, node_id: str | None = None) -> bool:
        from datacook.app.slots import SlotState

        view = self.window.widgets["dataview"]
        model = view.page.model
        slot = self.slot
        if node_id is not None and slot.node_id != node_id:
            return False
        if slot.state != SlotState.READY or model.rowCount() == 0:
            return False
        model.data(model.index(0, 0))
        return True

    # --- scenarios ------------------------------------------------------------------------
    def open_data(self, label: str, path: pathlib.Path) -> None:
        from datacook.app.widgets.readerdialog import ReaderDialog

        project = self.window.project
        added: list[str] = []

        def exec_dialog(dialog: Any) -> bool:
            assert isinstance(dialog, ReaderDialog)
            dialog.show()
            self.wait(lambda: dialog.viewer.holder.df is not None)
            self.monitor.tick()
            self.monitor.label = label + ".full"
            return True

        project.exec_dialog = exec_dialog
        self.results.pop(label + ".full", None)

        def action() -> None:
            added.append(project.open_data(path) or "")

        self.monitor.label = label
        self.measure(label, action, lambda: bool(added) and self.rows_shown(added[0]))
        # split: stalls while the dialog was open vs. reading the whole file
        full = [s for s in self.monitor.stalls if s.label == label + ".full"]
        r = self.results.get(label, {})
        r["full_read_stall_ms"] = round(sum(s.gap for s in full) * 1000, 1)
        r["full_read_max_ms"] = round(max((s.gap for s in full), default=0) * 1000, 1)
        if self.args.stacks:
            r["worst_full"] = [s.to_json() for s in sorted(full, key=lambda s: -s.gap)[:3]]

    def build_chain(self, parquet: pathlib.Path) -> None:
        self.nodes = bench_perf.build_chain(self.app.session, parquet)
        self.settle()

    def select(self, label: str, key: str) -> None:
        nid = self.nodes[key].id
        self.measure(
            label, lambda: setattr(self.app.state, "current", nid), lambda: self.rows_shown(nid)
        )

    def profiles(self) -> None:
        schema = self.window.widgets["schema"]
        self.window.docks["schema"].raise_()
        self.settle()
        done: list[str] = []
        on_stats = schema._on_stats

        def record(key: Any, future: Any) -> None:
            on_stats(key, future)
            done.append(key[1])

        schema._on_stats = record
        for label, column in (
            ("profile_float", "price"),
            ("profile_str_low", "city"),
            ("profile_str_high", "customer"),
            ("profile_ts", "ts"),
        ):
            self.measure(
                label,
                lambda c=column: setattr(self.app.state, "column", c),
                lambda c=column: c in done,
            )
        self.app.state.column = None
        self.window.docks["params"].raise_()

    def scroll(self) -> None:
        view = self.window.widgets["dataview"]
        table = view.page.viewer.table_data
        bar = table.verticalScrollBar()
        jobs = self.app.jobs
        for label, fraction in (("scroll_mid", 0.5), ("scroll_end", 1.0), ("scroll_top", 0.0)):
            self.measure(
                label,
                lambda f=fraction: (
                    bar.setValue(int(bar.maximum() * f)),
                    table.viewport().repaint(),
                ),
                lambda: not jobs.is_running("prefetch-node"),
                tail=0.3,
            )

    def display_sort(self) -> None:
        from datacook.app.state import SortSpec

        view = self.window.widgets["dataview"]
        self.measure(
            "display_sort",
            lambda: setattr(self.app.state, "sort", SortSpec("score", descending=True)),
            lambda: not view.is_sorting() and not self.app.jobs.is_running("sort"),
        )
        self.app.state.sort = None
        self.settle()

    def preview_apply(self, name: str, op_id: str, parent: str, **params: Any) -> None:
        from datacook.app.slots import SlotState

        preview = self.app.preview
        parent_id = self.nodes[parent].id
        self.app.state.current = parent_id
        self.wait(lambda: self.rows_shown(parent_id))
        record = self.app.session.registry[op_id].Params(**params)
        self.measure(
            f"preview_{name}",
            lambda: preview.start_add(op_id, [parent_id], record),
            lambda: preview.slot.state in (SlotState.READY, SlotState.ERROR),
        )
        committed: list[str] = []
        self.measure(
            f"apply_{name}",
            lambda: committed.append(preview.commit() or ""),
            lambda: preview.spec is None and self.rows_shown(committed[0]),
        )
        if committed and committed[0]:
            self.nodes[name] = self.app.session.get(committed[0])

    def plots(self) -> None:
        dock = self.window.widgets["plots"]
        self.window.docks["plots"].raise_()
        node = self.nodes["dt_parts"].id  # `id` still sorted: a min / max line
        self.app.state.current = node
        self.wait(lambda: self.rows_shown(node))
        self.settle()
        done: list[int] = []
        on_prepared = dock._on_prepared

        def record(*args: Any) -> None:
            on_prepared(*args)
            done.append(1)

        dock._on_prepared = record
        kinds = (
            ("line", {"x": "id", "y": ["score"]}),
            ("line_unsorted", {"x": "price", "y": ["score"]}),  # stride: up to 200k points
            ("scatter", {"x": "price", "y": "score"}),
            ("histogram", {"column": "price"}),
            ("heatmap", {"x": "city", "y": "ts_month"}),
        )
        backends = ["pyqtgraph"]
        from datacook.app.widgets import plotbackends

        if plotbackends.FASTPLOTLIB.installed() and not self.args.no_gpu:
            backends.append("fastplotlib")
        for backend in backends:
            tag = "" if backend == "pyqtgraph" else "_gpu"
            if backend != dock.backend_id:
                n = len(done)
                self.measure(
                    "plot_backend_switch_gpu",
                    lambda b=backend: dock.set_backend(b),
                    lambda n=n: len(done) > n or dock.gpu_error is not None,
                    tail=0.5,
                )
                if dock.gpu_error is not None:
                    print(f"no GPU plots: {dock.gpu_error}", file=sys.stderr)
                    break
            for kind, params in kinds:
                n = len(done)

                def show(k: str = kind.removesuffix("_unsorted"), p: dict = params) -> None:
                    dock.set_kind(k)
                    dock.set_params(**p)

                self.measure(
                    f"plot_{kind}{tag}", show, lambda n=n: len(done) > n and dock._key is not None
                )
                if kind.startswith("line"):
                    self.zoom(dock, done, f"plot_zoom_{kind}{tag}")
        dock._on_prepared = on_prepared
        self.window.docks["code"].raise_()

    def zoom(self, dock: Any, done: list[int], label: str) -> None:
        view = dock.view
        if view is None or view.data is None or view.data.exact:
            return
        (x0, x1), (y0, y1) = _ranges(view)
        n = len(done)
        mid = (x0 + x1) / 2
        span = (x1 - x0) / 20

        def zoom() -> None:
            if hasattr(view, "view_box"):
                view.view_box.setXRange(mid - span, mid + span, padding=0)
            else:
                view.set_ranges((mid - span, mid + span), (y0, y1))

        self.measure(label, zoom, lambda: len(done) > n, tail=0.4)

    def project(self) -> None:
        directory = pathlib.Path(tempfile.mkdtemp(dir=self.args.dir))
        path = directory / "lag.datacook"
        project = self.window.project
        self.measure("project_save", lambda: project.save_as(path), lambda: path.exists())
        self.measure(
            "project_open",
            lambda: project.open(path),
            lambda: self.app.state.current is not None and self.rows_shown(),
        )
        # node ids are kept by the project file: the chain's ids are valid again
        self.nodes = {k: self.app.session.get(n.id) or n for k, n in self.nodes.items()}

    def mcp(self) -> None:
        try:
            from datacook.app.agentserver import AppBackend
            from datacook.mcp.plottools import PlotTools
            from datacook.mcp.tools import AddSpec, Tools
        except ImportError as e:
            print(f"no MCP: {e}", file=sys.stderr)
            return
        backend = AppBackend(self.app, self.window)
        tools = Tools(backend)
        plot_tools = PlotTools(tools)
        sort_id = self.nodes["sort"].id
        calc_id = self.nodes["calc"].id

        def call(label: str, fn: Any) -> None:
            box: list[Any] = []

            def run() -> None:
                try:
                    box.append(fn())
                except Exception as e:  # noqa: BLE001
                    box.append(e)

            self.measure(label, lambda: threading.Thread(target=run).start(), lambda: bool(box))
            if box and isinstance(box[0], Exception):
                self.results[label]["error"] = f"{type(box[0]).__name__}: {box[0]}"

        call("mcp_inspect_profile", lambda: tools.inspect(sort_id, profile=True))
        call(
            "mcp_preview_sort",
            lambda: tools.preview("sort_rows", {"by": ["score"]}, calc_id),
        )
        spec = AddSpec(op="filter_rows", params={"expr": "score > 0.5"}, inputs=calc_id)
        call("mcp_batch_filter", lambda: tools.batch([spec]))
        call(
            "mcp_render_plot",
            lambda: plot_tools.render_plot(
                self.nodes["dt_parts"].id, kind="line", params={"x": "id", "y": ["score"]}
            ),
        )

    def tree(self) -> None:
        """Edits that drop cached frames on the GUI thread.

        Edit an early step, free memory, File > New (every frame of the project).
        """
        sort = self.nodes["sort"].id
        self.app.state.current = sort
        self.wait(lambda: self.rows_shown(sort))
        self.settle()
        node = self.app.session.get(self.nodes["filter"].id)
        record = self.app.session.registry["filter_rows"].record(expr="score > 0.15")
        states: list[str] = []
        self.slot.state_changed.connect(states.append)
        self.measure(
            "edit_early_step",
            lambda: self.app.commands.edit_params(node.id, record),
            lambda: "ready" in states[1:] or "error" in states,  # stale, then recomputed
        )
        self.slot.state_changed.disconnect(states.append)
        if "error" in self.results.get("edit_early_step", {}):
            self.results["edit_early_step"]["states"] = states
        for key in ("merge", "pivot", "groupby"):  # a few more frames to drop
            with contextlib.suppress(Exception):
                self.app.session.materialize(self.nodes[key].id)
        self.measure("free_memory", self.app.free_memory, lambda: True)
        for key in ("merge", "groupby"):
            with contextlib.suppress(Exception):
                self.app.session.materialize(self.nodes[key].id)
        self.measure("new_project", self.window.project.new, lambda: True)

    def group(self, scenarios: Any) -> None:
        """Run a scenario group; a failure is reported and the next group runs."""
        try:
            scenarios()
        except Exception as e:  # noqa: BLE001
            print(f"{scenarios.__name__} failed: {type(e).__name__}: {e}", file=sys.stderr)

    def run(self) -> dict[str, Any]:
        args = self.args
        csv, parquet = bench_perf.data_paths(args.dir, args.rows)
        wanted = set(args.scenarios.split(",")) if args.scenarios else None

        def on(name: str) -> bool:
            return wanted is None or name in wanted

        self.monitor.start()
        if on("open"):
            self.open_data("open_parquet", parquet)
            self.open_data("open_csv", csv)
            self.app.new_project()
        self.build_chain(parquet)
        if on("select"):
            self.select("select_source", "read")
            self.select("select_step3", "calc")
            self.select("select_leaf", "merge")
            self.select("reselect_cached", "sort")
        else:
            self.app.state.current = self.nodes["sort"].id
            self.wait(lambda: self.rows_shown(self.nodes["sort"].id))
        if on("profile"):
            self.group(self.profiles)
        if on("scroll"):
            self.group(self.scroll)
        if on("sort"):
            self.group(self.display_sort)
        if on("ops"):
            self.preview_apply("sort", "sort_rows", "dt_parts", by=["score"], ascending=False)
            self.preview_apply("filter", "filter_rows", "dt_parts", expr="qty > 50")
            self.preview_apply(
                "groupby",
                "groupby_aggregate",
                "dt_parts",
                by=["customer"],
                aggregations=[{"column": "revenue", "func": "sum", "name": "revenue_sum"}],
            )
        if on("code"):
            self.preview_apply(
                "map_lambda",
                "custom_code",
                "dt_parts",
                code='df["score2"] = df["score"].map(lambda v: v * 2 + 1)',
            )
            self.preview_apply(
                "python_loop",
                "custom_code",
                "dt_parts",
                code=(
                    "total = 0.0\nout = []\nfor v in df['score']:\n"
                    "    total += v\n    out.append(total)\ndf['running'] = out"
                ),
            )
        if on("plots"):
            self.group(self.plots)
        if on("project"):
            self.group(self.project)
        if on("mcp"):
            self.group(self.mcp)
        if on("tree"):
            self.group(self.tree)
        self.monitor.stop()
        self.window.close()
        return self.results


def _ranges(view: Any) -> tuple[tuple[float, float], tuple[float, float]]:
    if hasattr(view, "view_box"):
        (x0, x1), (y0, y1) = view.view_box.viewRange()
        return (x0, x1), (y0, y1)
    return view.visible_ranges()


# --- commands ---------------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>`: stacks
    (args.dir / "bench_lag.pid").write_text(str(os.getpid()))
    scratch = pathlib.Path(tempfile.mkdtemp(dir=args.dir, prefix="xdg-"))
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        os.environ[var] = str(scratch)
    driver = Driver(args)
    if args.switch_interval:  # after the app's own setting (`tune_interpreter`)
        sys.setswitchinterval(args.switch_interval / 1000)
    results = driver.run()
    text = json.dumps(results)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(results, indent=1))
    print("RESULT " + text)


def _run_once(python: str, args: argparse.Namespace) -> dict[str, Any] | None:
    cmd = [python, __file__, "run", "--rows", str(args.rows), "--dir", str(args.dir)]
    if args.scenarios:
        cmd += ["--scenarios", args.scenarios]
    if args.no_gpu:
        cmd.append("--no-gpu")
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")), None)
    if line is None:
        print(f"run failed:\n{out.stdout[-2000:]}\n{out.stderr[-4000:]}", file=sys.stderr)
        return None
    return json.loads(line[7:])


def suite(args: argparse.Namespace) -> None:
    """`--repeat` fresh runs; with `--base WORKTREE` A/B interleaved (its `.venv`, this script).

    The other checkout's interpreter imports its own `datacook` (editable install), so the
    same scenarios run on the old code right before each run on this one.
    """
    variants = {"": sys.executable}
    if args.base:
        base = str(pathlib.Path(args.base) / ".venv/bin/python")
        variants = {"before": base, "after": sys.executable}
    runs: dict[str, list[dict[str, Any]]] = {v: [] for v in variants}
    for _ in range(args.repeat):
        for variant, python in variants.items():
            if (result := _run_once(python, args)) is not None:
                runs[variant].append(result)
    keys = ("wall_s", "max_stall_ms", "stall_total_ms", "gui_cpu_ms", "gui_cpu_all_ms")
    table: dict[str, dict[str, Any]] = {}
    print(f"rows={args.rows} repeat={args.repeat} (medians; ms of stalls > 50 ms)")
    header = f"{'scenario':28s}"
    for variant in variants:
        tag = f"{variant} " if variant else ""
        header += f" {tag + 'max':>12s} {tag + 'total':>12s} {tag + 'wall s':>13s}"
        header += f" {tag + 'gui cpu':>14s}"
    print(header)
    labels = list(dict.fromkeys(k for rs in runs.values() for r in rs for k in r))
    for label in labels:
        line = f"{label:28s}"
        for variant, rs in runs.items():
            values = {k: [r[label][k] for r in rs if k in r.get(label, {})] for k in keys}
            if not all(values.values()):
                line += f" {'-':>12s} {'-':>12s} {'-':>13s} {'-':>14s}"
                continue
            med = {k: statistics.median(v) for k, v in values.items()}
            table.setdefault(label, {})[variant or "run"] = {**med, "runs": values}
            line += f" {med['max_stall_ms']:12.0f} {med['stall_total_ms']:12.0f}"
            line += f" {med['wall_s']:13.2f} {med['gui_cpu_all_ms']:14.0f}"
        print(line)
    if args.json:
        data = {"rows": args.rows, "repeat": args.repeat, "table": table}
        pathlib.Path(args.json).write_text(json.dumps(data, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "run", "suite"):
        p = sub.add_parser(name)
        p.add_argument("--rows", type=int, default=1_000_000)
        p.add_argument("--dir", type=pathlib.Path, required=True)
        if name != "gen":
            p.add_argument("--scenarios", default="", help="groups: open,select,profile,...")
            p.add_argument("--json", default="")
            p.add_argument("--no-gpu", action="store_true")
        if name == "run":
            p.add_argument("--stacks", action="store_true", help="stacks of the worst stalls")
            p.add_argument("--profile", default="", help="scenarios to cProfile (GUI thread)")
            p.add_argument("--switch-interval", type=float, default=0.0, help="ms (experiment)")
        if name == "suite":
            p.add_argument("--repeat", type=int, default=3)
            p.add_argument("--base", default="", help="other worktree: A/B interleaved")
    args = parser.parse_args()
    if args.cmd == "gen":
        bench_perf.gen(args.dir, args.rows)
    elif args.cmd == "run":
        run(args)
    else:
        with contextlib.suppress(KeyboardInterrupt):
            suite(args)


if __name__ == "__main__":
    main()
