"""Saved plots in the Plot dock: save / select / edit / delete, undo, project, export."""

import numpy as np
import pandas as pd
import pytest

from datacook.app.docks import plots
from datacook.engine.ops import sources
from datacook.engine.plots.kinds import BarPlot, HistogramPlot, ScatterPlot
from tests.app.conftest import drain


pytest.importorskip("pyqtgraph")


def _frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "v": rng.standard_normal(n),
        "w": rng.standard_normal(n),
        "g": rng.choice(["a", "b"], n),
    }).convert_dtypes(dtype_backend="pyarrow")


def _node(app, fake, name: str = "raw", frame: pd.DataFrame | None = None) -> str:
    node = app.commands.add_node(sources.InlineData.record(data={"a": [1]}), name=name)
    fake.put(node, _frame() if frame is None else frame)
    drain(app)
    return node


@pytest.fixture
def dock(qtbot, app) -> plots.PlotDock:
    widget = plots.PlotDock(app)
    qtbot.addWidget(widget)
    widget.resize(900, 400)
    widget.show()
    return widget


def _labels(dock: plots.PlotDock) -> list[str]:
    return [dock.saved_combo.itemText(i) for i in range(dock.saved_combo.count())]


def test_save_puts_the_plot_on_the_node_and_undo_takes_it_back(qtbot, app, fake, dock) -> None:
    node = _node(app, fake)
    app.state.current = node
    drain(app)
    assert dock.saved_index is None
    assert not dock.remove_button.isEnabled()
    dock.set_kind("scatter")
    dock.set_params(x="v", y="w")
    record = dock.record
    assert dock.save_button.isEnabled()
    dock.save_button.click()
    assert app.session.get(node).plots == (record,)
    assert dock.saved_index == 0
    assert _labels(dock) == ["Unsaved plot", "1. Scatter: v, w"]
    assert not dock.save_button.isEnabled()
    app.commands.undo()
    drain(app)
    assert app.session.get(node).plots == ()
    assert dock.saved_index is None  # still shown, as the unsaved plot
    assert dock.record == record
    app.commands.redo()
    drain(app)
    assert app.session.get(node).plots == (record,)
    assert _labels(dock)[1:] == ["1. Scatter: v, w"]


def test_a_node_with_saved_plots_shows_its_first_one(qtbot, app, fake, dock) -> None:
    first = _node(app, fake, "first")
    second = _node(app, fake, "second")
    saved = (BarPlot.record(x="g", top=5), HistogramPlot.record(column="w", bins=9))
    app.commands.add_plot(second, saved[0])
    app.commands.add_plot(second, saved[1])
    app.state.current = first
    drain(app)
    assert dock.saved_index is None
    app.state.current = second
    drain(app)
    assert dock.saved_index == 0
    assert dock.kind.id == "bar"
    assert dock.record == saved[0]
    assert dock.form is not None
    assert dock.kind.record(dock.form.get_value()) == saved[0]  # the form round-trips
    count = app.commands.undo_stack.count()
    dock.saved_combo.setCurrentIndex(2)
    assert dock.kind.id == "histogram"
    assert dock.record == saved[1]
    qtbot.wait(20)  # a form debounce must not turn the load into an edit
    drain(app)
    assert app.session.get(second).plots == saved
    assert app.commands.undo_stack.count() == count


def test_editing_a_saved_plot_changes_it_in_one_undo_step(qtbot, app, fake, dock) -> None:
    node = _node(app, fake)
    app.commands.add_plot(node, HistogramPlot.record(column="v"))
    app.state.current = node
    drain(app)
    count = app.commands.undo_stack.count()
    dock.set_params(bins=10)
    dock.set_params(bins=20)
    assert app.session.get(node).plots == (HistogramPlot.record(column="v", bins=20),)
    assert app.commands.undo_stack.count() == count + 1
    app.commands.undo()
    drain(app)
    assert app.session.get(node).plots == (HistogramPlot.record(column="v"),)
    assert dock.record == HistogramPlot.record(column="v")  # the dock follows the undo


def test_following_the_column_does_not_edit_a_saved_plot(qtbot, app, fake, dock) -> None:
    node = _node(app, fake)
    app.commands.add_plot(node, HistogramPlot.record(column="v"))
    app.state.current = node
    drain(app)
    app.state.column = "w"
    drain(app)
    assert dock.record == HistogramPlot.record(column="v")
    assert app.session.get(node).plots == (HistogramPlot.record(column="v"),)
    dock.saved_combo.setCurrentIndex(0)  # the unsaved plot follows again
    app.state.column = "v"
    app.state.column = "w"
    drain(app)
    assert dock.record is not None
    assert dock.record.params.column == "w"


def test_delete_keeps_the_plot_as_unsaved(qtbot, app, fake, dock) -> None:
    node = _node(app, fake)
    record = ScatterPlot.record(x="v", y="w")
    app.commands.add_plot(node, record)
    app.state.current = node
    drain(app)
    dock.remove_button.click()
    assert app.session.get(node).plots == ()
    assert dock.saved_index is None
    assert dock.record == record
    assert _labels(dock) == ["Unsaved plot"]


def test_a_saved_plot_with_a_missing_column_is_kept(qtbot, app, fake, dock) -> None:
    node = _node(app, fake, frame=pd.DataFrame({"x": np.arange(5.0)}))
    record = HistogramPlot.record(column="v")
    app.commands.add_plot(node, record)
    app.state.current = node
    qtbot.waitUntil(lambda: (drain(app), "Cannot plot" in dock.status.text())[1], timeout=5000)
    assert dock.record == record  # not replaced by defaults for the frame
    assert app.session.get(node).plots == (record,)


def test_removed_node_and_undo_keep_the_plots(qtbot, app, fake, dock) -> None:
    node = _node(app, fake)
    record = HistogramPlot.record(column="w")
    app.commands.add_plot(node, record)
    app.commands.remove_subtree(node)
    drain(app)
    assert app.session.get(node) is None
    app.commands.undo()
    drain(app)
    assert app.session.get(node).plots == (record,)


def test_exported_script_has_the_saved_plots(qtbot, app, fake, dock, tmp_path) -> None:
    from datacook.app.controllers.project import ProjectController

    node = _node(app, fake)
    app.commands.add_plot(node, HistogramPlot.record(column="w"))
    app.state.current = node
    controller = ProjectController(app)
    path = tmp_path / "out.py"
    assert controller.export_script(path)
    text = path.read_text()
    assert text.splitlines() == ["# raw", "# Plot: histogram"]  # FakeSession's form


# --- review findings (PR #62) --------------------------------------------------------------


def test_a_node_without_saved_plots_after_one_with_gets_defaults(qtbot, app, fake, dock) -> None:
    """Both frames cached: the new frame arrives before the dock hears of the new node."""
    first = _node(app, fake, "first", pd.DataFrame({"a": np.arange(5.0), "b": np.ones(5)}))
    second = _node(app, fake, "second", pd.DataFrame({"x": np.arange(5.0), "y": np.ones(5)}))
    app.commands.add_plot(first, HistogramPlot.record(column="a"))
    app.state.current = first
    drain(app)
    assert dock.saved_index == 0
    app.state.current = second
    drain(app)
    assert dock.saved_index is None
    assert dock.record == HistogramPlot.record(column="x")
    assert app.session.get(first).plots == (HistogramPlot.record(column="a"),)


def test_choosing_the_shown_saved_plot_again_drops_an_unfinished_edit(
    qtbot, app, fake, dock
) -> None:
    node = _node(app, fake, frame=pd.DataFrame({"v": np.arange(5.0), "w": np.ones(5)}))
    record = HistogramPlot.record(column="v", bins=7)
    app.commands.add_plot(node, record)
    app.state.current = node
    drain(app)
    dock.set_kind("heatmap")  # no category columns: no valid heatmap, nothing saved
    assert dock.record is None
    assert app.session.get(node).plots == (record,)
    assert dock.saved_combo.currentIndex() == 1
    dock.saved_combo.activated.emit(1)  # the user picks "1. Histogram: v" again
    assert dock.record == record
    assert dock.kind is HistogramPlot
    assert dock.form is not None
    assert dock.form.get_value() == record.params


def test_plot_indices_out_of_range(qtbot, app, fake, dock) -> None:
    node = _node(app, fake)
    saved = (HistogramPlot.record(column="v"), HistogramPlot.record(column="w"))
    for record in saved:
        app.commands.add_plot(node, record)
    count = app.commands.undo_stack.count()
    other = BarPlot.record(x="g")
    for index in (-1, 2):
        with pytest.raises(IndexError):
            app.commands.edit_plot(node, index, other)
        with pytest.raises(IndexError):
            app.commands.remove_plot(node, index)
    assert app.session.get(node).plots == saved
    assert app.commands.undo_stack.count() == count
    app.state.current = node
    drain(app)
    dock.select_saved(-1)
    assert dock.saved_index is None


def test_preview_does_not_edit_or_save_onto_committed_node(qtbot, app, fake, dock) -> None:
    node = _node(app, fake)
    saved = HistogramPlot.record(column="v", bins=12)
    app.commands.add_plot(node, saved)
    app.state.current = node
    drain(app)
    assert dock.saved_index == 0
    assert dock.saved_combo.isEnabled()
    assert dock.remove_button.isEnabled()

    # switch to a preview with different columns: saved controls disable and edits do not commit
    app.preview.slot.show(None, pd.DataFrame({"z": np.arange(5.0)}))
    app.state.display = "preview"
    drain(app)
    assert not dock.saved_combo.isEnabled()
    assert not dock.save_button.isEnabled()
    assert not dock.remove_button.isEnabled()
    assert dock.record == HistogramPlot.record(column="z", bins=12)  # preview defaults, not error
    dock.set_params(bins=7)
    dock.save()
    dock.remove_saved()
    assert app.session.get(node).plots == (saved,)

    # returning to the node restores the saved plot and re-enables the controls
    app.state.display = "node"
    drain(app)
    assert dock.saved_index == 0
    assert dock.record == saved
    assert dock.saved_combo.isEnabled()
    assert dock.remove_button.isEnabled()
    assert not dock.save_button.isEnabled()

    # unsaved plot during preview cannot be saved onto the committed node either
    dock.select_saved(None)
    assert dock.save_button.isEnabled()
    app.state.display = "preview"
    drain(app)
    assert not dock.save_button.isEnabled()
    dock.save()
    assert app.session.get(node).plots == (saved,)


def test_debounced_saved_plot_edit_is_kept_when_switching_step_or_saved_plot(
    qtbot, app, fake, dock
) -> None:
    """#150: switching steps or saved plots before debounce fires still commits the edit."""
    from prettyqt.qt import QtWidgets

    first = _node(app, fake, "first")
    second = _node(app, fake, "second")
    app.commands.add_plot(first, HistogramPlot.record(column="v", bins=50))
    app.commands.add_plot(first, HistogramPlot.record(column="w", bins=30))
    app.state.current = first
    drain(app)
    assert dock.form is not None
    # Edit bins (starts debounce timer) and switch saved plot immediately without waiting
    dock.form.set_raw_value({"bins": 20})
    spin = dock.form.get_editor("bins")
    assert isinstance(spin, QtWidgets.QSpinBox)
    spin.setValue(25)
    dock.select_saved(1)
    assert app.session.get(first).plots[0] == HistogramPlot.record(column="v", bins=25)

    # Edit second saved plot and immediately switch to another step
    assert dock.form is not None
    spin = dock.form.get_editor("bins")
    assert isinstance(spin, QtWidgets.QSpinBox)
    spin.setValue(15)
    app.state.current = second
    drain(app)
    assert app.session.get(first).plots[1] == HistogramPlot.record(column="w", bins=15)
    assert app.session.get(second).plots == ()


def test_plot_view_date_axis_uses_utc_and_supports_time_y_axis(qtbot, monkeypatch) -> None:
    """#138 & #147: DateAxisItem uses utcOffset=0 on both bottom and left axes."""
    from datetime import UTC, datetime
    import time

    import pyqtgraph as pg

    from datacook.app.widgets.plotview import PlotView
    from datacook.engine.plots import PlotSource, View
    from datacook.engine.plots.kinds import LinePlot

    if hasattr(time, "tzset"):
        monkeypatch.setenv("TZ", "Europe/Berlin")
        time.tzset()
    try:
        df = pd.DataFrame({
            "t": pd.array(
                pd.date_range("2024-07-01", periods=25, freq="h"),
                dtype="timestamp[us][pyarrow]",
            ),
            "v": pd.array(range(25), dtype="int64[pyarrow]"),
        })
        src = PlotSource(df)
        view = PlotView()
        qtbot.addWidget(view)
        view.resize(1000, 400)
        view.show()

        # Time on x axis (#138)
        x_time = LinePlot.prepare(LinePlot.Params(x="t", y=["v"]), src, View(1000, 400))
        view.show_data(x_time, fit=True)
        qtbot.wait(10)
        bottom = view.plot_item.getAxis("bottom")
        assert isinstance(bottom, pg.DateAxisItem)
        assert bottom.utcOffset == 0
        # 2024-07-01 06:00 UTC must be labelled 06:00, not 08:00 (CEST)
        t6 = datetime(2024, 7, 1, 6, 0, tzinfo=UTC).timestamp()
        bottom.tickValues(*bottom.range, bottom.width())
        assert bottom.tickStrings([t6], 1.0, 3600) == ["06:00"]

        # Time on y axis (#147)
        y_time = LinePlot.prepare(LinePlot.Params(y=["t"]), src, View(1000, 400))
        view.show_data(y_time, fit=True)
        qtbot.wait(10)
        left = view.plot_item.getAxis("left")
        assert isinstance(left, pg.DateAxisItem)
        assert left.utcOffset == 0
        left.tickValues(*left.range, left.height())
        assert left.tickStrings([t6], 1.0, 3600) == ["06:00"]
        assert not isinstance(view.plot_item.getAxis("bottom"), pg.DateAxisItem)
    finally:
        if hasattr(time, "tzset"):
            monkeypatch.undo()
            time.tzset()
