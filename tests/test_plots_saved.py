"""Saved plots (`Node.plots`): session edits, project files, exported scripts (Qt-free)."""

import sys
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from datacook.engine import EventKind, Session, project
from datacook.engine.formats import WriteScript
from datacook.engine.ops import rows, sources
from datacook.engine.plots.kinds import (
    BarPlot,
    BoxPlot,
    HeatmapPlot,
    HistogramPlot,
    LinePlot,
    ScatterPlot,
)
from tests import plot_backend


DATA = {"a": [3, 1, 2, 5, 4], "b": [1.5, 2.5, 0.5, 4.0, 3.0], "g": ["x", "y", "x", "z", "x"]}


def _session() -> tuple[Session, str, str, str]:
    """Raw -> sorted, raw -> filtered (a branch: three variables in the script)."""
    session = Session()
    raw = session.add(sources.InlineData.record(data=DATA), name="raw")
    ordered = session.add(rows.SortRows.record(by=["a"]), [raw])
    big = session.add(rows.FilterRows.record(expr="a > 2"), [raw])
    return session, raw.id, ordered.id, big.id


def test_plots_are_node_metadata_and_do_not_invalidate() -> None:
    session, raw, ordered, _big = _session()
    events: list[Any] = []
    session.subscribe(events.append)
    generation = session[ordered].generation
    record = HistogramPlot.record(column="a")
    node = session.update(raw, plots=[record])
    assert node.plots == (record,)
    assert [e.kind for e in events] == [EventKind.CHANGED]
    assert session[ordered].generation == generation  # children keep their data
    events.clear()
    session.update(raw, plots=[record])  # unchanged: no event
    assert events == []
    session.update(raw, name="renamed")  # plots stay with other edits
    assert session[raw].plots == (record,)


def test_project_round_trip_keeps_plots() -> None:
    session, raw, ordered, _big = _session()
    plots = (
        HistogramPlot.record(column="a", bins=7),
        BarPlot.record(x="g", y="b", agg="mean", top=2),
    )
    session.update(raw, plots=plots)
    session.update(ordered, plots=[LinePlot.record(y=["b"], x="a")])
    data = project.to_dict(session)
    entries = {n["id"]: n for n in data["nodes"]}
    assert "plots" not in entries[_big]  # left out when empty
    assert entries[raw]["plots"][1] == {
        "plot": "bar",
        "params": {"x": "g", "y": "b", "agg": "mean", "top": 2, "order": "value"},
    }
    loaded = Session()
    project.from_dict(loaded, project.to_dict(session))  # through JSON types
    assert loaded[raw].plots == plots
    assert loaded[ordered].plots == (LinePlot.record(y=["b"], x="a"),)
    assert loaded[_big].plots == ()


def test_project_save_load_file(tmp_path) -> None:
    session, raw, _ordered, _big = _session()
    session.update(raw, plots=[ScatterPlot.record(x="a", y="b", max_points=500)])
    path = tmp_path / "p.datacook"
    project.save(session, path)
    loaded = Session()
    project.load(loaded, path)
    assert loaded[raw].plots == session[raw].plots


@pytest.mark.parametrize(
    ("plots", "match"),
    [
        ([{"plot": "no-such-kind", "params": {}}], "no-such-kind"),
        ([{"plot": "histogram", "params": {"bins": 3}}], "column"),
        ({"plot": "histogram"}, "must be a list"),
        (["histogram"], "plot"),
    ],
)
def test_project_rejects_broken_plots(plots: Any, match: str) -> None:
    session, _raw, _ordered, _big = _session()
    data = project.to_dict(session)
    data["nodes"][0]["plots"] = plots
    with pytest.raises(project.ProjectError, match=match):
        project.from_dict(Session(), data)


class _Axes:
    """Stands in for matplotlib's `Axes`: records method names; `ax=` for pandas plots."""

    def __init__(self, calls: list[str]) -> None:
        self._calls = calls

    def __getattr__(self, name: str) -> Any:
        return lambda *a, **k: self._calls.append(f"ax.{name}")


class _Fig(_Axes):
    pass


def _fake_matplotlib(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """`import matplotlib.pyplot as plt` gives a stub; returns the list of `plt` calls."""
    calls: list[str] = []
    pyplot = ModuleType("matplotlib.pyplot")
    pyplot.subplots = lambda *a, **k: (calls.append("subplots"), (_Fig(calls), _Axes(calls)))[1]  # ty: ignore[unresolved-attribute]
    pyplot.show = lambda: calls.append("show")  # ty: ignore[unresolved-attribute]
    package = ModuleType("matplotlib")
    package.pyplot = pyplot  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "matplotlib", package)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    return calls


def _run(script: str) -> list[tuple[Any, str, dict[str, Any]]]:
    plot_backend.CALLS.clear()
    with pd.option_context("plotting.backend", "tests.plot_backend"):
        exec(compile(script, "<export>", "exec"), {})
    return list(plot_backend.CALLS)


def test_exported_script_plots_each_node_on_its_own_frame(monkeypatch) -> None:
    """The plot block follows its node, so a reused variable still holds that node's frame."""
    plt_calls = _fake_matplotlib(monkeypatch)
    session, raw, ordered, big = _session()
    session.update(raw, plots=[HistogramPlot.record(column="a", bins=4)])
    session.update(ordered, plots=[LinePlot.record(y=["b"])])
    session.update(big, plots=[BarPlot.record(x="g")])
    script = session.render_code(plots=True)
    text = script.text
    assert text.count("# Plot: ") == 3
    assert text.splitlines()[-1] == "plt.show()"
    assert "import matplotlib.pyplot as plt" in text.split("\n\n")[0]
    # node spans still point at the node blocks, not at the plots
    lines = text.splitlines()
    assert set(script.spans) == {raw, ordered, big}
    for first, _last in script.spans.values():
        assert lines[first - 1].startswith("# ")
        assert not lines[first - 1].startswith("# Plot")
    calls = _run(text)
    assert plt_calls == ["subplots", "subplots", "subplots", "show"]
    by_kind = {kind: (data, kwargs) for data, kind, kwargs in calls}
    raw_frame = session.materialize(raw)
    hist_data, _kw = by_kind["hist"]
    assert hist_data.tolist() == raw_frame["a"].tolist()
    line_data, line_kwargs = by_kind["line"]
    assert line_kwargs["y"] == ["b"]
    pd.testing.assert_frame_equal(line_data, session.materialize(ordered))
    bar_data, _kw = by_kind["bar"]
    expected = session.materialize(big)["g"].value_counts().head(30)
    pd.testing.assert_series_equal(bar_data, expected)


def test_script_without_plots_is_unchanged() -> None:
    session, raw, _ordered, _big = _session()
    plain = session.code()
    session.update(raw, plots=[HistogramPlot.record(column="a")])
    assert session.code() == plain


def test_every_kind_runs_in_an_exported_script(monkeypatch) -> None:
    plt_calls = _fake_matplotlib(monkeypatch)
    session, raw, ordered, big = _session()
    session.update(
        raw,
        plots=[
            LinePlot.record(y=["b"], color="g", groups=2),
            ScatterPlot.record(x="a", y="b", color="g", groups=1),
            BoxPlot.record(column="b", by="g"),
            BoxPlot.record(column="a"),
        ],
    )
    session.update(ordered, plots=[HeatmapPlot.record(x="g", y="a", value="b", agg="mean")])
    session.update(big, plots=[HeatmapPlot.record(x="g", y="a")])
    calls = _run(session.code(plots=True))
    assert plt_calls.count("subplots") == 6
    assert plt_calls.count("ax.boxplot") == 2
    assert plt_calls.count("ax.imshow") == 2
    assert plt_calls[-1] == "show"
    kinds = [kind for _data, kind, _kwargs in calls]
    assert kinds == ["line", "line", "scatter", "scatter"]  # 2 lines; 1 group + other


def test_exported_script_with_plots_imports_back_as_the_same_steps() -> None:
    session, raw, ordered, _big = _session()
    session.update(
        raw,
        plots=[HistogramPlot.record(column="a"), LinePlot.record(y=["b"], color="g")],
    )
    session.update(
        ordered,
        plots=[ScatterPlot.record(x="a", y="b", color="g"), HeatmapPlot.record(x="g", y="a")],
    )
    other = Session()
    created = other.import_script(session.code(plots=True))
    assert [n.record for n in created] == [n.record for n in session.nodes()]


def test_script_writer_includes_plots_by_default(tmp_path) -> None:
    session, raw, ordered, _big = _session()
    session.update(raw, plots=[HistogramPlot.record(column="a")])
    path = tmp_path / "s.py"
    WriteScript.write(session, ordered, path, WriteScript.Params())
    assert "# Plot: " in path.read_text()
    WriteScript.write(session, ordered, path, WriteScript.Params(plots=False))
    assert "# Plot: " not in path.read_text()


def test_plot_code_on_a_named_node_uses_its_variable() -> None:
    session, raw, _ordered, _big = _session()
    session.update(raw, plots=[HistogramPlot.record(column="a")])
    text = session.code([raw], plots=True)
    assert 'df_raw["a"].plot.hist(bins=50, ax=ax)' in text
