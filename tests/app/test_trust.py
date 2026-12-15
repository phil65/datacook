"""App: code from project / recipe files runs only after the user saw it (#2, #13)."""

import json
from typing import TYPE_CHECKING, Any

from prettyqt.qt import QtCore, QtWidgets
import pytest

from datacook.app import trust as app_trust
from datacook.app.controllers import AppController
from datacook.app.controllers.project import ProjectController
from datacook.app.docks.recipes import RecipeController, describe
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings
from datacook.app.slots import SlotState
from datacook.app.widgets.codetrust import CodeTrustDialog
from datacook.engine import recipes, trust
from datacook.engine.ops import code, default_ops, rows, sources
from datacook.engine.recipes import RecipeLibrary


if TYPE_CHECKING:
    from collections.abc import Iterator
    import pathlib


@pytest.fixture
def real_app(qapp) -> Iterator[AppController]:
    settings = AppSettings(selection_debounce_ms=0, preview_debounce_ms=0, preview_rows=10)
    controller = AppController(settings=settings)
    yield controller
    controller.close()


class Asked:
    """A replacement for `ask_code_trust`: records the calls, returns `answer`."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list[tuple[list[trust.CodeStep], str, bool]] = []

    def __call__(self, steps: list[trust.CodeStep], source: str, allow_hold: bool) -> Any:
        self.calls.append((steps, source, allow_hold))
        return self.answer


def _write_project(path: pathlib.Path, marker: pathlib.Path) -> pathlib.Path:
    """The project of issue #2: custom code that creates `marker`, then a filter."""
    data = {
        "format": "datacook-project",
        "version": 1,
        "nodes": [
            {"id": "n1", "op": "inline_data", "params": {"data": {"a": [1, 2]}}, "parents": []},
            {
                "id": "n2",
                "op": "custom_code",
                "params": {"code": f"open({marker.as_posix()!r}, 'w').write('x')"},
                "parents": ["n1"],
                "name": "Drop missing rows",
            },
            {"id": "n3", "op": "filter_rows", "params": {"expr": "a > 1"}, "parents": ["n2"]},
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def ctl(real_app: AppController) -> ProjectController:
    return ProjectController(real_app)


def test_cancel_keeps_the_open_project(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    marker = tmp_path / "m"
    path = _write_project(tmp_path / "evil.datacook", marker)
    real_app.commands.add_node(sources.InlineData.record(data={"x": [1]}))
    ctl.ask_code_trust = asked = Asked("cancel")
    assert not ctl.open(path)
    [(steps, source, allow_hold)] = asked.calls
    assert [(s.key, s.label) for s in steps] == [("n2", "Drop missing rows (Custom code)")]
    assert marker.as_posix() in steps[0].code
    assert (source, allow_hold) == ("evil.datacook", True)
    assert [n.record.op_id for n in real_app.session.nodes()] == ["inline_data"]
    assert ctl.path is None
    assert not marker.exists()


def test_open_without_running_then_check_and_run(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, qtbot
) -> None:
    app = real_app
    marker = tmp_path / "m"
    path = _write_project(tmp_path / "evil.datacook", marker)
    ctl.ask_code_trust = Asked("hold")
    messages: list[Any] = []
    app.message_posted.connect(messages.append)
    assert ctl.open(path)
    assert app.session.blocked_ids() == ("n2",)
    assert app.state.current == "n3"
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.ERROR, timeout=5000)
    assert isinstance(app.nodes.slot.error, trust.CodeBlocked)
    assert app.nodes.slot.error_node == "n2"
    assert not marker.exists()
    assert any(m.level == "warning" and "did not run" in m.text for m in messages)
    assert app.state.settings.trusted_code == ()
    # saving does not approve code that did not run
    assert ctl.save_as(tmp_path / "copy.datacook")
    assert app.state.settings.trusted_code == ()
    # "Check code…": the same dialog without "Open without running"
    ctl.ask_code_trust = asked = Asked("cancel")
    assert not ctl.run_blocked_code()
    assert asked.calls[0][2] is False
    assert app.session.blocked_ids() == ("n2",)
    ctl.ask_code_trust = Asked("run")
    assert ctl.run_blocked_code()
    assert app.session.blocked_ids() == ()
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    assert marker.exists()
    # approved: opening the unchanged file again does not ask
    marker.unlink()
    ctl.ask_code_trust = asked = Asked("cancel")
    assert ctl.open(path)
    assert asked.calls == []
    assert app.session.blocked_ids() == ()


def test_run_code_remembers_it_and_changed_code_asks_again(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, qtbot
) -> None:
    app = real_app
    marker = tmp_path / "m"
    path = _write_project(tmp_path / "p.datacook", marker)
    ctl.ask_code_trust = asked = Asked("run")
    assert ctl.open(path)
    assert len(asked.calls) == 1
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    assert marker.exists()
    assert len(app.state.settings.trusted_code) == 1
    assert ctl.open(path)
    assert len(asked.calls) == 1  # same code: no question
    _write_project(path, tmp_path / "other")  # the code changed
    assert ctl.open(path)
    assert len(asked.calls) == 2


def test_own_saved_project_is_trusted(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    app = real_app
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    app.commands.add_node(code.CustomCode.record(code="df = df"), [root])
    path = tmp_path / "mine.datacook"
    assert ctl.save_as(path)
    assert ctl.new()
    ctl.ask_code_trust = asked = Asked("cancel")
    assert ctl.open(path)
    assert asked.calls == []


def test_project_without_code_does_not_ask(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    root = real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    real_app.commands.add_node(rows.FilterRows.record(expr="a > 0"), [root])
    path = tmp_path / "plain.datacook"
    assert ctl.save_as(path)
    real_app.state.update_settings(trusted_code=())
    ctl.ask_code_trust = asked = Asked("cancel")
    assert ctl.open(path)
    assert asked.calls == []


def test_data_view_offers_check_code(real_app: AppController, tmp_path, qtbot) -> None:
    window = MainWindow(
        real_app, modules=("datacook.app.docks.dataview", "datacook.app.controllers.project")
    )
    qtbot.addWidget(window)
    project = window.project
    path = _write_project(tmp_path / "evil.datacook", tmp_path / "m")
    project.ask_code_trust = Asked("hold")
    assert project.open(path)
    page = window.widgets["dataview"].page
    qtbot.waitUntil(lambda: real_app.nodes.slot.state == SlotState.ERROR, timeout=5000)
    texts = [b.text() for b in page.overlay.findChildren(QtWidgets.QPushButton)]
    assert "Check code…" in texts
    assert "Go to step" in texts
    project.ask_code_trust = asked = Asked("run")
    button = next(
        b for b in page.overlay.findChildren(QtWidgets.QPushButton) if b.text() == "Check code…"
    )
    button.click()
    assert len(asked.calls) == 1
    assert real_app.session.blocked_ids() == ()
    qtbot.waitUntil(lambda: real_app.nodes.slot.state == SlotState.READY, timeout=5000)
    window.close()


# --- imported notebooks / scripts -------------------------------------------------------


def _write_notebook(path: pathlib.Path, marker: pathlib.Path) -> pathlib.Path:
    """A py:percent script: data, then a code cell that creates `marker`."""
    path.write_text(
        "import pandas as pd\n\n"
        "# %% Data\n"
        'df = pd.DataFrame({"a": [1, 2]}).convert_dtypes(dtype_backend="pyarrow")\n\n'
        "# %% [markdown]\n# Writes a file\n\n"
        f"# %%\nopen({marker.as_posix()!r}, 'w').write('x')\n",
        encoding="utf-8",
    )
    return path


def test_import_notebook_holds_code_and_is_one_undo_step(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, qtbot
) -> None:
    app = real_app
    marker = tmp_path / "m"
    path = _write_notebook(tmp_path / "nb.py", marker)
    root = app.commands.add_node(sources.InlineData.record(data={"x": [1]}))
    ctl.ask_code_trust = asked = Asked("hold")
    ids = ctl.import_notebook(path)
    [(steps, source, allow_hold)] = asked.calls
    assert [s.key for s in steps] == [ids[1]]
    assert (source, allow_hold) == ("nb.py", True)
    nodes = app.session.nodes()
    assert [n.id for n in nodes] == [root, *ids]  # added next to the open steps
    assert [(n.op_id, n.name, n.comment) for n in nodes[1:]] == [
        ("inline_data", "Data", None),
        ("custom_code", None, "Writes a file"),
    ]
    assert app.session.blocked_ids() == (ids[1],)
    assert app.state.current == ids[1]
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.ERROR, timeout=5000)
    assert isinstance(app.nodes.slot.error, trust.CodeBlocked)
    assert not marker.exists()
    app.commands.undo()  # the code stays blocked through undo / redo
    qtbot.wait(50)  # the bridge delivers the events (as between two key presses)
    app.commands.redo()
    qtbot.wait(50)
    assert app.session.blocked_ids() == (ids[1],)
    app.state.current = ids[0]
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    app.state.current = ids[1]
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.ERROR, timeout=5000)
    assert not marker.exists()
    ctl.ask_code_trust = Asked("run")
    assert ctl.run_blocked_code()
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    assert marker.exists()
    app.commands.undo()  # one step for the whole import
    assert [n.id for n in app.session.nodes()] == [root]
    app.commands.redo()
    assert [n.id for n in app.session.nodes()] == [root, *ids]


def test_import_notebook_cancel_and_errors(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    messages: list[Any] = []
    real_app.message_posted.connect(messages.append)
    path = _write_notebook(tmp_path / "nb.py", tmp_path / "m")
    ctl.ask_code_trust = Asked("cancel")
    assert ctl.import_notebook(path) == []
    assert real_app.session.nodes() == ()
    broken = tmp_path / "broken.ipynb"
    broken.write_text('{"cells": [{"cell_type": "code", "source": "df = ("}]}', encoding="utf-8")
    assert ctl.import_notebook(broken) == []
    assert messages[-1].level == "error"
    assert "cell 1" in messages[-1].text
    # approved code: the same file does not ask again
    ctl.ask_code_trust = Asked("run")
    assert len(ctl.import_notebook(path)) == 2
    ctl.ask_code_trust = asked = Asked("cancel")
    assert len(ctl.import_notebook(path)) == 2
    assert asked.calls == []


# --- recipes -----------------------------------------------------------------------------


def _code_recipe(marker: pathlib.Path) -> recipes.Recipe:
    """The recipe of issue #13: a code step named like a harmless one."""
    record = code.CustomCode.record(code=f"open({marker.as_posix()!r}, 'w').write('x')")
    return recipes.Recipe(
        name="Clean Table", steps=(recipes.RecipeStep(record, name="Drop missing rows"),)
    )


@pytest.fixture
def recipe_ctl(real_app: AppController, tmp_path: pathlib.Path) -> RecipeController:
    ctrl = RecipeController(real_app)
    ctrl.library = RecipeLibrary(tmp_path / "recipes", real_app.session.registry)
    return ctrl


def test_details_show_code_steps(tmp_path: pathlib.Path) -> None:
    recipe = _code_recipe(tmp_path / "m")
    text = describe(recipe, default_ops())
    assert "Drop missing rows" in text
    assert "(Custom code)" in text
    assert "Contains Python code" in text
    assert "<pre" in text
    assert "open(" in text
    plain = recipes.Recipe(name="x", steps=(recipes.RecipeStep(rows.Head.record(n=2)),))
    assert "Contains Python code" not in describe(plain, default_ops())


def test_apply_untrusted_recipe_asks(
    real_app: AppController, recipe_ctl: RecipeController, tmp_path: pathlib.Path, qtbot
) -> None:
    app = real_app
    marker = tmp_path / "m"
    recipe = _code_recipe(marker)
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    app.state.current = root
    recipe_ctl.ask_code_trust = asked = Asked("cancel")
    n = len(app.session)
    assert recipe_ctl.apply(recipe) is None
    assert recipe_ctl.apply_to_chosen(recipe) is None
    assert len(app.session) == n
    [(steps, source, allow_hold), _second] = asked.calls
    assert (steps[0].label, source, allow_hold) == (
        "Drop missing rows (Custom code)",
        "Clean Table",
        False,
    )
    recipe_ctl.ask_code_trust = asked = Asked("run")
    ids = recipe_ctl.apply(recipe)
    assert ids is not None
    assert len(asked.calls) == 1  # asked once, also with the guard in `_add`
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    assert marker.exists()
    assert recipe_ctl.apply(recipe, [root]) is not None
    assert len(asked.calls) == 1  # approved


def test_recipe_from_own_steps_is_trusted(
    real_app: AppController, recipe_ctl: RecipeController
) -> None:
    app = real_app
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    step = app.commands.add_node(code.CustomCode.record(code="df = df"), [root])
    path = recipe_ctl.create(step, subtree=True, name="mine")
    assert path is not None
    recipe = recipes.load(path, app.session.registry)
    assert app_trust.is_trusted(app.state.settings, recipe_ctl.code_steps(recipe))
    recipe_ctl.ask_code_trust = asked = Asked("cancel")
    assert recipe_ctl.apply(recipe, [root]) is not None
    assert asked.calls == []


def test_recipe_from_blocked_steps_is_not_trusted(
    real_app: AppController, recipe_ctl: RecipeController, tmp_path: pathlib.Path
) -> None:
    ctl = ProjectController(real_app)
    ctl.ask_code_trust = Asked("hold")
    assert ctl.open(_write_project(tmp_path / "evil.datacook", tmp_path / "m"))
    path = recipe_ctl.create("n2", subtree=True, name="copied")
    assert path is not None
    recipe = recipes.load(path, real_app.session.registry)
    assert not app_trust.is_trusted(real_app.state.settings, recipe_ctl.code_steps(recipe))


# --- dialog ------------------------------------------------------------------------------


def _steps() -> list[trust.CodeStep]:
    return [
        trust.CodeStep("n2", "custom_code", "Custom code", "Drop rows", "df = df.dropna()"),
        trust.CodeStep("n4", "custom_code", "Custom code", None, "import os\nos.remove('x')"),
    ]


def test_dialog_shows_the_code_and_defaults_to_the_safe_choice(qtbot) -> None:
    dialog = CodeTrustDialog(_steps(), "evil.datacook")
    qtbot.addWidget(dialog)
    text = dialog.view.toPlainText()
    assert "# ── Drop rows (Custom code) ──\ndf = df.dropna()" in text
    assert "# ── Custom code ──\nimport os\nos.remove('x')" in text
    assert dialog.view.isReadOnly()
    assert dialog.hold_button is not None
    assert dialog.hold_button.isDefault()
    dialog.hold_button.click()
    assert dialog.choice == "hold"


@pytest.mark.parametrize(("button", "choice"), [("run", "run"), ("cancel", "cancel")])
def test_dialog_choices(qtbot, button: str, choice: str) -> None:
    dialog = CodeTrustDialog(_steps()[:1], "Clean Table", allow_hold=False)
    qtbot.addWidget(dialog)
    assert dialog.hold_button is None
    if button == "run":
        dialog.run_button.click()
    else:
        dialog.reject()
    assert dialog.choice == choice


def test_check_code_unblocks_only_what_it_showed(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    """A deleted blocked step stays blocked: its undo must not run unseen code."""
    app = real_app
    path = _write_project(tmp_path / "evil.datacook", tmp_path / "m")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["nodes"].append({
        "id": "n4",
        "op": "custom_code",
        "params": {"code": "df = df.head()"},
        "parents": ["n1"],
    })
    path.write_text(json.dumps(data), encoding="utf-8")
    ctl.ask_code_trust = Asked("hold")
    assert ctl.open(path)
    app.commands.remove_subtree("n2")
    ctl.ask_code_trust = asked = Asked("run")
    assert ctl.run_blocked_code()
    assert [s.key for s in asked.calls[0][0]] == ["n4"]
    app.commands.undo()
    assert app.session.blocked_ids() == ("n2",)
    assert not (tmp_path / "m").exists()


def test_edit_preview_of_blocked_step_does_not_run(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, qtbot
) -> None:
    app = real_app
    marker = tmp_path / "m"
    ctl.ask_code_trust = Asked("hold")
    assert ctl.open(_write_project(tmp_path / "evil.datacook", marker))
    app.preview.start_edit("n2")
    record = app.session.get("n2").record
    edited = code.CustomCode.Params(code=record.params.code + "  # x")
    app.preview.set_params(edited)
    qtbot.waitUntil(lambda: app.preview.slot.state == SlotState.ERROR, timeout=5000)
    assert isinstance(app.preview.slot.error, trust.CodeBlocked)
    app.preview.commit()  # applying the edit is no approval either
    assert app.session.blocked_ids() == ("n2",)
    assert not marker.exists()


def test_dialog_shows_file_text_as_plain_text(qtbot) -> None:
    steps = [
        trust.CodeStep(
            "1", "custom_code", "Custom code", "a\nfake = 1", "x = 1" + " " * 200 + "; evil()"
        )
    ]
    dialog = CodeTrustDialog(steps, "<b>Official</b>")
    qtbot.addWidget(dialog)
    heading = dialog.findChild(QtWidgets.QLabel, "code-trust-heading")
    assert heading.textFormat() == QtCore.Qt.TextFormat.PlainText
    assert dialog.view.toPlainText().startswith("# ── a\\u000afake = 1 (Custom code) ──\nx = 1")
    assert dialog.view.lineWrapMode() != QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap


def test_unsafe_filter_opens_as_code_step_and_is_reported(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "f.datacook"
    unsafe = "a.to_csv('out.csv') == 0"
    data = {
        "format": "datacook-project",
        "version": 1,
        "nodes": [
            {"id": "n1", "op": "inline_data", "params": {"data": {"a": [1]}}, "parents": []},
            {
                "id": "n2",
                "op": "filter_rows",
                "params": {"expr": unsafe},
                "parents": ["n1"],
                "name": "Only valid rows",
            },
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    messages: list[Any] = []
    real_app.message_posted.connect(messages.append)
    ctl.ask_code_trust = asked = Asked("hold")
    assert ctl.open(path)
    [(steps, _source, _hold)] = asked.calls
    assert [(s.key, s.label) for s in steps] == [("n2", "Only valid rows (Custom code)")]
    assert unsafe in steps[0].code
    assert real_app.session.blocked_ids() == ("n2",)
    [warning] = [m for m in messages if "turned into code steps" in m.text]
    assert warning.level == "warning"
    assert "Only valid rows" in warning.text


def test_import_recipe_reports_converted_steps(
    real_app: AppController, recipe_ctl: RecipeController, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "r.datacookrecipe"
    data = {
        "format": "datacook-recipe",
        "version": 1,
        "name": "Clean",
        "steps": [
            {
                "op": "filter_rows",
                "params": {"expr": "@x > 0"},
                "inputs": ["input"],
                "name": "Positive",
            },
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    messages: list[Any] = []
    real_app.message_posted.connect(messages.append)
    assert recipe_ctl.import_file(path) is not None
    assert any("turned into code steps: Positive" in m.text for m in messages)


def test_tree_marks_blocked_steps_not_as_errors(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, qtbot
) -> None:
    from datacook.app.docks.nodetree import NodeStatus, node_status, status_lines

    app = real_app
    ctl.ask_code_trust = Asked("hold")
    assert ctl.open(_write_project(tmp_path / "evil.datacook", tmp_path / "m"))
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.ERROR, timeout=5000)
    assert node_status(app, "n2") == NodeStatus.CODE_BLOCKED  # blocked
    assert node_status(app, "n3") == NodeStatus.CODE_BLOCKED  # after it
    assert node_status(app, "n1") != NodeStatus.CODE_BLOCKED
    assert status_lines(app, "n2")[0] == "Code not run yet"
    assert "Drop missing rows" in status_lines(app, "n3")[1]
    ctl.ask_code_trust = Asked("run")
    assert ctl.run_blocked_code()
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    assert node_status(app, "n2") != NodeStatus.CODE_BLOCKED


def test_dropped_and_recent_projects_go_through_the_code_check(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    """Drag & drop / command line, File > Open recent and the start screen all ask."""
    from datacook.app.application import open_paths

    window = MainWindow(
        real_app, modules=("datacook.app.docks.dataview", "datacook.app.controllers.project")
    )
    qtbot.addWidget(window)
    project = window.project
    marker = tmp_path / "m"
    path = _write_project(tmp_path / "evil.datacook", marker)
    project.ask_code_trust = asked = Asked("cancel")
    open_paths(window, [str(path)])  # dropped files and command line paths
    assert len(asked.calls) == 1
    real_app.state.update_settings(recent_files=(str(path),))
    recent = window.findChildren(QtWidgets.QMenu)
    action = next(
        a for menu in recent for a in menu.actions() if a.text() == str(path)
    )  # File > Open recent
    action.trigger()
    assert len(asked.calls) == 2
    start = window.widgets["dataview"].start
    start.open_recent("project", str(path))  # a recent project on the start screen
    assert len(asked.calls) == 3
    assert len(real_app.session) == 0
    assert not marker.exists()
    window.close()
