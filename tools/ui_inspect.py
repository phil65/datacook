r"""DataCook UI inspection and screenshot harness built on `prettyqt.debugging.UIInspector`.

Captures deterministic screenshots of the full app, individual docks, named widgets or
dialogs at arbitrary window sizes, languages and UI states, and optionally dumps a widget
geometry / layout-diagnostic tree.

Examples:
    # Run the full curated visual suite (writes PNGs + manifest.json)
    uv run python tools/ui_inspect.py --scenario all --out /tmp/dc-ui

    # Capture a single state at a compact size and inspect specific docks
    uv run python tools/ui_inspect.py --scenario demo --size 1280x800 \
        --target window,nodetree,dataview,code --out /tmp/dc-ui

    # Check German layout and dump widget tree + diagnostics
    uv run python tools/ui_inspect.py --scenario edit --lang de --tree --out /tmp/dc-ui
"""

import argparse
from dataclasses import asdict
import gc
import json
import pathlib
import sys
import tempfile
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from prettyqt.debugging import CaptureInfo, LayoutWarning
    from prettyqt.qt import QtWidgets

    from datacook.app.mainwindow import MainWindow


DEFAULT_SIZE = "1400x900"
SETTLE_TIMEOUT_MS = 10_000
ALL_SCENARIOS = (
    "empty",
    "start",
    "drop",
    "demo",
    "edit",
    "edit-filter",
    "column-map",
    "custom-code",
    "ml",
    "schema",
    "schema-numeric",
    "recipes",
    "messages",
    "sort",
    "palette",
    "reader",
    "ops-browse",
    "ops-search",
    "ops-edit",
    "ops-column-menu",
    "columns-menu",
    "cell-menu",
    "code-trust",
    "agents",
    "agents-console",
    "agent-setup",
    "agent-chat",
    "agent-history",
    "plots-backends",
    "forms",
    "groups",
    "groups-time",
)
EMPTY_SCENARIOS = ("empty", "start", "drop")
"""Scenarios that start without the demo project (start screen)."""
RECENT_DEMO = ("fill_missing", "sort_rows", "filter_rows", "groupby_aggregate")
"""Recently used ops shown in the `ops-*` scenarios."""


def _apply_dark_palette(qapp: QtWidgets.QApplication) -> None:
    """Apply a standard dark Fusion palette to test dark-mode contrast."""
    from prettyqt.qt import QtGui

    qapp.setStyle("Fusion")
    pal = QtGui.QPalette()
    cr = QtGui.QPalette.ColorRole
    cg = QtGui.QPalette.ColorGroup
    pal.setColor(cr.Window, QtGui.QColor(43, 45, 48))
    pal.setColor(cr.WindowText, QtGui.QColor(225, 227, 230))
    pal.setColor(cr.Base, QtGui.QColor(30, 31, 34))
    pal.setColor(cr.AlternateBase, QtGui.QColor(38, 40, 44))
    pal.setColor(cr.ToolTipBase, QtGui.QColor(43, 45, 48))
    pal.setColor(cr.ToolTipText, QtGui.QColor(225, 227, 230))
    pal.setColor(cr.Text, QtGui.QColor(225, 227, 230))
    pal.setColor(cr.PlaceholderText, QtGui.QColor(145, 150, 160))
    pal.setColor(cr.Button, QtGui.QColor(53, 56, 61))
    pal.setColor(cr.ButtonText, QtGui.QColor(225, 227, 230))
    pal.setColor(cr.Mid, QtGui.QColor(78, 82, 90))
    pal.setColor(cr.Midlight, QtGui.QColor(60, 63, 69))
    pal.setColor(cr.Dark, QtGui.QColor(28, 30, 33))
    pal.setColor(cr.Highlight, QtGui.QColor(53, 116, 240))
    pal.setColor(cr.HighlightedText, QtGui.QColor(255, 255, 255))
    pal.setColor(cg.Disabled, cr.WindowText, QtGui.QColor(120, 125, 134))
    pal.setColor(cg.Disabled, cr.Text, QtGui.QColor(120, 125, 134))
    pal.setColor(cg.Disabled, cr.ButtonText, QtGui.QColor(120, 125, 134))
    qapp.setPalette(pal)


def _parse_size(spec: str) -> tuple[int, int]:
    w_str, sep, h_str = spec.lower().partition("x")
    if not sep:
        msg = f"invalid size {spec!r}, expected WxH (e.g. 1400x900)"
        raise argparse.ArgumentTypeError(msg)
    return int(w_str), int(h_str)


def wait_settled(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    *,
    expect_preview: bool = False,
    timeout_ms: int = SETTLE_TIMEOUT_MS,
) -> None:
    """Process Qt events until async compute/preview/view jobs finish and layouts settle."""
    from prettyqt.debugging import pump, wait_until

    from datacook.app.slots import SlotState

    app = window.app
    busy = (SlotState.LOADING, SlotState.STALE)

    def idle() -> bool:
        node_busy = app.nodes.slot.state in busy
        preview_busy = expect_preview and app.preview.slot.state in busy
        return not node_busy and not preview_busy and not app.jobs.running_ids()

    wait_until(idle, timeout_ms=timeout_ms, app=qapp)
    pump(qapp, 80)
    window.repaint()
    pump(qapp, 20)


def _build_demo_workspace(tmp_dir: pathlib.Path, rows: int = 2_000) -> pathlib.Path:
    """Write a fast demo dataset + project into `tmp_dir` and return the project path."""
    tools_dir = str(pathlib.Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import demo_data  # ty: ignore[unresolved-import]

    from datacook.engine import project

    demo_data.stores().to_csv(tmp_dir / "stores.csv", index=False)
    demo_data.sales(rows).to_parquet(tmp_dir / "sales.parquet", index=False)
    project_path = tmp_dir / "demo.datacook"
    with demo_data.demo_project(tmp_dir) as session:
        project.save(session, project_path)
    return project_path


def _find_node(window: MainWindow, selector: str) -> str | None:
    nodes = window.app.session.nodes()
    if selector.isdigit():
        idx = int(selector)
        return nodes[idx].id if 0 <= idx < len(nodes) else None
    needle = selector.lower()
    for node in nodes:
        if node.id == selector or (node.name and node.name.lower() == needle):
            return node.id
    for node in nodes:
        if node.name and needle in node.name.lower():
            return node.id
    return None


def _raise_dock(window: MainWindow, dock_id: str) -> None:
    dock = window.docks.get(dock_id)
    if dock is not None:
        dock.show()
        dock.raise_()


CODE_STEPS = (
    (
        "Drop test orders",
        '# orders from the test shop have ids above 900000\ndf = df[df["order_id"] < 900_000]',
    ),
    (
        "Fix region names",
        (
            "import re\n\n\ndef clean(name):\n"
            '    return re.sub(r"\\s+", " ", str(name)).strip().title()\n\n\n'
            'df["region"] = df["region"].map(clean)'
        ),
    ),
)
"""Custom code steps the `code-trust` scenario adds to the demo project file."""


def _code_trust_scenario(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    demo_dir: pathlib.Path,
    out_dir: pathlib.Path,
    captures: list[CaptureInfo],
    warnings: list[LayoutWarning],
    dump_tree: bool,
) -> None:
    """A project file with custom code: the trust dialog, then "open without running"."""
    from prettyqt.debugging import capture, inspect_tree, pump

    from datacook.app.docks.recipes import RecipeController
    from datacook.app.widgets.codetrust import CodeTrustDialog
    from datacook.engine import project

    app = window.app
    data = project.to_dict(app.session)  # the demo project opened before
    parent = _find_node(window, "Without returns") or data["nodes"][-1]["id"]
    for i, (name, code) in enumerate(CODE_STEPS):
        node = {"id": f"code{i}", "op": "custom_code", "params": {"code": code}}
        data["nodes"].append({**node, "parents": [parent], "name": name, "comment": None})
        parent = node["id"]
    path = demo_dir / "shared.datacook"
    path.write_text(json.dumps(data), encoding="utf-8")

    def show_dialog(steps: Any, source: str, allow_hold: bool) -> str:
        dialog = CodeTrustDialog(steps, source, allow_hold=allow_hold, parent=window)
        dialog.show()
        pump(qapp, 80)
        captures.append(
            capture(
                dialog, out_dir / "code-trust_dialog.png", scenario="code-trust", target="dialog"
            )
        )
        if dump_tree:
            lines, found = inspect_tree(dialog)
            print("\n=== Widget tree: code-trust (CodeTrustDialog) ===")
            print("\n".join(lines))
            warnings.extend(found)
        dialog.close()
        dialog.deleteLater()
        return "hold"

    assert window.project is not None
    window.project.ask_code_trust = show_dialog  # ty: ignore[unresolved-attribute]
    app.commands.set_clean()
    window.project.open(path)
    wait_settled(qapp, window)
    assert isinstance(window.recipes, RecipeController)
    window.recipes.create("code0", subtree=True, name="Clean shared orders")
    _raise_dock(window, "recipes")
    app.state.current = "code1"
    wait_settled(qapp, window)


PLOT_BACKEND_CASES = {
    "line": ("line", {"x": "timestamp", "y": ["unit_price"]}),
    "scatter": ("scatter", {"x": "unit_price", "y": "quantity", "color": "category"}),
    "histogram": ("histogram", {"column": "unit_price", "bins": 60}),
    "bar": ("bar", {"x": "product", "y": "quantity", "agg": "sum"}),
    "box": ("box", {"column": "unit_price", "by": "category"}),
    "heatmap": ("heatmap", {"x": "region", "y": "category", "value": "unit_price", "agg": "mean"}),
}


FORM_WIDTH = 440
"""Width of the op forms of the `forms` scenario (about the Operations dock's)."""


def _expand_sections(widget: QtWidgets.QWidget) -> None:
    """Open every collapsible section of the forms inside `widget` (arrow tool buttons)."""
    from prettyqt.qt import QtCore, QtWidgets

    for button in widget.findChildren(QtWidgets.QToolButton):
        if button.isCheckable() and button.arrowType() != QtCore.Qt.ArrowType.NoArrow:
            button.setChecked(True)


def _form_summary(form: Any) -> list[str]:
    """One line per field: editor class (inner one of an optional editor), section path."""
    from prettyqt.qt import QtWidgets

    lines = []
    for name in form.get_model().model_fields:
        try:
            editor = form.get_editor(name)
        except KeyError:
            continue
        inner = getattr(editor, "editor", None)
        kind = type(editor).__name__
        if isinstance(inner, QtWidgets.QWidget):
            kind = f"{kind}({type(inner).__name__})"
        sections = []
        parent = editor.parentWidget()
        while parent is not None and parent is not form:
            sections.extend(
                button.text()
                for button in parent.findChildren(QtWidgets.QToolButton)
                if button.parentWidget() is parent and button.isCheckable()
            )
            parent = parent.parentWidget()
        lines.append(f"  {name}: {kind} [{' > '.join(reversed(sections))}]")
    return lines


def _forms_scenario(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    out_dir: pathlib.Path,
    captures: list[CaptureInfo],
) -> None:
    """Every params form with its sections open: readers, writers (export) and ops.

    Writes `forms/<reader|writer|op>_<id>.png` and `forms/forms.txt` (each form's fields:
    editor class and section), for before / after comparisons of form changes.
    """
    from prettyqt.debugging import capture, pump

    from datacook import i18n
    from datacook.app.controllers.project import _WriterParamsDialog
    from datacook.app.widgets.columnchooser import form_factories
    from datacook.app.widgets.paramsform import ParamsForm
    from datacook.app.widgets.readerdialog import ReaderDialog

    forms_dir = out_dir / "forms"
    forms_dir.mkdir(parents=True, exist_ok=True)
    summary: list[str] = []
    node = window.app.state.current
    summary_of = window.app.session.summary(node) if node is not None else None
    columns = [c.name for c in summary_of.columns] if summary_of is not None else ["a", "b"]

    def shoot(widget: QtWidgets.QWidget, form: Any, name: str, width: int) -> None:
        widget.show()
        _expand_sections(widget)
        pump(qapp, 30)
        height = min(max(form.sizeHint().height() + 140, 300), 2400)
        widget.resize(width, height)
        pump(qapp, 60)
        captures.append(capture(widget, forms_dir / f"{name}.png", scenario="forms", target=name))
        summary.append(name)
        summary.extend(_form_summary(form))
        widget.close()
        widget.deleteLater()
        pump(qapp, 10)

    registry = window.app.session.registry
    for op in registry:
        if op.n_inputs == 0 and op.Params.model_fields:
            dialog = ReaderDialog(window.app, op, None, window)
            shoot(dialog, dialog.form, f"reader_{op.id}", 980)  # closing it stops its jobs
    assert window.project is not None
    for writer in window.project.formats.writers:
        if writer.Params.model_fields:
            wdialog = _WriterParamsDialog(writer.Params, title=str(writer.title), parent=window)
            shoot(wdialog, wdialog.form, f"writer_{writer.id}", 520)
    for op in registry:
        if op.n_inputs == 0 or not op.Params.model_fields:
            continue
        form = ParamsForm(
            op.Params,
            widget_factories=form_factories(lambda _i: columns),
            translate=i18n.translate,
        )
        form.configure_layout(
            margins=(0, 4, 2, 4), vertical_spacing=8, horizontal_spacing=10, wrap_long_rows=True
        )
        shoot(form, form, f"op_{op.id}", FORM_WIDTH)
    (forms_dir / "forms.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")


def _plot_backends_scenario(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    out_dir: pathlib.Path,
    captures: list[CaptureInfo],
) -> None:
    """The same plots in both renderers of the Plot dock: `plots-backends_<kind>_<id>.png`.

    fastplotlib needs a GPU adapter (`plotbackends.probe_gpu`); without one only the
    pyqtgraph shots are written.
    """
    from prettyqt.debugging import capture, wait_until

    from datacook.app.docks.plots import PlotDock
    from datacook.app.widgets import plotbackends

    if (nid := _find_node(window, "With stores")) is not None:
        window.app.state.current = nid
        wait_settled(qapp, window)
    _raise_dock(window, "plots")
    dock = window.widgets["plots"]
    assert isinstance(dock, PlotDock)
    dock.follow.setChecked(False)
    backends = ["pyqtgraph"]
    try:
        print(f"GPU: {plotbackends.probe_gpu().label()}")
        backends.append("fastplotlib")
    except plotbackends.GpuUnavailableError as e:
        print(f"no fastplotlib shots: {e}")
    for backend in backends:
        dock.set_backend(backend)
        for name, (kind, params) in PLOT_BACKEND_CASES.items():
            dock.set_kind(kind)
            dock.set_params(**params)

            def drawn(backend: str = backend) -> bool:
                data = dock.view.data if dock.view is not None else None
                return dock.active_backend().id == backend and data is not None

            wait_until(drawn, timeout_ms=60_000, app=qapp)
            wait_settled(qapp, window)
            if dock.view is not None:
                dock.view.grab_image()  # rendered now (GPU: the frame after the layout)
            path = out_dir / f"plots-backends_{name}_{backend}.png"
            captures.append(
                capture(window.docks["plots"], path, scenario="plots-backends", target="plots")
            )
            print(f"saved {path} ({dock.status.text()})")


def _agents_console_scenario(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    out_dir: pathlib.Path,
    captures: list[CaptureInfo],
) -> None:
    """An agent sends a step to the Console dock and runs code there (marked `# agent`)."""
    import asyncio
    import threading

    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport
    from prettyqt.debugging import capture, pump, wait_until

    from datacook.app.agentserver import AgentIndicator

    indicator = window.widgets["agents"]
    assert isinstance(indicator, AgentIndicator)
    server = indicator.server
    window.app.state.update_settings(agent_port=0)
    server.start()
    if (nid := _find_node(window, "Units per region")) is not None:
        window.app.state.current = nid
        wait_settled(qapp, window)

    async def agent() -> None:
        headers = {"Authorization": f"Bearer {server.token}"}
        async with Client(StreamableHttpTransport(server.url, headers=headers)) as client:
            await client.call_tool("console_send", {})
            code = "share = df.units / df.units.sum()\ndf.assign(share=share.round(3)).head(4)"
            await client.call_tool("console_run", {"code": code})

    thread = threading.Thread(target=lambda: asyncio.run(agent()))
    thread.start()
    wait_until(lambda: not thread.is_alive(), timeout_ms=60_000, app=qapp)
    wait_settled(qapp, window)
    from prettyqt.qt import QtCore

    dock = window.docks["console"]
    window.resizeDocks([dock], [420], QtCore.Qt.Orientation.Vertical)  # the whole agent cell
    pump(qapp, 150)
    captures.append(
        capture(
            window,
            out_dir / "agents-console_window.png",
            scenario="agents-console",
            target="window",
        )
    )
    server.stop()


def _agents_scenario(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    out_dir: pathlib.Path,
    captures: list[CaptureInfo],
    all_warnings: list[LayoutWarning],
    dump_tree: bool,
) -> None:
    """File > Serve to agents: an agent (HTTP client on a thread) adds a step; the dialog."""
    import asyncio
    import threading

    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport
    from prettyqt.debugging import capture, inspect_tree, pump, wait_until

    from datacook.app.agentserver import AgentIndicator

    indicator = window.widgets["agents"]
    assert isinstance(indicator, AgentIndicator)
    server = indicator.server
    window.app.state.update_settings(agent_port=0)
    server.start()
    if (nid := _find_node(window, "Best first")) is not None:
        window.app.state.current = nid
        wait_settled(qapp, window)

    async def agent() -> None:
        headers = {"Authorization": f"Bearer {server.token}"}
        async with Client(StreamableHttpTransport(server.url, headers=headers)) as client:
            step = {"op": "head", "params": {"n": 5}, "name": "Top 5"}
            await client.call_tool("batch", {"steps": [step]})

    thread = threading.Thread(target=lambda: asyncio.run(agent()))
    thread.start()
    wait_until(lambda: not thread.is_alive(), timeout_ms=SETTLE_TIMEOUT_MS, app=qapp)
    wait_settled(qapp, window)
    dialog = indicator.show_dialog()
    pump(qapp, 80)
    captures.append(
        capture(window, out_dir / "agents_window.png", scenario="agents", target="window")
    )
    captures.append(
        capture(dialog, out_dir / "agents_dialog.png", scenario="agents", target="dialog")
    )
    if dump_tree:
        lines, warnings = inspect_tree(dialog)
        print("\n=== Widget tree: agents (AgentDialog) ===")
        print("\n".join(lines))
        all_warnings.extend(warnings)
    dialog.close()
    server.stop()


FAKE_AGENT = pathlib.Path(__file__).resolve().parents[1] / "tests" / "app" / "fake_acp_agent.py"
FAKE_STEPS = [
    {"op": "filter_rows", "params": {"expr": "quantity > 2"}, "name": "Big orders"},
    {
        "op": "groupby_aggregate",
        "params": {"by": ["region"], "aggregations": [{"column": "quantity", "func": "sum"}]},
        "name": "Quantity per region",
    },
]


def _agent_setup_scenario(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    out_dir: pathlib.Path,
    captures: list[CaptureInfo],
    all_warnings: list[LayoutWarning],
    dump_tree: bool,
) -> None:
    """The agent dock's setup dialog (the real ACP registry) and the custom agent dialog."""
    from prettyqt.debugging import capture, inspect_tree, pump, wait_until

    from datacook.app.agentchat import AgentChat
    from datacook.app.agentconfig import AgentEnvPolicy, CustomAgent
    from datacook.app.widgets.agentsetup import AgentSetupDialog, CustomAgentDialog

    mine = CustomAgent(name="agentpool", command=("agentpool", "serve-acp", "agents.yml"))
    own_login = AgentEnvPolicy(own_login=True)
    window.app.state.update_settings(
        custom_agents={"agentpool": mine},
        agent_env={"registry:claude-acp": own_login, "custom:agentpool": own_login},
    )
    _raise_dock(window, "agentchat")
    dock = window.widgets["agentchat"]
    assert isinstance(dock, AgentChat)
    pump(qapp, 80)
    captures.append(
        capture(dock, out_dir / "agent-setup_dock.png", scenario="agent-setup", target="dock")
    )
    dialog = dock.show_setup()
    assert isinstance(dialog, AgentSetupDialog)
    wait_until(lambda: not dialog._loading, timeout_ms=30_000, app=qapp)
    dialog.select("registry:claude-acp") or dialog.select("custom:agentpool")
    pump(qapp, 80)
    captures.append(
        capture(dialog, out_dir / "agent-setup_dialog.png", scenario="agent-setup", target="dialog")
    )
    if dump_tree:
        lines, warnings = inspect_tree(dialog)
        print("\n=== Widget tree: agent-setup (AgentSetupDialog) ===")
        print("\n".join(lines))
        all_warnings.extend(warnings)
    custom = CustomAgentDialog(mine, dialog)
    custom.env.setPlainText("OPENAI_API_KEY=${OPENAI_API_KEY}")
    custom.show()
    pump(qapp, 80)
    captures.append(
        capture(custom, out_dir / "agent-setup_custom.png", scenario="agent-setup", target="custom")
    )
    custom.close()
    dialog.close()


def _agent_chat_scenario(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    out_dir: pathlib.Path,
    captures: list[CaptureInfo],
    all_warnings: list[LayoutWarning],
    dump_tree: bool,
) -> None:
    """The agent dock with the scripted fake agent: a message, a permission, a Keep/Undo card."""
    from prettyqt.custom_widgets.chat import PermissionCard
    from prettyqt.debugging import capture, inspect_tree, pump, wait_until
    from prettyqt.qt import QtCore

    from datacook.app.agentchat import AgentChat
    from datacook.app.agentconfig import CustomAgent

    agent = CustomAgent(
        name="Fake agent",
        command=(sys.executable, str(FAKE_AGENT)),
        env={"FAKE_AGENT_STEPS": json.dumps(FAKE_STEPS)},
    )
    window.app.state.update_settings(agent="custom:fake", custom_agents={"fake": agent})
    if (nid := _find_node(window, "With stores")) is not None:
        window.app.state.current = nid
        wait_settled(qapp, window)
    _raise_dock(window, "agentchat")
    dock = window.widgets["agentchat"]
    assert isinstance(dock, AgentChat)
    chat, controller = dock.chat, dock.controller

    def send(text: str) -> None:
        chat.input.set_text(text)
        chat.input.submit()

    def idle() -> bool:
        return controller.phase == "session" and chat.get_state() == "idle"

    send("hello")
    wait_until(idle, timeout_ms=60_000, app=qapp)
    send("group")

    def permission() -> PermissionCard | None:
        for entry in chat.view.get_ids():
            if isinstance(card := chat.view.get_widget(entry), PermissionCard):
                return card
        return None

    wait_until(lambda: permission() is not None, timeout_ms=60_000, app=qapp)
    pump(qapp, 120)
    captures.append(
        capture(dock, out_dir / "agent-chat_permission.png", scenario="agent-chat", target="dock")
    )
    card = permission()
    assert card is not None
    card.select("allow")
    wait_until(lambda: bool(controller.cards) and idle(), timeout_ms=60_000, app=qapp)
    wait_settled(qapp, window)
    chat.view.scroll_to_bottom()
    pump(qapp, 150)
    captures.append(
        capture(window, out_dir / "agent-chat_window.png", scenario="agent-chat", target="window")
    )
    captures.append(
        capture(dock, out_dir / "agent-chat_dock.png", scenario="agent-chat", target="dock")
    )
    if dump_tree:
        lines, warnings = inspect_tree(dock)
        print("\n=== Widget tree: agent-chat (AgentChat) ===")
        print("\n".join(lines))
        all_warnings.extend(warnings)
    qdock = window.docks["agentchat"]
    window.resizeDocks([qdock], [250], QtCore.Qt.Orientation.Horizontal)
    pump(qapp, 200)
    chat.view.flush()
    chat.view.scroll_to_bottom()
    pump(qapp, 100)
    captures.append(
        capture(dock, out_dir / "agent-chat_narrow.png", scenario="agent-chat", target="narrow")
    )


def _agent_history_scenario(
    qapp: QtWidgets.QApplication,
    window: MainWindow,
    out_dir: pathlib.Path,
    captures: list[CaptureInfo],
    all_warnings: list[LayoutWarning],
    dump_tree: bool,
) -> None:
    """The agent dock's turn card, History menu, continued and read-only conversations.

    One card for a turn of two batches (partly undone), the History menu, a continued
    conversation and one shown read-only (another agent's).
    """
    from prettyqt.debugging import capture, inspect_tree, pump, wait_until
    from prettyqt.qt import QtCore

    from datacook.app import agenthistory
    from datacook.app.agentchat import AgentChat, HistorySeparator
    from datacook.app.agentconfig import CustomAgent

    work = pathlib.Path(tempfile.mkdtemp(prefix="dc-agent-history-"))
    agent = CustomAgent(
        name="Fake agent",
        command=(sys.executable, str(FAKE_AGENT)),
        env={
            "FAKE_AGENT_STEPS": json.dumps(FAKE_STEPS),
            "FAKE_AGENT_STORE": str(work / "sessions.json"),
        },
    )
    window.app.state.update_settings(agent="custom:fake", custom_agents={"fake": agent})
    if (nid := _find_node(window, "With stores")) is not None:
        window.app.state.current = nid
        wait_settled(qapp, window)
    _raise_dock(window, "agentchat")
    dock = window.widgets["agentchat"]
    assert isinstance(dock, AgentChat)
    chat, controller = dock.chat, dock.controller
    controller.history = agenthistory.HistoryStore(work / "history")

    def send(text: str) -> None:
        chat.input.set_text(text)
        chat.input.submit()

    def idle() -> bool:
        return controller.phase == "session" and chat.get_state() == "idle"

    def separators() -> int:
        return sum(
            isinstance(getattr(chat.view.get_widget(i), "widget", None), HistorySeparator)
            for i in chat.view.get_ids()
        )

    def shot(widget: QtWidgets.QWidget, name: str) -> None:
        chat.view.flush()
        chat.view.scroll_to_bottom()
        pump(qapp, 150)
        path = out_dir / f"agent-history_{name}.png"
        captures.append(capture(widget, path, scenario="agent-history", target=name))

    send("hello")
    wait_until(idle, timeout_ms=60_000, app=qapp)
    send("multi")
    wait_until(lambda: bool(controller.cards) and idle(), timeout_ms=60_000, app=qapp)
    wait_settled(qapp, window)
    window.app.commands.undo()  # Edit > Undo: the turn's last batch only
    wait_settled(qapp, window)
    shot(dock, "turn")
    if dump_tree:
        lines, warnings = inspect_tree(dock)
        print("\n=== Widget tree: agent-history (AgentChat) ===")
        print("\n".join(lines))
        all_warnings.extend(warnings)

    controller.new_chat()
    send("hello")
    wait_until(idle, timeout_ms=60_000, app=qapp)
    controller.new_chat()
    menu = dock.history_menu
    menu.popup(dock.history_button.mapToGlobal(QtCore.QPoint(0, dock.history_button.height())))
    pump(qapp, 200)
    captures.append(
        capture(menu, out_dir / "agent-history_menu.png", scenario="agent-history", target="menu")
    )
    menu.hide()

    older = controller.conversations()[-1]  # the first one: hello + the two-step turn
    controller.open_conversation(older)
    wait_until(lambda: separators() > 0 and idle(), timeout_ms=60_000, app=qapp)
    shot(dock, "continued")

    other = controller.conversations()[0].model_copy(
        update={"agent": "registry:other", "agent_name": "Other agent"}
    )
    controller.open_conversation(other)
    shot(dock, "readonly")


def _make_window(
    *,
    width: int,
    height: int,
    language: str,
    recipe_dir: pathlib.Path,
) -> MainWindow:
    from datacook.app.application import set_language
    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.app.settings import AppSettings

    settings = AppSettings(
        selection_debounce_ms=0,
        preview_debounce_ms=0,
        preview_rows=80,
        language=language,
        recipe_folder=str(recipe_dir),
    )
    app = AppController(settings=settings)
    set_language(app, language)
    window = MainWindow(app)
    if window.project is not None:
        window.project.ask_save_changes = lambda: "discard"  # ty: ignore[unresolved-attribute]
    window.resize(width, height)
    window.show()
    return window


def _run_scenario(
    qapp: QtWidgets.QApplication,
    scenario: str,
    *,
    width: int,
    height: int,
    language: str,
    out_dir: pathlib.Path,
    targets: list[str],
    demo_dir: pathlib.Path,
    project_path: pathlib.Path,
    dock_to_raise: str | None = None,
    select_step: str | None = None,
    select_column: str | None = None,
    sort_spec: str | None = None,
    trigger_edit: bool = False,
    add_op: str | None = None,
    palette_query: str | None = None,
    dump_tree: bool = False,
) -> tuple[list[CaptureInfo], list[LayoutWarning]]:
    from prettyqt.debugging import UIInspector, capture, inspect_tree, pump, wait_until
    from prettyqt.qt import QtCore, QtWidgets

    from datacook.app.actions import OpActions
    from datacook.app.controllers.project import ProjectController
    from datacook.app.docks.recipes import RecipeController
    from datacook.app.state import SortSpec
    from datacook.app.widgets.readerdialog import ReaderDialog
    from datacook.engine.ops import rows as row_ops

    captures: list[CaptureInfo] = []
    all_warnings: list[LayoutWarning] = []

    with tempfile.TemporaryDirectory(prefix="dc-recipes-") as recipe_tmp:
        window = _make_window(
            width=width,
            height=height,
            language=language,
            recipe_dir=pathlib.Path(recipe_tmp),
        )
        inspector = UIInspector(window, out_dir=out_dir, app=qapp)
        try:
            wait_settled(qapp, window)

            if scenario not in EMPTY_SCENARIOS:
                assert isinstance(window.project, ProjectController)
                window.project.open(project_path)
                wait_settled(qapp, window)

            if scenario == "demo":
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                for name in ("Best first", "First 1000"):
                    if (nid := _find_node(window, name)) is not None:
                        window.app.session.materialize(nid)
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                wait_settled(qapp, window)

            elif scenario == "edit":
                if (nid := _find_node(window, "Units per region")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                if (ops := window.findChild(OpActions, "op-actions")) is not None:
                    ops.edit_current()
                _raise_dock(window, "params")
                wait_settled(qapp, window, expect_preview=True)

            elif scenario == "edit-filter":
                if (nid := _find_node(window, "Without returns")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                if (ops := window.findChild(OpActions, "op-actions")) is not None:
                    ops.edit_current()
                _raise_dock(window, "params")
                wait_settled(qapp, window, expect_preview=True)

            elif scenario == "column-map":
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                if (ops := window.findChild(OpActions, "op-actions")) is not None:
                    ops.start("rename_columns")
                _raise_dock(window, "params")
                wait_settled(qapp, window, expect_preview=True)

            elif scenario == "custom-code":
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                if (ops := window.findChild(OpActions, "op-actions")) is not None:
                    ops.start("custom_code")
                _raise_dock(window, "params")
                wait_settled(qapp, window, expect_preview=True)

            elif scenario == "ml":
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                if (ops := window.findChild(OpActions, "op-actions")) is not None:
                    ops.start("cluster")
                _raise_dock(window, "params")
                wait_settled(qapp, window, expect_preview=True)

            elif scenario in ("groups", "groups-time"):
                from datacook.app.docks.groups import GROUPS_SLOT, GroupsDock

                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                _raise_dock(window, "groups")
                dock = window.widgets["groups"]
                assert isinstance(dock, GroupsDock)
                if scenario == "groups":
                    dock.set_options(
                        by=["region", "category"],
                        time_column="timestamp",
                        stats_column="unit_price",
                        corr_column="quantity",
                    )
                else:
                    dock.set_options(
                        by=["region"],
                        time_column="timestamp",
                        window="1MS",
                        stats_column="quantity",
                    )
                jobs = window.app.jobs
                wait_until(lambda: not jobs.is_running(GROUPS_SLOT), app=qapp)
                dock.select_rows([0, 2])
                dock.update_marks()  # the rows of the selected groups in the data view
                wait_until(lambda: not jobs.is_running("group-marks"), app=qapp)
                wait_settled(qapp, window)

            elif scenario == "schema":
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                _raise_dock(window, "schema")
                window.app.state.column = "category"
                wait_settled(qapp, window)

            elif scenario == "schema-numeric":
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                _raise_dock(window, "schema")
                window.app.state.column = "unit_price"
                wait_settled(qapp, window)

            elif scenario == "sort":
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                window.app.state.sort = SortSpec("unit_price", descending=True)
                wait_settled(qapp, window)

            elif scenario == "recipes":
                assert isinstance(window.recipes, RecipeController)
                if (nid := _find_node(window, "Without returns")) is not None:
                    window.recipes.create(
                        nid,
                        subtree=False,
                        name="Import clean orders",
                        description="Loads sales parquet, fills missing discounts, drops returns.",
                    )
                if (nid := _find_node(window, "Top discounts")) is not None:
                    window.recipes.create(
                        nid,
                        subtree=True,
                        name="Top 1000 discounts",
                        description="Sorts by discount & price and keeps top 1,000 rows.",
                    )
                _raise_dock(window, "recipes")
                wait_settled(qapp, window)

            elif scenario == "messages":
                if (nid := _find_node(window, "Without returns")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                    bad = window.app.commands.add_node(
                        row_ops.FilterRows.record(expr="missing_column > 0"),
                        [nid],
                        name="Broken filter",
                    )
                    window.app.notify("Loaded demo project successfully", "info", nid)
                    window.app.notify("Column 'discount' had 8% missing values", "warning", nid)
                    window.app.state.current = bad
                _raise_dock(window, "messages")
                wait_settled(qapp, window)

            elif scenario == "palette":
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                if (ops := window.findChild(OpActions, "op-actions")) is not None:
                    ops.show_palette()
                    pump(qapp, 60)
                    if edits := ops.palette.findChildren(QtWidgets.QLineEdit):
                        edits[0].setText(palette_query if palette_query is not None else "sort")
                pump(qapp, 80)

            elif scenario in ("ops-browse", "ops-search", "ops-edit"):
                from datacook.app.docks.params import ParamsPanel

                window.app.state.update_settings(recent_ops=RECENT_DEMO)
                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                _raise_dock(window, "params")
                panel = window.widgets["params"]
                assert isinstance(panel, ParamsPanel)
                if (text_group := panel.browser.group_row("text")) is not None:
                    text_group.setExpanded(True)
                if scenario == "ops-search":
                    panel.browser.focus_search()
                    panel.browser.search.setText("missing")
                elif scenario == "ops-edit":
                    panel.browser.activate("fill_missing")
                    wait_settled(qapp, window, expect_preview=True)
                    if panel.flash is not None:
                        panel.flash.stop()
                pump(qapp, 80)

            elif scenario in ("ops-column-menu", "columns-menu"):
                from prettyqt.qt import QtGui

                from datacook.app.docks.dataview import DataView
                from datacook.app.docks.schema import SchemaWidget

                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                if scenario == "ops-column-menu":  # the data view's column header
                    _raise_dock(window, "params")
                    view = window.widgets["dataview"]
                    assert isinstance(view, DataView)
                    header = view.page.viewer.table_columns
                    position = view.page.column_position("city") or 0
                    x = header.columnViewportPosition(position) + 20
                    at = header.viewport().mapToGlobal(QtCore.QPoint(x, header.height() // 2))
                    menu = view.header_menu("city", "node")
                else:  # a row of the Columns dock's list
                    _raise_dock(window, "schema")
                    pump(qapp, 60)
                    columns = window.widgets["schema"]
                    assert isinstance(columns, SchemaWidget)
                    window.app.state.column = "city"  # selects and scrolls to its row
                    pump(qapp, 60)
                    row = next(
                        r
                        for r in range(columns.model.rowCount())
                        if columns.model.column(r).name == "city"
                    )
                    rect = columns.table.visualRect(columns.model.index(row, 0))
                    at = columns.table.viewport().mapToGlobal(rect.center())
                    column_menu = columns.column_menu("city")
                    assert column_menu is not None
                    menu = column_menu
                menu.popup(at)
                pump(qapp, 60)
                sub_action = next(a for a in menu.actions() if a.menu() is not None)
                menu.setActiveAction(sub_action)
                sub = sub_action.menu()
                assert sub is not None
                sub.popup(menu.mapToGlobal(menu.actionGeometry(sub_action).topRight()))
                pump(qapp, 60)
                text_action = next(
                    a for a in sub.actions() if a.menu() is not None and "Text" in a.text()
                )
                sub.setActiveAction(text_action)
                inner = text_action.menu()
                assert inner is not None
                inner.popup(sub.mapToGlobal(sub.actionGeometry(text_action).topRight()))
                pump(qapp, 80)
                shot = window.grab()
                painter = QtGui.QPainter(shot)
                for popup in (menu, sub, inner):
                    painter.drawPixmap(window.mapFromGlobal(popup.pos()), popup.grab())
                painter.end()
                path = out_dir / f"{scenario}_window.png"
                shot.save(str(path))
                print(f"saved {path}")
                for popup in (inner, sub, menu):
                    popup.close()
                return captures, all_warnings

            elif scenario == "cell-menu":  # right click on a cell: one shot per column kind
                from prettyqt.qt import QtGui

                from datacook.app.docks.dataview import DataView

                if (nid := _find_node(window, "With stores")) is not None:
                    window.app.state.current = nid
                    wait_settled(qapp, window)
                view = window.widgets["dataview"]
                assert isinstance(view, DataView)
                table = view.page.viewer.table_data
                for kind, column in (
                    ("number", "unit_price"),
                    ("text", "city"),
                    ("date", "timestamp"),
                    ("category", "product"),
                ):
                    position = view.page.column_position(column)
                    assert position is not None, column
                    index = table.model().index(2, position)
                    table.scrollTo(index)
                    table.setCurrentIndex(index)
                    pump(qapp, 60)
                    cell_menu = view.cell_menu(2, position)
                    assert cell_menu is not None
                    rect = table.visualRect(index)
                    cell_menu.popup(table.viewport().mapToGlobal(rect.center()))
                    pump(qapp, 80)
                    shot = window.grab()
                    painter = QtGui.QPainter(shot)
                    painter.drawPixmap(window.mapFromGlobal(cell_menu.pos()), cell_menu.grab())
                    painter.end()
                    path = out_dir / f"{scenario}-{kind}_window.png"
                    shot.save(str(path))
                    print(f"saved {path}")
                    cell_menu.close()
                    cell_menu.deleteLater()
                return captures, all_warnings

            elif scenario == "start":  # the start screen with recent files (one missing)
                window.app.state.update_settings(
                    recent_files=(str(project_path), str(demo_dir / "old" / "gone.datacook")),
                    recent_data_files=(
                        str(demo_dir / "stores.csv"),
                        str(demo_dir / "sales.parquet"),
                    ),
                )
                wait_settled(qapp, window)

            elif scenario == "drop":  # stores.csv dropped from the file manager
                from prettyqt.qt import QtGui

                assert isinstance(window.project, ProjectController)

                def run_dialog(dialog: QtWidgets.QDialog) -> bool:
                    assert isinstance(dialog, ReaderDialog)
                    dialog.show()
                    wait_until(
                        lambda: dialog.viewer.holder.df is not None,
                        timeout_ms=SETTLE_TIMEOUT_MS,
                        app=qapp,
                    )
                    pump(qapp, 80)
                    captures.append(
                        capture(
                            dialog,
                            out_dir / f"{scenario}_dialog.png",
                            scenario=scenario,
                            target="dialog",
                        )
                    )
                    return True

                window.project.exec_dialog = run_dialog
                mime = QtCore.QMimeData()
                mime.setUrls([QtCore.QUrl.fromLocalFile(str(demo_dir / "stores.csv"))])
                drop = QtGui.QDropEvent(
                    QtCore.QPointF(window.rect().center()),
                    QtCore.Qt.DropAction.CopyAction,
                    mime,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
                window.dropEvent(drop)
                session = window.app.session
                wait_until(
                    lambda: bool(session.roots()),
                    timeout_ms=SETTLE_TIMEOUT_MS,
                    app=qapp,
                )
                wait_settled(qapp, window)

            elif scenario == "agents":
                _agents_scenario(qapp, window, out_dir, captures, all_warnings, dump_tree)

            elif scenario == "agents-console":
                _agents_console_scenario(qapp, window, out_dir, captures)

            elif scenario == "agent-setup":
                _agent_setup_scenario(qapp, window, out_dir, captures, all_warnings, dump_tree)

            elif scenario == "agent-chat":
                _agent_chat_scenario(qapp, window, out_dir, captures, all_warnings, dump_tree)

            elif scenario == "forms":
                _forms_scenario(qapp, window, out_dir, captures)
                return captures, all_warnings

            elif scenario == "agent-history":
                _agent_history_scenario(qapp, window, out_dir, captures, all_warnings, dump_tree)

            elif scenario == "plots-backends":
                _plot_backends_scenario(qapp, window, out_dir, captures)
                return captures, all_warnings

            elif scenario == "code-trust":
                _code_trust_scenario(
                    qapp, window, demo_dir, out_dir, captures, all_warnings, dump_tree
                )

            elif scenario == "reader":
                op = window.app.session.registry.get("read_csv")
                dialog = ReaderDialog(window.app, op, str(demo_dir / "stores.csv"), window)
                dialog.show()
                wait_until(
                    lambda: dialog.viewer.holder.df is not None,
                    timeout_ms=SETTLE_TIMEOUT_MS,
                    app=qapp,
                )
                pump(qapp, 80)
                captures.append(
                    capture(
                        dialog,
                        out_dir / f"{scenario}_dialog.png",
                        scenario=scenario,
                        target="dialog",
                    )
                )
                if dump_tree:
                    lines, warnings = inspect_tree(dialog)
                    print(f"\n=== Widget tree: {scenario} (ReaderDialog) ===")
                    print("\n".join(lines))
                    all_warnings.extend(warnings)
                dialog.stop()
                dialog.close()
                dialog.deleteLater()
                return captures, all_warnings

            # Optional ad-hoc overrides
            if select_step is not None and (nid := _find_node(window, select_step)) is not None:
                window.app.state.current = nid
                wait_settled(qapp, window)
            if dock_to_raise is not None:
                _raise_dock(window, dock_to_raise)
            if select_column is not None:
                window.app.state.column = select_column
            if sort_spec is not None:
                col, sep, order = sort_spec.partition(":")
                window.app.state.sort = SortSpec(col, sep != "" and order.lower().startswith("d"))
            if trigger_edit and (ops := window.findChild(OpActions, "op-actions")) is not None:
                ops.edit_current()
            if (
                add_op is not None
                and (ops := window.findChild(OpActions, "op-actions")) is not None
            ):
                ops.start(add_op)
            if (
                palette_query is not None
                and scenario != "palette"
                and (ops := window.findChild(OpActions, "op-actions")) is not None
            ):
                ops.show_palette()
                if edits := ops.palette.findChildren(QtWidgets.QLineEdit):
                    edits[0].setText(palette_query)
            wait_settled(qapp, window, expect_preview=trigger_edit or add_op is not None)

            resolved_targets: list[str] = []
            for t in targets:
                if t == "all-docks":
                    resolved_targets.append("window")
                    resolved_targets.extend(
                        dock_id for dock_id, dock in window.docks.items() if dock.isVisible()
                    )
                    resolved_targets.append("dataview")
                else:
                    resolved_targets.append(t)

            captures.extend(inspector.capture_targets(resolved_targets, scenario=scenario))

            if dump_tree:
                lines, warnings = inspector.tree()
                print(f"\n=== Widget tree: {scenario} ({width}x{height}, lang={language}) ===")
                print("\n".join(lines))
                all_warnings.extend(warnings)
        finally:
            window.close()
            window.deleteLater()
            del inspector, window
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
            pump(qapp, 30)
            gc.collect()

    return captures, all_warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        default="demo",
        choices=[*ALL_SCENARIOS, "all"],
        help="Built-in UI state to capture (default: demo; 'all' runs the full suite).",
    )
    parser.add_argument("--project", type=pathlib.Path, help="Optional .datacook project to open.")
    parser.add_argument("--size", type=_parse_size, default=_parse_size(DEFAULT_SIZE), help="WxH")
    parser.add_argument("--lang", default="en", choices=["en", "de"], help="UI language.")
    parser.add_argument(
        "--theme", default="light", choices=["light", "dark"], help="Palette theme."
    )
    parser.add_argument(
        "--target",
        default="window",
        help="Comma-separated targets: window, all-docks, dock id, or widget objectName.",
    )
    parser.add_argument("--dock", help="Show and raise a dock tab before capturing.")
    parser.add_argument("--select", help="Select a step by name or 0-based index.")
    parser.add_argument("--column", help="Select a column in AppState.")
    parser.add_argument("--sort", help="Apply display sort: <column> or <column>:desc.")
    parser.add_argument("--edit", action="store_true", help="Open Edit Step on current node.")
    parser.add_argument("--add-op", help="Start adding an op by id (opens params preview).")
    parser.add_argument("--palette", nargs="?", const="", help="Open command palette with query.")
    parser.add_argument("--tree", action="store_true", help="Print widget tree and warnings.")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path(".ui_inspect"))
    parser.add_argument("--gui", action="store_true", help="Use native display (not offscreen).")
    args = parser.parse_args(argv)

    if not args.gui:
        from prettyqt.debugging import ensure_offscreen

        ensure_offscreen()

    from prettyqt.qt import QtWidgets

    qapp = QtWidgets.QApplication.instance()
    if not isinstance(qapp, QtWidgets.QApplication):
        qapp = QtWidgets.QApplication(["datacook-ui-inspect"])
    qapp.setApplicationName("DataCook")
    if args.theme == "dark":
        _apply_dark_palette(qapp)

    targets = [t.strip() for t in args.target.split(",") if t.strip()]
    scenarios = list(ALL_SCENARIOS) if args.scenario == "all" else [args.scenario]
    args.out.mkdir(parents=True, exist_ok=True)

    all_captures: list[CaptureInfo] = []
    all_warnings: list[LayoutWarning] = []

    with tempfile.TemporaryDirectory(prefix="dc-demo-") as demo_tmp:
        demo_dir = pathlib.Path(demo_tmp)
        project_path = args.project or _build_demo_workspace(demo_dir)
        width, height = args.size
        for scenario in scenarios:
            caps, warns = _run_scenario(
                qapp,
                scenario,
                width=width,
                height=height,
                language=args.lang,
                out_dir=args.out,
                targets=targets,
                demo_dir=demo_dir,
                project_path=project_path,
                dock_to_raise=args.dock,
                select_step=args.select,
                select_column=args.column,
                sort_spec=args.sort,
                trigger_edit=args.edit,
                add_op=args.add_op,
                palette_query=args.palette,
                dump_tree=args.tree,
            )
            all_captures.extend(caps)
            all_warnings.extend(warns)

    manifest = {
        "size": f"{args.size[0]}x{args.size[1]}",
        "language": args.lang,
        "captures": [asdict(c) for c in all_captures],
        "warnings": [asdict(w) for w in all_warnings],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Captured {len(all_captures)} screenshot(s) -> {args.out}")
    if all_warnings:
        print(f"Layout warnings ({len(all_warnings)}):")
        for w in all_warnings:
            print(f"  [{w.kind}] {w.widget}: {w.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
