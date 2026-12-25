"""Agent setup: pick the agent dock's agent from the ACP registry, or add your own.

`AgentSetupDialog` lists the official ACP registry (`agentconfig.registry_agents()`, loaded
on a thread when the dialog opens; offline: the error and Retry) and the custom agents of
`AppSettings.custom_agents`; "Custom…" / "Edit…" open `CustomAgentDialog` (a command with its
environment, or a URL with HTTP headers; `${VAR}` expands from the environment). "Use this
agent" stores the choice (`AppSettings.agent`, `agent_name`). The "Agents may run code"
switch is the one of "Serve to agents" (`AppSettings.agent_code`).

For the selected local agent (registry or custom command) the "Environment" box sets its
`AgentEnvPolicy` (`AppSettings.agent_env`, saved as you change it, like the code switch):
"Use the agent's own login" (API keys are not passed) and "Don't pass these variables".
Remote agents get no environment, so the box only says that for them.
"""

import asyncio
import contextlib
import threading
from typing import TYPE_CHECKING, Any, cast

from prettyqt import iconprovider
from prettyqt.qt import QtCore, QtWidgets

from datacook.app import agentconfig
from datacook.app.agentconfig import AgentEnvPolicy, CustomAgent
from datacook.i18n import _


if TYPE_CHECKING:
    from collections.abc import Generator

    from datacook.app.controllers import AppController


KEY_ROLE = QtCore.Qt.ItemDataRole.UserRole
"""Item data: the choice key (`registry:<id>` / `custom:<id>`)."""


def _lines(text: str, sep: str) -> dict[str, str]:
    """`KEY<sep>value` lines -> dict (blank lines skipped).

    Raises:
        ValueError: A line without the separator or without a key.
    """
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        key, found, value = line.partition(sep)
        if not found or not key.strip():
            raise ValueError(line)
        out[key.strip()] = value.strip()
    return out


def _children(item: QtWidgets.QTreeWidgetItem) -> list[QtWidgets.QTreeWidgetItem]:
    return [child for i in range(item.childCount()) if (child := item.child(i)) is not None]


class CustomAgentDialog(QtWidgets.QDialog):
    """Name + command (with environment) or URL (with headers) of a custom agent."""

    def __init__(
        self, agent: CustomAgent | None = None, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("custom-agent-dialog")
        self.setWindowTitle(str(_("Custom agent")))
        self.name = QtWidgets.QLineEdit(self)
        self.name.setObjectName("custom-agent-name")
        self.local = QtWidgets.QRadioButton(str(_("Command (runs on this computer)")), self)
        self.local.setObjectName("custom-agent-local")
        self.remote = QtWidgets.QRadioButton(str(_("URL (a remote agent)")), self)
        self.remote.setObjectName("custom-agent-remote")
        self.command = QtWidgets.QLineEdit(self)
        self.command.setObjectName("custom-agent-command")
        self.command.setPlaceholderText("my-agent --acp")
        self.env = QtWidgets.QPlainTextEdit(self)
        self.env.setObjectName("custom-agent-env")
        self.env.setPlaceholderText("API_KEY=${MY_API_KEY}")
        self.url = QtWidgets.QLineEdit(self)
        self.url.setObjectName("custom-agent-url")
        self.url.setPlaceholderText("https://example.com/acp")
        self.headers = QtWidgets.QPlainTextEdit(self)
        self.headers.setObjectName("custom-agent-headers")
        self.headers.setPlaceholderText("Authorization: Bearer ${MY_TOKEN}")
        for edit in (self.env, self.headers):
            edit.setFixedHeight(edit.fontMetrics().lineSpacing() * 3 + 14)
        self.hint = QtWidgets.QLabel(
            str(
                _(
                    "The agent must speak the Agent Client Protocol (ACP). ${VAR} in the "
                    "environment and the headers is replaced with the environment variable VAR."
                )
            ),
            self,
        )
        self.hint.setWordWrap(True)
        self.error = QtWidgets.QLabel(self)
        self.error.setObjectName("custom-agent-error")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #c0392b")
        self.error.hide()
        form = QtWidgets.QFormLayout()
        form.addRow(str(_("Name")), self.name)
        form.addRow(self.local)
        form.addRow(str(_("Command")), self.command)
        form.addRow(str(_("Environment")), self.env)
        form.addRow(self.remote)
        form.addRow(str(_("URL")), self.url)
        form.addRow(str(_("Headers")), self.headers)
        self._form = form
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.hint)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self.local.toggled.connect(self._update)
        self.result_agent: CustomAgent | None = None
        if agent is not None:
            self.name.setText(agent.name)
            self.command.setText(agentconfig.join_command(agent.command) if agent.command else "")
            self.env.setPlainText("\n".join(f"{k}={v}" for k, v in agent.env.items()))
            self.url.setText(agent.url or "")
            self.headers.setPlainText("\n".join(f"{k}: {v}" for k, v in agent.headers.items()))
        (self.remote if agent is not None and agent.url else self.local).setChecked(True)
        self._update()
        self.resize(520, 0)

    def _update(self, *_args: object) -> None:
        local = self.local.isChecked()
        for widget in (self.command, self.env):
            widget.setEnabled(local)
        for widget in (self.url, self.headers):
            widget.setEnabled(not local)

    def value(self) -> CustomAgent:
        """The agent from the fields.

        Raises:
            ValueError: A field is invalid (the message is meant for the user).
        """
        name = self.name.text().strip()
        if not name:
            raise ValueError(str(_("Give the agent a name.")))
        if self.local.isChecked():
            try:
                command = agentconfig.split_command(self.command.text().strip())
            except ValueError as e:
                raise ValueError(str(_("The command is not valid: {error}")).format(error=e)) from e
            if not command:
                raise ValueError(str(_("Enter the command that starts the agent.")))
            try:
                env = _lines(self.env.toPlainText(), "=")
            except ValueError as e:
                msg = str(_("Environment: write NAME=value per line ({line})")).format(line=e)
                raise ValueError(msg) from e
            return CustomAgent(name=name, command=tuple(command), env=env)
        url = self.url.text().strip()
        if not url.startswith(("http://", "https://", "ws://", "wss://")):
            raise ValueError(str(_("The URL must start with http(s):// or ws(s)://.")))
        try:
            headers = _lines(self.headers.toPlainText(), ":")
        except ValueError as e:
            msg = str(_("Headers: write Name: value per line ({line})")).format(line=e)
            raise ValueError(msg) from e
        return CustomAgent(name=name, url=url, headers=headers)

    def accept(self) -> None:
        try:
            self.result_agent = self.value()
        except ValueError as e:
            self.error.setText(str(e))
            self.error.show()
            return
        super().accept()


class _Loader(QtCore.QObject):
    loaded = QtCore.Signal(object)
    """(list of RegistryAgent | Exception)"""


class AgentSetupDialog(QtWidgets.QDialog):
    """The agent dock's agent: registry or custom; see the module docstring."""

    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("agent-setup")
        self.app = app
        self.registry: list[Any] = []
        self._loader = _Loader(self)
        self._loader.loaded.connect(self._on_loaded)
        self._loading = False
        self._error: str | None = None
        # hook (tests): the custom agent dialog
        self.edit_custom: Any = self._edit_custom
        self.filter = QtWidgets.QLineEdit(self)
        self.filter.setObjectName("agent-filter")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        self.tree = QtWidgets.QTreeWidget(self)
        self.tree.setObjectName("agent-list")
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.currentItemChanged.connect(self._on_current)
        self.tree.itemDoubleClicked.connect(lambda *_a: self.accept())
        self.custom_group = QtWidgets.QTreeWidgetItem(self.tree)  # yours first
        self.registry_group = QtWidgets.QTreeWidgetItem(self.tree)
        for group in (self.registry_group, self.custom_group):
            group.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            font = group.font(0)
            font.setBold(True)
            group.setFont(0, font)
            group.setExpanded(True)
        self.registry_status = QtWidgets.QTreeWidgetItem(self.registry_group)
        self.registry_status.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
        self.details = QtWidgets.QLabel(self)
        self.details.setObjectName("agent-details")
        self.details.setWordWrap(True)
        self.details.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.details.setOpenExternalLinks(True)
        self.details.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.details.setMinimumHeight(self.details.fontMetrics().lineSpacing() * 5)
        self.retry = QtWidgets.QPushButton(self)
        self.retry.setObjectName("agent-registry-retry")
        self.retry.clicked.connect(self.load_registry)
        self.retry.hide()
        self.add_button = QtWidgets.QPushButton(self)
        self.add_button.setObjectName("agent-custom-add")
        self.add_button.clicked.connect(self.add_custom)
        self.edit_button = QtWidgets.QPushButton(self)
        self.edit_button.setObjectName("agent-custom-edit")
        self.edit_button.clicked.connect(self.edit_current)
        self.remove_button = QtWidgets.QPushButton(self)
        self.remove_button.setObjectName("agent-custom-remove")
        self.remove_button.clicked.connect(self.remove_current)
        self.env_box = QtWidgets.QGroupBox(self)
        self.env_box.setObjectName("agent-env")
        self.own_login = QtWidgets.QCheckBox(self.env_box)
        self.own_login.setObjectName("agent-env-own-login")
        self.own_login.toggled.connect(self._save_env)
        self.drop_label = QtWidgets.QLabel(self.env_box)
        self.drop_env = QtWidgets.QLineEdit(self.env_box)
        self.drop_env.setObjectName("agent-env-drop")
        self.drop_env.setPlaceholderText("OPENAI_API_KEY, MY_VAR")
        self.drop_env.setClearButtonEnabled(True)
        self.drop_env.editingFinished.connect(self._save_env)
        self.drop_label.setBuddy(self.drop_env)
        self.env_note = QtWidgets.QLabel(self.env_box)
        self.env_note.setObjectName("agent-env-note")
        self.env_note.setWordWrap(True)
        drop_row = QtWidgets.QHBoxLayout()
        drop_row.addWidget(self.drop_label)
        drop_row.addWidget(self.drop_env, 1)
        env_layout = QtWidgets.QVBoxLayout(self.env_box)
        env_layout.addWidget(self.own_login)
        env_layout.addLayout(drop_row)
        env_layout.addWidget(self.env_note)
        self._env_key: str | None = None
        """The agent whose policy the box shows (saved to it, also after the selection moved)."""
        self._env_loading = False
        self._choice = app.state.settings.agent
        """The agent the user selected (at first the stored one), also while it is not listed."""
        self._relisting = False
        self.allow_code = QtWidgets.QCheckBox(self)
        self.allow_code.setObjectName("agent-setup-allow-code")
        self.allow_code.setChecked(app.state.settings.agent_code)
        self.allow_code.toggled.connect(lambda on: app.state.update_settings(agent_code=bool(on)))
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        custom_row = QtWidgets.QHBoxLayout()
        custom_row.addWidget(self.add_button)
        custom_row.addWidget(self.edit_button)
        custom_row.addWidget(self.remove_button)
        custom_row.addStretch(1)
        custom_row.addWidget(self.retry)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.filter)
        layout.addWidget(self.tree, 1)
        layout.addLayout(custom_row)
        layout.addWidget(self.details)
        layout.addWidget(self.env_box)
        layout.addWidget(self.allow_code)
        layout.addWidget(self.buttons)
        app.state.language_changed.connect(self.retranslate)
        self.retranslate()
        self.fill_custom()
        self.resize(560, 560)
        self.load_registry()

    def retranslate(self, *_args: object) -> None:
        self.setWindowTitle(str(_("Agent")))
        self.filter.setPlaceholderText(str(_("Filter agents")))
        self.registry_group.setText(0, str(_("ACP registry")))
        self.custom_group.setText(0, str(_("Your agents")))
        self.retry.setText(str(_("Retry")))
        self.add_button.setText(str(_("Custom…")))
        self.add_button.setToolTip(str(_("Add an agent: a command or a URL")))
        self.edit_button.setText(str(_("Edit…")))
        self.remove_button.setText(str(_("Remove")))
        self.env_box.setTitle(str(_("Environment (agents on this computer)")))
        self.own_login.setText(str(_("Use the agent's own login (don't pass API keys)")))
        self.own_login.setToolTip(
            str(
                _(
                    "API keys and tokens (names ending in _API_KEY, _AUTH_TOKEN, "
                    "_ACCESS_TOKEN, ...), model provider endpoints (ANTHROPIC_BASE_URL, ...) "
                    "and provider switches (CLAUDE_CODE_USE_BEDROCK, ...) are not passed to "
                    "the agent, so it uses its own login (e.g. your subscription) with its "
                    "vendor. Login tokens such as CLAUDE_CODE_OAUTH_TOKEN are kept. Empty API "
                    "keys are never passed."
                )
            )
        )
        self.drop_label.setText(str(_("Don't pass these variables:")))
        self.drop_env.setToolTip(
            str(_("Names of environment variables, separated by commas or spaces"))
        )
        self.allow_code.setText(str(_("Agents may run code")))
        self.allow_code.setToolTip(
            str(
                _(
                    "Custom code steps and the console run Python on this computer. Code steps "
                    "of project files you have not approved stay blocked either way."
                )
            )
        )
        ok = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setText(str(_("Use this agent")))
        cancel = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        if cancel is not None:
            cancel.setText(str(_("Cancel")))
        self._update_status()
        self._on_current(self.tree.currentItem())

    # --- registry -----------------------------------------------------------------------------
    def load_registry(self) -> None:
        """Fetch the registry on a thread (`agentconfig.registry_agents`)."""
        if self._loading:
            return
        self._loading = True
        self.retry.hide()
        self._error = None
        self._update_status()
        loader = self._loader

        def run() -> None:
            try:
                result: object = asyncio.run(agentconfig.registry_agents())
            except Exception as e:  # noqa: BLE001 - shown in the dialog
                result = e
            with contextlib.suppress(RuntimeError):  # the dialog is gone
                loader.loaded.emit(result)

        threading.Thread(target=run, name="datacook-acp-registry", daemon=True).start()

    def _on_loaded(self, result: object) -> None:
        self._loading = False
        if isinstance(result, Exception):
            self._error = str(result) or type(result).__name__
            self.retry.show()
        else:
            agents = cast("list[Any]", result)
            self.registry = sorted(agents, key=lambda a: a.name.lower())
            self._error = None
        with self._keep_choice():
            for item in _children(self.registry_group):
                if item is not self.registry_status:
                    self.registry_group.removeChild(item)
            for agent in self.registry:
                item = QtWidgets.QTreeWidgetItem(self.registry_group)
                item.setText(0, agent.name)
                item.setToolTip(0, agent.description)
                item.setData(0, KEY_ROLE, f"{agentconfig.REGISTRY}:{agent.id}")
                kind, _detail = agentconfig.distribution(agent)
                if kind == "unsupported":
                    item.setDisabled(True)
            self._update_status()
            self._apply_filter(self.filter.text())

    def _update_status(self) -> None:
        status = self.registry_status
        if self._loading:
            text = str(_("Loading the ACP registry…"))
        elif self._error:
            text = str(_("The ACP registry could not be loaded: {error}")).format(error=self._error)
        else:
            text = ""
        status.setText(0, text)
        status.setHidden(not text)

    # --- custom agents ------------------------------------------------------------------------
    def fill_custom(self) -> None:
        group = self.custom_group
        with self._keep_choice():
            for item in _children(group):
                group.removeChild(item)
            for ident, agent in self.app.state.settings.custom_agents.items():
                item = QtWidgets.QTreeWidgetItem(group)
                item.setText(0, agent.name)
                item.setToolTip(0, agent.target)
                item.setData(0, KEY_ROLE, f"{agentconfig.CUSTOM}:{ident}")
            group.setHidden(not group.childCount())
            self._apply_filter(self.filter.text())

    def _edit_custom(self, agent: CustomAgent | None) -> CustomAgent | None:
        dialog = CustomAgentDialog(agent, self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        return dialog.result_agent

    def add_custom(self) -> str | None:
        """Add a custom agent (it becomes the selected one); returns its choice key."""
        agent = self.edit_custom(None)
        if agent is None:
            return None
        agents = dict(self.app.state.settings.custom_agents)
        ident = agentconfig.new_custom_id(agent.name, agents)
        agents[ident] = agent
        self.app.state.update_settings(custom_agents=agents)
        key = f"{agentconfig.CUSTOM}:{ident}"
        self._choice = key
        self._fill_and_show()
        return key

    def edit_current(self) -> None:
        parsed = agentconfig.parse_choice(self.current_key())
        if parsed is None or parsed[0] != agentconfig.CUSTOM:
            return
        agents = dict(self.app.state.settings.custom_agents)
        agent = self.edit_custom(agents.get(parsed[1]))
        if agent is None:
            return
        agents[parsed[1]] = agent
        self.app.state.update_settings(custom_agents=agents)
        self._choice = f"{agentconfig.CUSTOM}:{parsed[1]}"
        self._fill_and_show()

    def remove_current(self) -> None:
        parsed = agentconfig.parse_choice(self.current_key())
        if parsed is None or parsed[0] != agentconfig.CUSTOM:
            return
        key = self.current_key()
        settings = self.app.state.settings
        agents = dict(settings.custom_agents)
        agents.pop(parsed[1], None)
        changes: dict[str, object] = {"custom_agents": agents}
        if key in settings.agent_env:
            changes["agent_env"] = {k: v for k, v in settings.agent_env.items() if k != key}
        if settings.agent == key:
            changes["agent"] = None
        self._env_key = None  # gone: nothing to save to
        self.app.state.update_settings(**changes)
        self._choice = self.app.state.settings.agent
        self.fill_custom()

    def _fill_and_show(self) -> None:
        """List the custom agents after one was added or edited: also if the filter hides it."""
        self.fill_custom()
        if self.current_key() != self._choice:
            self.filter.clear()

    # --- selection ----------------------------------------------------------------------------
    @contextlib.contextmanager
    def _keep_choice(self) -> Generator[None]:
        """Change the list; the chosen agent is the current one again, or none if it is hidden.

        So "Use this agent" takes what the user chose and sees, also when the registry arrives
        after that or a filter leaves out the chosen agent.
        """
        if self._relisting:  # (the outer one selects)
            yield
            return
        self._relisting = True
        try:
            yield
            items = [i for i in self.items() if not i.isHidden()]
            chosen = [i for i in items if i.data(0, KEY_ROLE) == self._choice]
            if chosen:
                self.tree.setCurrentItem(chosen[0])
            else:
                self.tree.selectionModel().clear()
        finally:
            self._relisting = False

    def items(self) -> list[QtWidgets.QTreeWidgetItem]:
        return [
            item
            for group in (self.custom_group, self.registry_group)
            for item in _children(group)
            if item.data(0, KEY_ROLE)
        ]

    def keys(self) -> list[str]:
        """Choice keys of the listed agents (visible ones), top to bottom."""
        return [str(item.data(0, KEY_ROLE)) for item in self.items() if not item.isHidden()]

    def select(self, key: str | None) -> bool:
        """Choose a listed agent (False: it is not in the list)."""
        for item in self.items():
            if item.data(0, KEY_ROLE) == key:
                self.tree.setCurrentItem(item)
                return True
        return False

    def current_key(self) -> str | None:
        item = self.tree.currentItem()
        key = item.data(0, KEY_ROLE) if item is not None else None
        return str(key) if key else None

    def _apply_filter(self, text: str) -> None:
        words = text.lower().split()
        with self._keep_choice():
            for item in self.items():
                haystack = f"{item.text(0)} {item.toolTip(0)} {item.data(0, KEY_ROLE)}".lower()
                item.setHidden(not all(w in haystack for w in words))

    def _on_current(self, item: QtWidgets.QTreeWidgetItem | None, *_args: object) -> None:
        if not self._relisting and (key := self.current_key()) is not None:
            self._choice = key
        parsed = agentconfig.parse_choice(self.current_key())
        is_custom = parsed is not None and parsed[0] == agentconfig.CUSTOM
        self.edit_button.setEnabled(is_custom)
        self.remove_button.setEnabled(is_custom)
        ok = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setEnabled(parsed is not None and item is not None and not item.isDisabled())
        self.details.setText(self._details(parsed))
        self._load_env(self.current_key())

    # --- environment policy -------------------------------------------------------------------
    def _load_env(self, key: str | None) -> None:
        """Show the environment policy of `key` (saving the shown one first)."""
        self._save_env()
        settings = self.app.state.settings
        self._env_key = key
        self.env_box.setVisible(key is not None)
        local = agentconfig.is_local(settings, key)
        # a remote agent's (an edited custom agent's old) policy does not apply: not shown
        policy = agentconfig.env_policy(settings, key) if local else AgentEnvPolicy()
        self._env_loading = True
        try:
            self.own_login.setChecked(policy.own_login)
            self.drop_env.setText(", ".join(policy.drop))
        finally:
            self._env_loading = False
        for widget in (self.own_login, self.drop_label, self.drop_env):
            widget.setEnabled(local)
        self.env_note.setText(
            ""
            if local
            else str(_("A remote agent runs elsewhere: it gets no environment from DataCook."))
        )
        self.env_note.setVisible(not local)

    def env_value(self) -> AgentEnvPolicy:
        """The policy the box shows."""
        return AgentEnvPolicy(
            own_login=self.own_login.isChecked(),
            drop=agentconfig.parse_names(self.drop_env.text()),
        )

    def _save_env(self, *_args: object) -> None:
        key = self._env_key
        if self._env_loading or key is None or not self.own_login.isEnabled():
            return
        settings = self.app.state.settings
        policy = self.env_value()
        if policy == agentconfig.env_policy(settings, key):
            return
        policies = dict(settings.agent_env)
        if policy.is_default:
            policies.pop(key, None)
        else:
            policies[key] = policy
        self.app.state.update_settings(agent_env=policies)

    def _details(self, parsed: tuple[str, str] | None) -> str:
        from html import escape

        if parsed is None:
            return escape(
                str(
                    _(
                        "Agents from the ACP registry start with npx (Node.js), uvx (uv) or "
                        "as a program DataCook downloads once. Your own agents: Custom…"
                    )
                )
            )
        kind, ident = parsed
        if kind == agentconfig.CUSTOM:
            agent = self.app.state.settings.custom_agents.get(ident)
            if agent is None:
                return ""
            how = str(_("Connects to {url}")) if agent.url else str(_("Runs {command}"))
            line = how.format(url=agent.url, command=agent.target)
            return f"<b>{escape(agent.name)}</b><br>{escape(line)}"
        agent = next((a for a in self.registry if a.id == ident), None)
        if agent is None:
            return ""
        dist, detail = agentconfig.distribution(agent)
        how = {
            "npx": str(_("Runs with npx ({package}): needs Node.js.")),
            "uvx": str(_("Runs with uvx ({package}): needs uv.")),
            "binary": str(_("DataCook downloads it once (cached).")),
            "unsupported": str(_("Not available for this computer.")),
        }[dist].format(package=detail)
        parts = [
            f"<b>{escape(agent.name)}</b> {escape(agent.version)}",
            escape(agent.description),
            escape(how),
        ]
        if agent.repository and agent.repository.startswith(("https://", "http://")):
            url = escape(agent.repository, quote=True)
            parts.append(f'<a href="{url}">{escape(agent.repository)}</a>')
        return "<br>".join(parts)

    # --- result -------------------------------------------------------------------------------
    def accept(self) -> None:
        key = self.current_key()
        item = self.tree.currentItem()
        if key is None or item is None or item.isDisabled():
            return
        name = item.text(0)
        self._save_env()
        self.app.state.update_settings(agent=key, agent_name=name)
        super().accept()

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        if not self.registry and not self._loading:
            self.load_registry()
        with contextlib.suppress(Exception):
            self.setWindowIcon(iconprovider.get_icon("mdi.robot-outline"))
