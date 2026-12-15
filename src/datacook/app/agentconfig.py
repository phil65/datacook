"""Which ACP agent the agent dock talks to (Qt-free; aclientp only inside the functions).

Two kinds of agents, chosen in the setup dialog and stored in `AppSettings`:

- **registry** agents: the official ACP registry (`aclientp.registry`: `list_agents()`,
  `RegistryAgent.prepare()` = an `npx` / `uvx` command, or a binary downloaded once and
  cached in the user cache dir), stored as `AppSettings.agent = "registry:<id>"`;
- **custom** agents: a command (program + arguments, extra environment) or a URL (+ HTTP
  headers), like the agents of acptui's `config.toml`; `${VAR}` in env values and headers
  is replaced with the environment variable. Stored in `AppSettings.custom_agents` (id ->
  `CustomAgent`), chosen as `"custom:<id>"`.

`launch(choice, settings)` resolves a choice to a `Launch` (what `acpclient.AcpClient`
starts).
"""

from dataclasses import dataclass, field
import os
import re
import shlex
from typing import TYPE_CHECKING, Any, Literal
lazy from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator


if TYPE_CHECKING:
    from aclientp.registry import RegistryAgent

    from datacook.app.settings import AppSettings


REGISTRY = "registry"
CUSTOM = "custom"

_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(value: str, environ: Mapping[str, str] | None = None) -> str:
    """Replace `${NAME}` with the environment variable (unset ones become empty)."""
    env = os.environ if environ is None else environ
    return _ENV_REFERENCE.sub(lambda match: env.get(match.group(1), ""), value)


def split_command(command: str, *, posix: bool | None = None) -> list[str]:
    r"""A command line split like a shell does (quotes group words, `\` escapes on POSIX).

    On Windows backslashes are path separators: `"C:\Program Files\a.exe" --x` keeps the path.

    Raises:
        ValueError: A quote is not closed.
    """
    if posix is None:
        posix = os.name != "nt"
    words = shlex.split(command, posix=posix)
    if posix:
        return words
    return [w[1:-1] if len(w) > 1 and w[0] == w[-1] and w[0] in "\"'" else w for w in words]


def join_command(command: tuple[str, ...] | list[str]) -> str:
    """The command as one line (the inverse of `split_command`)."""
    if os.name == "nt":
        return " ".join(f'"{w}"' if " " in w else w for w in command)
    return shlex.join(command)


class CustomAgent(BaseModel):
    """An agent the user added: a local command (stdio) or a remote URL."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    command: tuple[str, ...] = ()
    """Program and arguments of a local agent (ACP over stdio)."""
    env: dict[str, str] = Field(default_factory=dict)
    """Extra environment variables of a local agent (`${VAR}` is expanded)."""
    url: str | None = None
    """URL of a remote agent (`http(s)://` or `ws(s)://`)."""
    headers: dict[str, str] = Field(default_factory=dict)
    """HTTP headers of a remote agent (`${VAR}` is expanded)."""

    @model_validator(mode="after")
    def _one_target(self) -> CustomAgent:
        if bool(self.command) == bool(self.url):
            msg = "an agent needs a command or a URL (not both)"
            raise ValueError(msg)
        return self

    @property
    def target(self) -> str:
        """The command line or the URL, for display."""
        return self.url if self.url else join_command(self.command)


@dataclass(frozen=True)
class Launch:
    """How to start (or reach) an agent: what `AcpClient.connect` gets."""

    name: str
    command: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    install_hint: str = ""
    """Shown when the program is missing (e.g. "needs Node.js (npx)")."""


def parse_choice(choice: str | None) -> tuple[Literal["registry", "custom"], str] | None:
    """`"registry:<id>"` / `"custom:<id>"` -> (kind, id); anything else -> None."""
    if not choice or ":" not in choice:
        return None
    kind, _sep, ident = choice.partition(":")
    if kind == REGISTRY and ident:
        return REGISTRY, ident
    if kind == CUSTOM and ident:
        return CUSTOM, ident
    return None


def choice_name(settings: AppSettings) -> str | None:
    """Display name of the chosen agent (None: none chosen)."""
    parsed = parse_choice(settings.agent)
    if parsed is None:
        return None
    kind, ident = parsed
    if kind == CUSTOM:
        agent = settings.custom_agents.get(ident)
        return agent.name if agent is not None else None
    return settings.agent_name or ident


def custom_launch(agent: CustomAgent) -> Launch:
    """The `Launch` of a custom agent, `${VAR}` expanded."""
    return Launch(
        name=agent.name,
        command=agent.command,
        env={k: expand_env(v) for k, v in agent.env.items()},
        url=agent.url,
        headers={k: expand_env(v) for k, v in agent.headers.items()},
    )


def distribution(agent: RegistryAgent) -> tuple[str, str]:
    """(kind, detail) of how a registry agent runs: ("npx", package), ("uvx", ...), ..."""
    from aclientp.registry import BinaryDistribution, NpxDistribution, UvxDistribution

    try:
        dist = agent.dist
    except ValueError as e:  # no binary for this platform
        return "unsupported", str(e)
    match dist:
        case NpxDistribution():
            return "npx", dist.package
        case UvxDistribution():
            return "uvx", dist.package
        case BinaryDistribution():
            return "binary", dist.archive
    return "unsupported", ""


async def registry_agents() -> list[RegistryAgent]:
    """The agents of the official ACP registry (network; cached by aclientp / anyenv)."""
    from aclientp.registry import list_agents

    return await list_agents()


async def registry_launch(agent_id: str) -> Launch:
    """Resolve a registry agent: its command (a binary is downloaded once and cached).

    Raises:
        LookupError: The registry has no agent with this id.
        RuntimeError: Its runner (npx / uvx) is missing, or it has no build for this platform.
    """
    from aclientp.registry import fetch_agent

    agent = await fetch_agent(agent_id)
    if agent is None:
        msg = f"the ACP registry has no agent {agent_id!r}"
        raise LookupError(msg)
    kind, _detail = distribution(agent)
    hints = {"npx": "Node.js (npx)", "uvx": "uv (uvx)"}
    try:
        command = await agent.prepare()
    except ValueError as e:
        raise RuntimeError(str(e)) from e
    env: dict[str, Any] = dict(agent.dist.env)
    return Launch(
        name=agent.name,
        command=tuple(command),
        env={k: str(v) for k, v in env.items()},
        install_hint=hints.get(kind, ""),
    )


async def launch(settings: AppSettings) -> Launch:
    """The `Launch` of the chosen agent.

    Raises:
        LookupError: No agent chosen, or the chosen one is gone.
        RuntimeError: A registry agent cannot run here (see `registry_launch`).
    """
    parsed = parse_choice(settings.agent)
    if parsed is None:
        msg = "no agent chosen"
        raise LookupError(msg)
    kind, ident = parsed
    if kind == CUSTOM:
        agent = settings.custom_agents.get(ident)
        if agent is None:
            msg = f"the custom agent {ident!r} is gone"
            raise LookupError(msg)
        return custom_launch(agent)
    return await registry_launch(ident)


def new_custom_id(name: str, taken: Mapping[str, object]) -> str:
    """A short id for a new custom agent (from its name, unique among `taken`)."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "agent"
    ident, n = base, 2
    while ident in taken:
        ident, n = f"{base}-{n}", n + 1
    return ident
