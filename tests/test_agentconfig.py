"""The agent dock's agent choice (Qt-free): custom agents, registry agents (offline, mocked)."""

import asyncio
import importlib.util

import pytest

from datacook.app import agentconfig
from datacook.app.agentconfig import CustomAgent, Launch
from datacook.app.settings import AppSettings


needs_aclientp = pytest.mark.skipif(
    importlib.util.find_spec("aclientp") is None, reason="extra 'agents' not installed"
)


def test_custom_agent_needs_one_target() -> None:
    with pytest.raises(ValueError, match="command or a URL"):
        CustomAgent(name="x")
    with pytest.raises(ValueError, match="command or a URL"):
        CustomAgent(name="x", command=("a",), url="https://x")
    target = CustomAgent(name="x", command=("a", "b c")).target
    assert agentconfig.split_command(target) == ["a", "b c"]


def test_choice_and_settings_roundtrip() -> None:
    agent = CustomAgent(name="Mine", command=("mine", "acp"), env={"K": "${HOME}"})
    settings = AppSettings(agent="custom:mine", custom_agents={"mine": agent})
    loaded = AppSettings.model_validate_json(settings.model_dump_json())
    assert loaded.custom_agents["mine"] == agent
    assert agentconfig.choice_name(loaded) == "Mine"
    assert agentconfig.parse_choice("registry:claude") == ("registry", "claude")
    assert agentconfig.parse_choice("nonsense") is None
    assert agentconfig.parse_choice("custom:") is None
    named = AppSettings(agent="registry:claude", agent_name="Claude Code")
    assert agentconfig.choice_name(named) == "Claude Code"
    assert agentconfig.new_custom_id("My Agent!", {"my-agent": 1}) == "my-agent-2"


def test_custom_launch_expands_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DC_TEST_TOKEN", "abc")
    local = CustomAgent(name="L", command=("a",), env={"T": "x-${DC_TEST_TOKEN}", "U": "${NOPE_X}"})
    launch = agentconfig.custom_launch(local)
    assert launch.env == {"T": "x-abc", "U": ""}
    remote = CustomAgent(
        name="R", url="wss://x", headers={"Authorization": "Bearer ${DC_TEST_TOKEN}"}
    )
    assert agentconfig.custom_launch(remote).headers == {"Authorization": "Bearer abc"}
    settings = AppSettings(agent="custom:r", custom_agents={"r": remote})
    assert asyncio.run(agentconfig.launch(settings)).url == "wss://x"
    with pytest.raises(LookupError):
        asyncio.run(agentconfig.launch(AppSettings()))
    with pytest.raises(LookupError, match="gone"):
        asyncio.run(agentconfig.launch(AppSettings(agent="custom:missing")))


def test_split_command_windows() -> None:
    words = agentconfig.split_command(r'"C:\Program Files\agent.exe" --acp', posix=False)
    assert words == [r"C:\Program Files\agent.exe", "--acp"]


@needs_aclientp
def test_registry_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    import aclientp.registry
    from aclientp.registry import (
        DistributionUnion,
        NpxDistribution,
        RegistryAgent,
        UvxDistribution,
        prepare,
    )

    agents = {
        "py": RegistryAgent(
            id="py",
            name="Py agent",
            version="1",
            description="",
            license="MIT",
            distribution=DistributionUnion(
                uvx=UvxDistribution(package="py-agent", args=["acp"], env={"MODE": "acp"})
            ),
        ),
        "node": RegistryAgent(
            id="node",
            name="Node agent",
            version="1",
            description="",
            license="MIT",
            distribution=DistributionUnion(npx=NpxDistribution(package="@x/node-agent")),
        ),
    }

    async def fetch_agent(agent_id: str) -> RegistryAgent | None:
        return agents.get(agent_id)

    monkeypatch.setattr(aclientp.registry, "fetch_agent", fetch_agent)
    monkeypatch.setattr(prepare.shutil, "which", lambda name: f"/bin/{name}")
    launch = asyncio.run(agentconfig.registry_launch("py"))
    assert launch == Launch(
        name="Py agent",
        command=("uvx", "--python", "3.13", "py-agent", "acp"),
        env={"MODE": "acp"},
        install_hint="uv (uvx)",
    )
    assert agentconfig.distribution(agents["node"]) == ("npx", "@x/node-agent")
    with pytest.raises(LookupError, match="no agent 'gone'"):
        asyncio.run(agentconfig.registry_launch("gone"))
    monkeypatch.setattr(prepare, "_which", lambda name: None)
    with pytest.raises(RuntimeError, match="npx"):
        asyncio.run(agentconfig.registry_launch("node"))


CREDENTIALS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "MISTRAL_API_KEY",
    "XAI_API_KEY",
    "GROQ_API_KEY",
    "DEEPSEEK_API_KEY",
    "API_KEY",
    "openai_apikey",
)


def test_credential_names() -> None:
    for name in CREDENTIALS:
        assert agentconfig.is_api_key(name), name
    kept = ("CLAUDE_CODE_OAUTH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN", "AWS_SECRET_ACCESS_KEY")
    for name in (*kept, "PATH", "MY_API_KEYS", "KEYAPI_KEYX"):
        assert not agentconfig.is_api_key(name), name
    assert agentconfig.is_login_token("CLAUDE_CODE_OAUTH_TOKEN")
    assert not agentconfig.is_login_token("GITHUB_TOKEN")
    assert agentconfig.parse_names(" A, B;C  A\n") == ("A", "B", "C")


def test_agent_environ_drops_empty_credentials() -> None:
    environ = {
        "ANTHROPIC_API_KEY": "",
        "OPENAI_API_KEY": "  ",
        "GEMINI_API_KEY": "g",
        "CLAUDE_CODE_OAUTH_TOKEN": "",
        "GITHUB_TOKEN": "",
        "EMPTY": "",
        "PATH": "/bin",
    }
    env = agentconfig.agent_environ(environ)
    assert env == {"GEMINI_API_KEY": "g", "GITHUB_TOKEN": "", "EMPTY": "", "PATH": "/bin"}


def test_agent_environ_own_login_and_drop() -> None:
    environ = {
        "ANTHROPIC_API_KEY": "a",
        "ANTHROPIC_AUTH_TOKEN": "t",
        "OPENAI_API_KEY": "o",
        "CLAUDE_CODE_OAUTH_TOKEN": "login",
        "GITHUB_TOKEN": "gh",
        "MY_VAR": "m",
        "Path": "/bin",
    }
    own = agentconfig.AgentEnvPolicy(own_login=True)
    assert agentconfig.agent_environ(environ, None, own) == {
        "CLAUDE_CODE_OAUTH_TOKEN": "login",
        "GITHUB_TOKEN": "gh",
        "MY_VAR": "m",
        "Path": "/bin",
    }
    # the agent's own env wins over every rule
    explicit = {"OPENAI_API_KEY": "mine", "EMPTY_API_KEY": ""}
    policy = agentconfig.AgentEnvPolicy(own_login=True, drop=("MY_VAR", "PATH"))
    env = agentconfig.agent_environ(environ, explicit, policy, ignore_case=False)
    assert env["OPENAI_API_KEY"] == "mine"
    assert env["EMPTY_API_KEY"] == ""
    assert "MY_VAR" not in env
    assert env["Path"] == "/bin"  # POSIX: names are case-sensitive
    env = agentconfig.agent_environ(environ, explicit, policy, ignore_case=True)
    assert "Path" not in env  # Windows: they are not
    only_drop = agentconfig.AgentEnvPolicy(drop=("OPENAI_API_KEY",))
    env = agentconfig.agent_environ(environ, None, only_drop)
    assert "OPENAI_API_KEY" not in env
    assert env["ANTHROPIC_API_KEY"] == "a"


def test_launch_carries_the_env_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    local = CustomAgent(name="L", command=("a",), env={"X_API_KEY": "explicit"})
    remote = CustomAgent(name="R", url="wss://x")
    policy = agentconfig.AgentEnvPolicy(own_login=True, drop=("DC_TEST_DROP",))
    settings = AppSettings(
        agent="custom:l",
        custom_agents={"l": local, "r": remote},
        agent_env={"custom:l": policy},
    )
    loaded = AppSettings.model_validate_json(settings.model_dump_json())
    assert loaded.agent_env == {"custom:l": policy}
    launch = asyncio.run(agentconfig.launch(loaded))
    assert launch.env_policy == policy
    monkeypatch.setenv("DC_TEST_DROP", "1")
    monkeypatch.setenv("DC_TEST_API_KEY", "k")
    monkeypatch.setenv("DC_TEST_KEEP", "2")
    env = launch.environ()
    assert "DC_TEST_DROP" not in env
    assert "DC_TEST_API_KEY" not in env
    assert env["DC_TEST_KEEP"] == "2"
    assert env["X_API_KEY"] == "explicit"
    assert agentconfig.env_policy(loaded, "custom:r") == agentconfig.AgentEnvPolicy()
    assert agentconfig.is_local(loaded, "custom:l")
    assert not agentconfig.is_local(loaded, "custom:r")
    assert agentconfig.is_local(loaded, "registry:claude-acp")
    assert not agentconfig.is_local(loaded, None)
