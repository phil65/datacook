"""A scripted ACP v2 agent for the agent dock tests (no model): `python fake_acp_agent.py`.

The prompt's first word picks the turn:

- `hello`: streams a message (two chunks), a thought, a plan, then ends the turn with usage;
- `group`: a tool call that asks permission, then calls DataCook's `batch` tool (a filter and
  a group-by on the current step) over MCP-over-ACP (or HTTP, see below); rejected: no call;
- `multi`: the same two steps as two `batch` calls in one turn (no permission asked);
- `recall`: answers with the first message of this session ("RECALL: ..."; a resumed session
  remembers the messages of the earlier process);
- `tree`: calls the `tree` tool and answers with its text;
- `wait`: streams "Working…" and waits until the turn is cancelled (`session/cancel`);
- `crash`: writes a line to stderr and exits with code 3 in the middle of the turn;
- `mcp`: answers with the MCP servers the session got (type, name, url, auth header present);
- `env NAME ...`: answers `NAME=value` (or `NAME unset`) per name from its environment.

`FAKE_AGENT_MCP` (env): `acp` (default; also `http`), `http` (only http MCP servers: the
tools are called over the in-app HTTP server), `none` (no MCP servers at all).
`FAKE_AGENT_AUTH=1`: `session/new` fails with "auth required" until `auth/login`.
`FAKE_AGENT_STORE` (env): a JSON file where sessions are saved (id -> cwd, prompts), so
`session/list` / `session/resume` work across processes; without it nothing is saved.
`FAKE_AGENT_RESUME=0`: `session/resume` is "method not found" (an agent that cannot resume);
`session/list` then lists nothing (also with `FAKE_AGENT_LIST=0`: like a v1 agent through
the compat layer). `session/delete` is advertised and deletes from the store.
`FAKE_AGENT_DELAY` (env): seconds until `session/new` and `session/resume` answer.
`FAKE_AGENT_V1_COMPAT` (env, JSON): sent as `initialize`'s `_meta["aclientp/v1Compat"]`, as
`aclientp.wrap_v1_compat` annotates a v1 agent (e.g. `{"load": false, "resume": false,
"list": false}`: an agent that says up front it cannot resume or list).
"""

import asyncio
import json
import os
import pathlib
import sys
import time
from typing import Any
import uuid

from aclientp.exceptions import RequestError
from aclientp.mcp_over_acp import McpOverAcpCaller
from aclientp.schema.v2 import (
    AgentCapabilities,
    AgentMessageChunk,
    AgentThoughtChunk,
    AuthMethodAgent,
    AvailableCommandsUpdate,
    Command,
    DeleteSessionResponse,
    IdleStateSessionUpdate,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoginAuthResponse,
    McpAcpCapabilities,
    McpCapabilities,
    McpHttpCapabilities,
    NewSessionResponse,
    PermissionOption,
    PlanEntry,
    PlanItems,
    PlanUpdate,
    PromptResponse,
    ResumeSessionResponse,
    RunningStateSessionUpdate,
    SessionCapabilities,
    SessionDeleteCapabilities,
    SessionInfo,
    SessionInfoUpdate,
    TextContent,
    ToolCallPermissionSubject,
    ToolCallSessionUpdate,
    ToolCallUpdate,
    UpdateSessionNotification,
    Usage,
    UsageUpdate,
)
from aclientp.stdio import stdio_streams
from aclientp.v2.agent import Agent, AgentSideConnection


MODE = os.environ.get("FAKE_AGENT_MCP", "acp")
NEEDS_AUTH = os.environ.get("FAKE_AGENT_AUTH") == "1"
STORE = os.environ.get("FAKE_AGENT_STORE")
RESUME = os.environ.get("FAKE_AGENT_RESUME", "1") == "1"
V1_COMPAT = json.loads(os.environ.get("FAKE_AGENT_V1_COMPAT", "null"))
DELAY = float(os.environ.get("FAKE_AGENT_DELAY", "0"))
LIST = os.environ.get("FAKE_AGENT_LIST", "1") == "1"
STEPS = json.loads(os.environ.get("FAKE_AGENT_STEPS", "null")) or [
    {"op": "filter_rows", "params": {"expr": "units > 1"}, "name": "Big orders"},
    {
        "op": "groupby_aggregate",
        "params": {"by": ["region"], "aggregations": [{"column": "units", "func": "sum"}]},
        "name": "Units per region",
    },
]
"""The `group` turn's batch (`FAKE_AGENT_STEPS`: JSON, e.g. for other columns)."""


class FakeAgent(Agent):
    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn
        self.caller = McpOverAcpCaller(client_info={"name": "fake-agent", "version": "1"})
        self.servers: list[Any] = []
        self.session = ""
        self.logged_in = not NEEDS_AUTH
        self.cancelled = asyncio.Event()
        self.turns: set[asyncio.Task[None]] = set()
        self.messages = 0
        self.text = ""

    async def initialize(self, params: Any) -> InitializeResponse:
        mcp = McpCapabilities()
        if MODE == "acp":
            mcp = McpCapabilities(acp=McpAcpCapabilities(), http=McpHttpCapabilities())
        elif MODE == "http":
            mcp = McpCapabilities(http=McpHttpCapabilities())
        response = InitializeResponse(
            protocol_version=2,
            info=Implementation(name="fake-agent", title="Fake agent", version="1.0"),
            capabilities=AgentCapabilities(
                session=SessionCapabilities(mcp=mcp, delete=SessionDeleteCapabilities())
            ),
        )
        if V1_COMPAT is not None:
            response.field_meta = {"aclientp/v1Compat": V1_COMPAT}
        if NEEDS_AUTH:
            response.auth_methods = [
                AuthMethodAgent(
                    method_id="browser", name="Log in", description="Opens the login page."
                )
            ]
        return response

    async def login(self, params: Any) -> LoginAuthResponse:
        self.logged_in = True
        return LoginAuthResponse()

    async def new_session(self, params: Any) -> NewSessionResponse:
        if not self.logged_in:
            raise RequestError.auth_required({"message": "Log in to Fake agent first."})
        await asyncio.sleep(DELAY)
        self.servers = list(params.mcp_servers) if params.mcp_servers else []
        self.session = f"fake-session-{uuid.uuid4().hex[:8]}"
        _save_session(self.session, {"cwd": params.cwd, "prompts": []})
        commands = [Command(name="summary", description="Summarize the table")]
        return NewSessionResponse(session_id=self.session, available_commands=commands)

    async def resume_session(self, params: Any) -> ResumeSessionResponse:
        if not RESUME:
            raise RequestError.method_not_found("session/resume")
        if params.session_id not in _load_store():
            raise RequestError.session_not_found(params.session_id)
        await asyncio.sleep(DELAY)
        self.servers = list(params.mcp_servers) if params.mcp_servers else []
        self.session = params.session_id
        commands = [Command(name="summary", description="Summarize the table")]
        return ResumeSessionResponse(available_commands=commands)

    async def list_sessions(self, params: Any) -> ListSessionsResponse:
        if not (RESUME and LIST):
            return ListSessionsResponse(sessions=[])
        sessions = [
            SessionInfo(session_id=sid, cwd=data["cwd"])
            for sid, data in _load_store().items()
            if not params.cwd or data["cwd"] == params.cwd
        ]
        return ListSessionsResponse(sessions=sessions)

    async def delete_session(self, params: Any) -> DeleteSessionResponse:
        store = _load_store()
        store.pop(params.session_id, None)
        _write_store(store)
        return DeleteSessionResponse()

    async def close_session(self, params: Any) -> Any:
        from aclientp.schema.v2 import CloseSessionResponse

        return CloseSessionResponse()

    async def prompt(self, params: Any) -> PromptResponse:
        text = " ".join(b.text for b in params.prompt if getattr(b, "type", "") == "text")
        self.messages += 1
        self.text = text
        store = _load_store()
        if self.session in store:
            store[self.session]["prompts"].append(text)
            _write_store(store)
        self.cancelled.clear()
        task = asyncio.create_task(self.turn(text.strip().split(" ")[0].lower()))
        self.turns.add(task)
        task.add_done_callback(self.turns.discard)
        return PromptResponse(message_id=f"user-{self.messages}")

    async def cancel(self, params: Any) -> None:
        self.cancelled.set()

    # --- turns ------------------------------------------------------------------------------
    async def send(self, update: Any) -> None:
        await self.conn.session_update(
            UpdateSessionNotification(session_id=self.session, update=update)
        )

    async def say(self, *chunks: str, message: str | None = None) -> None:
        mid = message or f"agent-{self.messages}"
        for chunk in chunks:
            await self.send(AgentMessageChunk(message_id=mid, content=TextContent(text=chunk)))

    async def end(self, reason: str = "end_turn") -> None:
        usage = Usage(total_tokens=1500, input_tokens=1200, output_tokens=300)
        await self.send(IdleStateSessionUpdate(stop_reason=reason, usage=usage))

    async def turn(self, word: str) -> None:
        await self.send(RunningStateSessionUpdate())
        handler = getattr(self, f"turn_{word}", None)
        if handler is None:
            await self.say(f"I do not know {word!r}.")
            await self.end()
            return
        await handler()

    async def turn_hello(self) -> None:
        await self.send(
            AgentThoughtChunk(message_id="thought-1", content=TextContent(text="The user greets."))
        )
        await self.send(SessionInfoUpdate(title="Greetings"))
        plan = PlanItems(
            plan_id="plan-1",
            entries=[
                PlanEntry(content="Say hello", priority="high", status="completed"),
                PlanEntry(content="Offer help", priority="medium", status="in_progress"),
            ],
        )
        await self.send(PlanUpdate(plan=plan))
        await self.say("Hello ", "from the **fake agent**.")
        await self.send(
            AvailableCommandsUpdate(
                available_commands=[
                    Command(name="summary", description="Summarize the table"),
                    Command(name="clean", description="Clean the data"),
                ]
            )
        )
        await self.send(UsageUpdate(used=12_000, size=200_000))
        await self.end()

    async def turn_group(self) -> None:
        call = "call-batch"
        await self.send(
            ToolCallSessionUpdate(
                tool_call_id=call, title="Add steps", kind="edit", status="pending"
            )
        )
        response = await self.conn.request_permission(_permission(call, self.session))
        option = getattr(response.outcome, "option_id", None)
        if option != "allow":
            await self.send(ToolCallSessionUpdate(tool_call_id=call, status="failed"))
            await self.say("OK, I did not add the steps.")
            await self.end()
            return
        await self.send(
            ToolCallSessionUpdate(
                tool_call_id=call, status="in_progress", raw_input={"steps": STEPS}
            )
        )
        result = await self.call_tool("batch", {"steps": STEPS}, call)
        await self.send(
            ToolCallSessionUpdate(tool_call_id=call, status="completed", raw_output=result)
        )
        await self.say("I added a filter and a group-by.")
        await self.end()

    async def turn_multi(self) -> None:
        for i, step in enumerate(STEPS):
            call = f"call-batch-{i}"
            await self.send(
                ToolCallSessionUpdate(
                    tool_call_id=call, title="Add a step", kind="edit", status="in_progress"
                )
            )
            result = await self.call_tool("batch", {"steps": [step]}, call)
            await self.send(
                ToolCallSessionUpdate(tool_call_id=call, status="completed", raw_output=result)
            )
        await self.say(f"I added {len(STEPS)} steps, one at a time.")
        await self.end()

    async def turn_recall(self) -> None:
        prompts = _load_store().get(self.session, {}).get("prompts", [])
        await self.say("RECALL: " + (prompts[0] if prompts else "nothing"))
        await self.end()

    async def turn_tree(self) -> None:
        result = await self.call_tool("tree", {}, None)
        await self.say(json.dumps(result))
        await self.end()

    async def turn_wait(self) -> None:
        await self.say("Working…")
        try:
            await asyncio.wait_for(self.cancelled.wait(), 30)
        except TimeoutError:
            await self.end()
            return
        await self.end("cancelled")

    async def turn_crash(self) -> None:
        await self.say("Let me try…")
        await asyncio.sleep(0.1)
        print("fake agent: boom", file=sys.stderr, flush=True)
        os._exit(3)

    async def turn_mcp(self) -> None:
        lines = []
        for server in self.servers:
            entry = f"{server.type} {server.name}"
            if server.type == "http":
                headers = {h.name: h.value for h in server.headers}
                entry += f" {server.url} auth={'Authorization' in headers}"
            lines.append(entry)
        await self.say("MCP: " + ("; ".join(lines) or "none"))
        await self.end()

    async def turn_env(self) -> None:
        names = self.text.split()[1:]
        lines = [f"{n}={os.environ[n]}" if n in os.environ else f"{n} unset" for n in names]
        await self.say("ENV: " + "; ".join(lines))
        await self.end()

    # --- tools --------------------------------------------------------------------------------
    async def call_tool(self, name: str, arguments: dict[str, Any], call: str | None) -> Any:
        for server in self.servers:
            if server.type == "acp":
                outcome = await self.caller.request(
                    self.conn,
                    server.server_id,
                    "tools/call",
                    {"name": name, "arguments": arguments},
                    session_id=self.session,
                    tool_call_id=call,
                )
                if outcome.error is not None:
                    return {"error": outcome.error}
                return outcome.result.get("structuredContent") or outcome.result
        for server in self.servers:
            if server.type == "http":
                return await _http_call(server, name, arguments)
        return {"error": "no MCP server"}


def _load_store() -> dict[str, Any]:
    if not STORE:
        return {}
    try:
        return json.loads(pathlib.Path(STORE).read_text(encoding="utf-8"))
    except FileNotFoundError, ValueError:
        return {}


def _write_store(store: dict[str, Any]) -> None:
    if STORE:  # atomic: tests read it while the agent writes
        tmp = pathlib.Path(f"{STORE}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(store), encoding="utf-8")
        for _attempt in range(50):  # Windows: no replace while the test reads the file
            try:
                tmp.replace(STORE)
            except PermissionError:
                time.sleep(0.02)
            else:
                return
        tmp.replace(STORE)


def _save_session(session_id: str, data: dict[str, Any]) -> None:
    store = _load_store()
    store[session_id] = data
    _write_store(store)


def _permission(call: str, session: str) -> Any:
    from aclientp.schema.v2 import RequestPermissionRequest

    return RequestPermissionRequest(
        session_id=session,
        title="Add 2 steps to the project?",
        description="A **filter** and a **group-by**.",
        subject=ToolCallPermissionSubject(
            tool_call=ToolCallUpdate(tool_call_id=call, title="Add steps", kind="edit")
        ),
        options=[
            PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
            PermissionOption(option_id="reject", name="Reject", kind="reject_once"),
        ],
    )


async def _http_call(server: Any, name: str, arguments: dict[str, Any]) -> Any:
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    headers = {h.name: h.value for h in server.headers}
    async with Client(StreamableHttpTransport(server.url, headers=headers)) as client:
        result = await client.call_tool(name, arguments)
        return result.structured_content


async def main() -> None:
    stdin, stdout = await stdio_streams()
    conn = AgentSideConnection(FakeAgent, stdout, stdin)
    await conn.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
