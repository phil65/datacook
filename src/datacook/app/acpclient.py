"""The agent dock's ACP v2 client (Qt-free): one agent process, one chat session at a time.

Built on aclientp (extra `agents`). `AcpClient` runs an asyncio loop on a thread of its own
("datacook-acp"); its methods may be called from any thread (the dock calls them from the GUI
thread) and only schedule work there. What happens is reported as events (the dataclasses
below) through `emit`, which runs on the loop thread: the dock relays them to the GUI thread
through a queued signal, in order.

Flow: `connect(launch, cwd)` starts the agent (a local command over stdio, or a URL) and sends
`initialize` (event `Connected`, with the MCP transports the agent takes); then
`open_session(cwd, http=...)` creates the session (`SessionStarted`, or `AuthRequired`), or
`resume_session(session_id, cwd, http=...)` continues an earlier one (`session/resume` without
replay: the dock shows its own transcript; `SessionStarted(resumed=True)`, or `ResumeFailed`);
`prompt(text)` sends a message, the agent's `session/update`s arrive as `Update`, its
permission requests as `PermissionAsked` (answer with `answer(request_id, option_id)`),
`cancel()` sends `session/cancel`. `Ended` says the connection is gone (`expected`: we
stopped it; otherwise the exit code and the last stderr lines). `list_sessions(cwd)` reports
the agent's saved sessions of a folder (`SessionsListed`), `delete_sessions(ids)` deletes them
where the agent supports `session/delete`.

DataCook's tools reach the agent over **MCP-over-ACP**: when the agent advertises
`session.mcp.acp`, the FastMCP server from `mcp_factory()` (`datacook.mcp.create_server`
on the app's backend) is served through `aclientp.mcp_fastmcp.FastMCPHandler` and registered
with `McpOverAcpProvider`; the session declares it as an `acp` MCP server. Otherwise, if the
agent takes `http` MCP servers, `open_session` declares the in-app HTTP server ("Serve to
agents") the dock started, with its bearer token. Else the session has no tools (the dock
says so).

The streams go through `aclientp.wrap_v1_compat`, so ACP v1 agents (most of the registry
today) are driven through the same v2 client. The compat layer maps `session/resume` onto v1
`session/load` / `session/resume`; `aclientp.v1_compat_info` says which of them (and
`session/list`) a v1 agent has: `Connected.can_resume` / `can_list` (None: a v2 agent, both
assumed). Without `session/list`, `list_sessions` sends nothing.
"""

import asyncio
from collections import deque
import concurrent.futures
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, cast
import uuid

from aclientp import v1_compat_info, wrap_v1_compat
from aclientp.exceptions import InvalidResponseError, ProtocolVersionError, RequestError
from aclientp.mcp_over_acp import McpOverAcpProvider
from aclientp.schema.v2 import (
    CancelledPermissionOutcome,
    CancelSessionNotification,
    CloseSessionRequest,
    DeleteSessionRequest,
    HttpHeader,
    Implementation,
    InitializeRequest,
    ListSessionsRequest,
    LoginAuthRequest,
    McpServerHttp,
    NewSessionRequest,
    PromptRequest,
    RequestPermissionResponse,
    ResumeSessionRequest,
    SelectedPermissionOutcome,
    SystemPrompt,
    TextContent,
    supports,
)
from aclientp.schema.v2.base import is_set
from aclientp.v2.client import Client, ClientSideConnection

from datacook.app.agentconfig import Launch


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine
    import pathlib

    from aclientp.mcp_over_acp import McpServerRegistration
    from aclientp.schema.v2 import (
        InitializeResponse,
        RequestPermissionRequest,
        UpdateSessionNotification,
    )
    from fastmcp import FastMCP


logger = logging.getLogger(__name__)

INITIALIZE_TIMEOUT = 120.0
"""Seconds to wait for `initialize` (npx / uvx may download the agent first)."""
CLOSE_TIMEOUT = 12.0
"""Seconds `close()` waits for the agent to end (`session/close` 2 s; the stdio transport's
shielded teardown: flush, graceful exit and terminate, 2 s each)."""
STDERR_LINES = 20
MCP_SERVER_NAME = "datacook"
AUTH_REQUIRED = -32000
METHOD_NOT_FOUND = -32601
LIST_PAGES = 20
"""Pages of `session/list` read at most (more: the list counts as unknown)."""


# --- events (emitted on the loop thread) ----------------------------------------------------
@dataclass(frozen=True)
class Starting:
    """The agent process starts (or the connection to a remote agent opens)."""

    name: str


@dataclass(frozen=True)
class AuthMethod:
    method_id: str
    name: str
    description: str = ""
    kind: str = "agent"
    """`agent`: `login()` does it; `terminal`: the user runs `command` in a terminal."""
    command: str = ""


@dataclass(frozen=True)
class Connected:
    agent: str
    version: str
    transports: frozenset[str]
    """MCP transports the agent takes on session setup (`acp`, `http`, `stdio`)."""
    auth_methods: tuple[AuthMethod, ...] = ()
    can_resume: bool | None = None
    """Whether `session/resume` works (a v1 agent's `session/load` or `session/resume`);
    None: a v2 agent, it should."""
    can_list: bool | None = None
    """Whether `session/list` works (a v1 agent's `list`); None: a v2 agent, it should."""


@dataclass(frozen=True)
class SessionStarted:
    session_id: str
    tools: str | None
    """How the agent gets DataCook's tools: "acp", "http" or None (no tools)."""
    commands: tuple[tuple[str, str], ...] = ()
    resumed: bool = False
    """An earlier session continued (`resume_session`), not a new one."""


@dataclass(frozen=True)
class ResumeFailed:
    """`session/resume` failed: the agent cannot continue that session."""

    session_id: str
    text: str
    unsupported: bool
    """The agent does not resume sessions at all (method not found)."""


@dataclass(frozen=True)
class SessionsListed:
    """The agent's saved sessions of `cwd` (`session/list`; empty: none or not supported)."""

    cwd: str
    session_ids: frozenset[str]


@dataclass(frozen=True)
class AuthRequired:
    message: str
    methods: tuple[AuthMethod, ...]


@dataclass(frozen=True)
class LoggedIn:
    method_id: str


@dataclass(frozen=True)
class Update:
    """A `session/update` of the current session (the v2 model: `aclientp.schema.v2`)."""

    update: Any
    session_id: str = ""


@dataclass(frozen=True)
class PermissionAsked:
    request_id: str
    request: RequestPermissionRequest


@dataclass(frozen=True)
class PermissionClosed:
    """The request ended without the user's answer (cancelled turn, agent withdrew it)."""

    request_id: str


@dataclass(frozen=True)
class Failed:
    stage: str
    """"start", "session", "prompt", "login" or "cancel"."""
    text: str
    stderr: tuple[str, ...] = ()
    """The agent's last stderr lines ("start")."""


@dataclass(frozen=True)
class Ended:
    expected: bool
    """We stopped it (`close()`, `disconnect()`); else the agent exited or hung up."""
    exit_code: int | None = None
    stderr: tuple[str, ...] = ()


class AcpClient:
    """Talks ACP v2 to one agent; see the module docstring."""

    def __init__(
        self,
        emit: Callable[[object], None],
        *,
        mcp_factory: Callable[[], FastMCP] | None = None,
        client_name: str = "datacook",
        client_version: str = "0",
    ) -> None:
        self._emit = emit
        self._mcp_factory = mcp_factory
        self._client_name = client_name
        self._client_version = client_version
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # loop-thread state
        self._serve_task: asyncio.Task[None] | None = None
        self._start_lock = asyncio.Lock()
        self._stop: asyncio.Event | None = None
        self._stopping = False
        self._conn: ClientSideConnection | None = None
        self._init: InitializeResponse | None = None
        self._launch: Launch | None = None
        self._provider: McpOverAcpProvider | None = None
        self._registration: McpServerRegistration | None = None
        self._permissions: dict[str, asyncio.Future[str | None]] = {}
        self.session_id: str | None = None
        """The current session (set on the loop thread; read anywhere)."""

    # --- thread plumbing ------------------------------------------------------------------
    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                ready = threading.Event()

                def run() -> None:
                    asyncio.set_event_loop(loop)
                    loop.call_soon(ready.set)
                    try:
                        loop.run_forever()
                    finally:
                        with suppress(Exception):
                            loop.run_until_complete(loop.shutdown_asyncgens())
                        loop.close()

                self._thread = threading.Thread(target=run, name="datacook-acp", daemon=True)
                self._thread.start()
                ready.wait(5)
                self._loop = loop
            return self._loop

    def _submit(self, coro: Coroutine[Any, Any, Any]) -> concurrent.futures.Future[Any]:
        future = asyncio.run_coroutine_threadsafe(coro, self._ensure_loop())
        future.add_done_callback(_log_failure)
        return future

    def _send(self, event: object) -> None:
        try:
            self._emit(event)
        except Exception:
            logger.exception("agent dock: event handler failed")

    @property
    def connected(self) -> bool:
        """The agent answered `initialize` and the connection is open."""
        return self._conn is not None

    @property
    def running(self) -> bool:
        """Started (connecting or connected) and not ended yet."""
        task = self._serve_task
        return task is not None and not task.done()

    def supports(self, path: str) -> bool:
        """Whether the agent advertised a capability (dotted camelCase, `session.fork`)."""
        init = self._init
        return init is not None and supports(init.capabilities, path)

    # --- calls (any thread) ---------------------------------------------------------------
    def connect(
        self,
        launch: Launch | Callable[[], Awaitable[Launch]],
        cwd: pathlib.Path,
        *,
        name: str | None = None,
    ) -> concurrent.futures.Future[Any]:
        """Start the agent and initialize the connection (events `Starting`, `Connected`).

        `launch` may be a coroutine function that resolves it on the client's thread (a
        registry agent: fetch its entry, download a binary); `name` is shown meanwhile.
        """
        return self._submit(self._start(launch, cwd, name))

    def open_session(
        self,
        cwd: pathlib.Path,
        *,
        http: tuple[str, dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> concurrent.futures.Future[Any]:
        """Create a session in `cwd` (`http`: url + headers of the HTTP MCP fallback)."""
        return self._submit(self._open_session(cwd, http, system_prompt))

    def resume_session(
        self,
        session_id: str,
        cwd: pathlib.Path,
        *,
        http: tuple[str, dict[str, str]] | None = None,
        system_prompt: str | None = None,
    ) -> concurrent.futures.Future[Any]:
        """Continue an earlier session (no replay); `ResumeFailed` if the agent cannot."""
        return self._submit(self._open_session(cwd, http, system_prompt, resume=session_id))

    def list_sessions(self, cwd: pathlib.Path) -> concurrent.futures.Future[Any]:
        """The agent's saved sessions of `cwd` (event `SessionsListed`)."""
        return self._submit(self._list_sessions(cwd))

    def delete_sessions(self, session_ids: list[str]) -> concurrent.futures.Future[Any]:
        """Delete saved sessions, if the agent supports `session/delete` (else nothing)."""
        return self._submit(self._delete_sessions(session_ids))

    def prompt(self, text: str) -> concurrent.futures.Future[Any]:
        return self._submit(self._prompt(text))

    def cancel(self) -> concurrent.futures.Future[Any]:
        """`session/cancel`; open permission requests are answered "cancelled"."""
        return self._submit(self._cancel())

    def answer(self, request_id: str, option_id: str | None) -> None:
        """The user's answer to a permission request (None: cancelled)."""
        loop = self._loop
        if loop is None:
            return

        def resolve() -> None:
            future = self._permissions.get(request_id)
            if future is not None and not future.done():
                future.set_result(option_id)

        loop.call_soon_threadsafe(resolve)

    def login(self, method_id: str) -> concurrent.futures.Future[Any]:
        return self._submit(self._login(method_id))

    def close_session(self, session_id: str | None = None) -> concurrent.futures.Future[Any]:
        """Leave the current session (the agent keeps running).

        `session_id`: only that one (a resume the dock no longer wants: the current session
        may be another by then).
        """
        return self._submit(self._close_session(session_id))

    def disconnect(self) -> concurrent.futures.Future[Any]:
        """End the agent (event `Ended` with `expected=True`)."""
        return self._submit(self._shutdown())

    def close(self, timeout: float = CLOSE_TIMEOUT, pump: Callable[[], None] | None = None) -> None:
        """End the agent and the loop thread; `pump` runs while waiting (GUI events).

        A tool call of the agent may wait for the GUI thread meanwhile (`AppBackend.call`):
        the caller on the GUI thread passes `pump` so that it can run.
        """
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        future = asyncio.run_coroutine_threadsafe(self._shutdown(), loop)
        deadline = time.monotonic() + timeout + 4  # `_shutdown` may outlast `timeout` a bit
        while not future.done() and time.monotonic() < deadline:
            if pump is not None:
                pump()
            concurrent.futures.wait([future], timeout=0.02)
        if not future.done():
            logger.warning("agent dock: the agent did not stop in time")
            future.cancel()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(2)
        with self._lock:
            self._loop = self._thread = None

    # --- loop thread ----------------------------------------------------------------------
    async def _start(
        self,
        source: Launch | Callable[[], Awaitable[Launch]],
        cwd: pathlib.Path,
        name: str | None,
    ) -> None:
        async with self._start_lock:  # one agent at a time, also for overlapping calls
            if self.running:
                await self._shutdown()
            self._stop = asyncio.Event()
            self._stopping = False
            self._serve_task = asyncio.create_task(
                self._serve(source, cwd, name), name="datacook-agent"
            )

    async def _serve(
        self,
        source: Launch | Callable[[], Awaitable[Launch]],
        cwd: pathlib.Path,
        name: str | None,
    ) -> None:
        stderr: deque[str] = deque(maxlen=STDERR_LINES)
        process: Any = None
        launch: Launch | None = source if isinstance(source, Launch) else None
        stop = self._stop
        assert stop is not None
        self._send(Starting(name or (launch.name if launch is not None else "?")))
        try:
            if launch is None:
                launch = await cast("Callable[[], Awaitable[Launch]]", source)()
            self._launch = launch
            if self._stopping:
                return
            async with AsyncExitStack() as stack:
                if launch.url:
                    from aclientp.ws_transport import connect_remote_transport

                    reader, writer = await stack.enter_async_context(
                        connect_remote_transport(launch.url, headers=launch.headers)
                    )
                else:
                    from aclientp.transports import spawn_stdio_transport

                    program, *args = launch.command
                    # the user's environment (API keys, ...), not aclientp's trimmed default,
                    # filtered by the agent's policy: complete, so no defaults underneath (a
                    # dropped HOME stays dropped)
                    reader, writer, process = await stack.enter_async_context(
                        spawn_stdio_transport(
                            program,
                            *args,
                            env=launch.environ(),
                            inherit_defaults=False,
                            cwd=cwd,
                            on_stderr=stderr.append,
                        )
                    )
                writer, reader = wrap_v1_compat(writer, reader)
                provider = self._provider = McpOverAcpProvider()
                conn = ClientSideConnection(lambda c: _Handler(self, c, provider), writer, reader)
                stack.push_async_callback(conn.close)
                init = await self._initialize(conn)
                self._init = init
                transports = frozenset(
                    name
                    for name in ("acp", "http", "stdio")
                    if self.supports(f"session.mcp.{name}")
                )
                if "acp" in transports and self._mcp_factory is not None:
                    from aclientp.mcp_fastmcp import FastMCPHandler

                    handler = FastMCPHandler(self._mcp_factory())
                    stack.push_async_callback(handler.aclose)
                    registration = provider.register_server(
                        conn, name=MCP_SERVER_NAME, handler=handler
                    )
                    self._registration = registration
                    stack.push_async_callback(registration.dispose)
                if self._stopping:
                    return
                self._conn = conn
                v1 = v1_compat_info(init)
                self._send(
                    Connected(
                        agent_name(init),
                        init.info.version,
                        transports,
                        auth(init, launch),
                        can_resume=v1.can_resume if v1 is not None else None,
                        can_list=v1.supports_list if v1 is not None else None,
                    )
                )
                closed = asyncio.create_task(conn.wait_closed())
                stopped = asyncio.create_task(stop.wait())
                try:
                    await asyncio.wait({closed, stopped}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    closed.cancel()
                    stopped.cancel()
                if self._stopping and self.session_id is not None:
                    with suppress(Exception):
                        await asyncio.wait_for(self._close_session(), 2)
                self._conn = None
        except Exception as e:  # noqa: BLE001 - shown to the user, not raised
            if not self._stopping:
                lines = tuple(stderr)
                self._send(Failed("start", start_error_text(e, launch, lines), lines))
        finally:
            self._conn = None
            self._init = None
            self._registration = None
            self.session_id = None
            self._close_permissions()
            code = getattr(process, "returncode", None) if process is not None else None
            self._send(Ended(self._stopping, code, tuple(stderr)))

    async def _initialize(self, conn: ClientSideConnection) -> InitializeResponse:
        info = Implementation(
            name=self._client_name, title="DataCook", version=self._client_version
        )
        request = InitializeRequest(protocol_version=2, info=info)
        return await asyncio.wait_for(conn.initialize(request), INITIALIZE_TIMEOUT)

    async def _open_session(
        self,
        cwd: pathlib.Path,
        http: tuple[str, dict[str, str]] | None,
        system_prompt: str | None,
        resume: str | None = None,
    ) -> None:
        conn = self._conn
        if conn is None:
            self._send(Failed("session", "the agent is not running"))
            return
        servers: list[Any] = []
        tools: str | None = None
        if self._registration is not None:
            servers.append(self._registration.v2_declaration)
            tools = "acp"
        elif http is not None and self.supports("session.mcp.http"):
            url, headers = http
            header_list = [HttpHeader(name=k, value=v) for k, v in headers.items()]
            servers.append(McpServerHttp(name=MCP_SERVER_NAME, url=url, headers=header_list))
            tools = "http"
        prompt = None
        if system_prompt and self.supports("session.systemPrompt"):
            prompt = SystemPrompt(mode="append", content=[TextContent(text=system_prompt)])
        if resume is not None:
            await self._resume(conn, resume, cwd, servers, prompt, tools)
            return
        request = NewSessionRequest(cwd=str(cwd), mcp_servers=servers)
        if prompt is not None:
            request.system_prompt = prompt
        try:
            response = await conn.new_session(request)
        except RequestError as e:
            if e.code == AUTH_REQUIRED:
                self._send(AuthRequired(error_text(e), auth(self._init, self._launch)))
            else:
                self._send(Failed("session", error_text(e)))
            return
        except Exception as e:  # noqa: BLE001
            if not self._stopping:
                self._send(Failed("session", error_text(e)))
            return
        self.session_id = response.session_id
        commands = response.available_commands if is_set(response.available_commands) else ()
        self._send(SessionStarted(response.session_id, tools, command_pairs(commands)))

    async def _resume(
        self,
        conn: ClientSideConnection,
        session_id: str,
        cwd: pathlib.Path,
        servers: list[Any],
        prompt: SystemPrompt | None,
        tools: str | None,
    ) -> None:
        request = ResumeSessionRequest(session_id=session_id, cwd=str(cwd), mcp_servers=servers)
        if prompt is not None:
            request.system_prompt = prompt
        try:
            response = await conn.resume_session(request)
        except RequestError as e:
            if e.code == AUTH_REQUIRED:
                self._send(AuthRequired(error_text(e), auth(self._init, self._launch)))
            else:
                unsupported = e.code == METHOD_NOT_FOUND
                self._send(ResumeFailed(session_id, error_text(e), unsupported))
            return
        except Exception as e:  # noqa: BLE001
            if not self._stopping:
                self._send(ResumeFailed(session_id, error_text(e), unsupported=False))
            return
        self.session_id = session_id
        commands = response.available_commands if is_set(response.available_commands) else ()
        self._send(SessionStarted(session_id, tools, command_pairs(commands), resumed=True))

    async def _list_sessions(self, cwd: pathlib.Path) -> None:
        conn = self._conn
        if conn is None:
            return
        v1 = v1_compat_info(self._init) if self._init is not None else None
        if v1 is not None and not v1.supports_list:
            return  # a v1 agent without `list`: the bridge would answer -32601
        ids: set[str] = set()
        cursor: str | None = None
        seen: set[str] = set()
        try:
            for _page in range(LIST_PAGES):
                request = ListSessionsRequest(cwd=str(cwd))
                if cursor is not None:
                    request.cursor = cursor
                response = await asyncio.wait_for(conn.list_sessions(request), 10)
                ids.update(s.session_id for s in response.sessions)
                cursor = response.next_cursor if is_set(response.next_cursor) else None
                if cursor is None:
                    break
                if cursor in seen:  # the same page again: not a complete list
                    return
                seen.add(cursor)
            else:
                return  # more pages than we read: incomplete, so no "Continue" check
        except Exception as e:  # noqa: BLE001 - optional: no list, no "Continue" check
            logger.debug("agent dock: session/list failed: %s", error_text(e))
            return
        self._send(SessionsListed(str(cwd), frozenset(ids)))

    async def _delete_sessions(self, session_ids: list[str]) -> None:
        conn = self._conn
        if conn is None or not self.supports("session.delete"):
            return
        for session_id in session_ids:
            with suppress(Exception):  # gone already, or the agent refused: nothing to do
                await asyncio.wait_for(
                    conn.delete_session(DeleteSessionRequest(session_id=session_id)), 5
                )

    async def _prompt(self, text: str) -> None:
        conn, session = self._conn, self.session_id
        if conn is None or session is None:
            self._send(Failed("prompt", "no agent session"))
            return
        request = PromptRequest(
            session_id=session,
            prompt=[TextContent(text=text)],
            idempotency_key=str(uuid.uuid4()),
        )
        try:
            await conn.prompt(request)
        except RequestError as e:
            if e.code == AUTH_REQUIRED:
                self._send(AuthRequired(error_text(e), auth(self._init, self._launch)))
            else:
                self._send(Failed("prompt", error_text(e)))
        except Exception as e:  # noqa: BLE001
            if not self._stopping and self._conn is not None:
                self._send(Failed("prompt", error_text(e)))

    async def _cancel(self) -> None:
        self._close_permissions()
        conn, session = self._conn, self.session_id
        if conn is None or session is None:
            return
        try:
            await conn.cancel(CancelSessionNotification(session_id=session))
        except Exception as e:  # noqa: BLE001
            self._send(Failed("cancel", error_text(e)))

    async def _login(self, method_id: str) -> None:
        conn = self._conn
        if conn is None:
            return
        try:
            await conn.login(LoginAuthRequest(method_id=method_id))
        except Exception as e:  # noqa: BLE001
            self._send(Failed("login", error_text(e)))
            return
        self._send(LoggedIn(method_id))

    async def _close_session(self, session_id: str | None = None) -> None:
        conn = self._conn
        if session_id is None or session_id == self.session_id:
            self._close_permissions()
            session, self.session_id = self.session_id, None
        else:
            session = session_id
        if conn is None or session is None:
            return
        with suppress(Exception):  # left anyway
            await asyncio.wait_for(conn.close_session(CloseSessionRequest(session_id=session)), 5)

    async def _shutdown(self) -> None:
        task = self._serve_task
        if task is None or task.done():
            return
        self._stopping = True
        if self._stop is not None:
            self._stop.set()
        if self._init is None:
            # still starting (registry, download, `initialize`): nothing to close gracefully;
            # the transport's teardown is shielded, so cancelling still ends the process
            task.cancel()
        # `asyncio.wait` neither raises the task's cancellation nor cancels the task
        await asyncio.wait({task}, timeout=CLOSE_TIMEOUT - 3)
        if not task.done():
            task.cancel()
            await asyncio.wait({task}, timeout=CLOSE_TIMEOUT)

    def _close_permissions(self) -> None:
        for request_id, future in list(self._permissions.items()):
            if not future.done():
                future.set_result(None)
                self._send(PermissionClosed(request_id))

    # --- called by the handler (loop thread) ----------------------------------------------
    def _on_update(self, params: UpdateSessionNotification) -> None:
        if params.session_id == self.session_id:
            self._send(Update(params.update, params.session_id))

    async def _on_permission(self, params: RequestPermissionRequest) -> RequestPermissionResponse:
        request_id = uuid.uuid4().hex
        future: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        self._permissions[request_id] = future
        self._send(PermissionAsked(request_id, params))
        try:
            option = await future
        finally:
            self._permissions.pop(request_id, None)
            # withdrawn by the agent (this task cancelled) or answered "cancelled"
            if not future.done() or future.cancelled() or future.result() is None:
                self._send(PermissionClosed(request_id))
        if option is None:
            return RequestPermissionResponse(outcome=CancelledPermissionOutcome())
        return RequestPermissionResponse(outcome=SelectedPermissionOutcome(option_id=option))


class _Handler(Client):
    """The client side of the connection: forwards the agent's messages to `AcpClient`."""

    def __init__(self, owner: AcpClient, conn: Any, provider: McpOverAcpProvider) -> None:
        self.owner = owner
        self.conn = conn
        self.provider = provider

    async def session_update(self, params: UpdateSessionNotification) -> None:
        self.owner._on_update(params)

    async def request_permission(
        self, params: RequestPermissionRequest
    ) -> RequestPermissionResponse:
        return await self.owner._on_permission(params)

    async def mcp_message(self, params: Any) -> Any:
        return (await self.provider.handle_request(self.conn, params)).to_v2()


def _log_failure(future: concurrent.futures.Future[Any]) -> None:
    if not future.cancelled() and (error := future.exception()) is not None:
        logger.error("agent dock: a call failed", exc_info=error)


# --- texts ----------------------------------------------------------------------------------
def agent_name(init: InitializeResponse) -> str:
    info = init.info
    return info.title if is_set(info.title) and info.title else info.name


def auth(init: InitializeResponse | None, launch: Launch | None) -> tuple[AuthMethod, ...]:
    """The agent's auth methods (from `initialize`); terminal ones with the full command."""
    if init is None or not is_set(init.auth_methods):
        return ()
    methods = []
    for method in init.auth_methods:
        description = getattr(method, "description", "")
        args = getattr(method, "args", ())
        methods.append(
            AuthMethod(
                method_id=method.method_id,
                name=method.name,
                description=description if is_set(description) and description else "",
                kind=getattr(method, "type", "agent"),
                command=terminal_command(launch, args if is_set(args) and args else ()),
            )
        )
    return tuple(methods)


def terminal_command(launch: Launch | None, args: Any) -> str:
    """The agent's command line with a terminal auth method's arguments."""
    from datacook.app.agentconfig import join_command

    base = list(launch.command) if launch is not None and launch.command else []
    return join_command([*base, *args]) if base or args else ""


def command_pairs(commands: Any) -> tuple[tuple[str, str], ...]:
    """(name, description) of the agent's slash commands (skills and others skipped)."""
    return tuple(
        (c.name, c.description)
        for c in commands
        if getattr(c, "type", None) == "command" and getattr(c, "name", None)
    )


def error_text(error: BaseException) -> str:
    """A readable one-liner for a failed call (no traceback)."""
    if isinstance(error, RequestError):
        data = error.data
        detail = ""
        if isinstance(data, dict):
            detail = str(data.get("details") or data.get("message") or "")
        elif isinstance(data, str):
            detail = data
        text = str(error.args[1]) if len(error.args) > 1 else str(error)
        return f"{text}: {detail}" if detail and detail not in text else text
    if isinstance(error, TimeoutError):
        return "no answer in time"
    if isinstance(error, ConnectionError):
        return "the connection to the agent was lost"
    return str(error) or type(error).__name__


def start_error_text(error: BaseException, launch: Launch | None, stderr: tuple[str, ...]) -> str:
    """Why the agent did not start, for the chat (English; the dock adds its own frame)."""
    if launch is not None and (
        isinstance(error, FileNotFoundError)
        or (isinstance(error, OSError) and getattr(error, "errno", None) == 2)  # noqa: PLR2004
    ):
        program = launch.command[0] if launch.command else launch.url
        text = f"the program {program!r} was not found"
        if launch.install_hint:
            text += f" (it needs {launch.install_hint})"
        return text
    if isinstance(error, TimeoutError):
        return f"no answer to `initialize` within {INITIALIZE_TIMEOUT:.0f} s"
    if isinstance(error, ProtocolVersionError):
        return f"it does not speak ACP v2 (it answered protocol version {error.received!r})"
    if isinstance(error, InvalidResponseError):
        return "its answer to `initialize` is not valid ACP"
    if isinstance(error, ConnectionError | EOFError):
        return "it exited during startup"
    return error_text(error)
