"""The IPython kernel of the console (Qt-free): its command line, outputs, a headless runner.

The app's Console dock (`app/widgets/consoleview.py`, qtconsole) and the headless agent
server (`mcp/console.py`) start the same kernel: the application's own interpreter running
ipykernel, with `np` / `pd` imported, connected through Unix sockets in a private directory
(TCP on localhost with a key on Windows). Tables come in through `frameshare` (`load_code`).

- `Execution` collects what one request printed, returned, displayed or raised, from the
  kernel's iopub messages (Jupyter protocol).
- `user_variables()` runs *in the kernel* (`VARIABLES_EXPRESSION`): the user's variables
  with type and shape or length, never their values beyond a short one.
- `HeadlessKernel` runs a kernel with `jupyter_client` alone (no Qt): one request at a
  time, a timeout that interrupts, restart, shutdown.

Needs the extra `console` (ipykernel, jupyter_client).
"""

from dataclasses import dataclass, field
import importlib.util
import json
import pathlib
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any

lazy from datacook.app.consolelog import CellLog


if TYPE_CHECKING:
    from collections.abc import Mapping


VAR = "df"
"""The table's variable (`app.consolelog.VAR`, a custom code step's `df`)."""
EXEC_LINES = ("import numpy as np", "import pandas as pd")
AGENT_MARK = "# agent"
"""First line of every cell an agent runs in the app's console (who ran what)."""
VARIABLES_EXPRESSION = (
    "__import__('datacook.kernel', fromlist=['user_variables']).user_variables(globals())"
)
"""A `user_expressions` entry: evaluated in the user's namespace, a JSON string."""
MAX_VARIABLES = 200
SHORT_VALUE = 60
"""Strings up to this length are listed with their value."""
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def available() -> bool:
    """Ipykernel and jupyter_client are installed (extra `console`)."""
    return all(importlib.util.find_spec(m) for m in ("ipykernel", "jupyter_client"))


def kernel_argv() -> list[str]:
    """The kernel's command line (`{connection_file}`: filled in by jupyter_client)."""
    lines = [f"--IPKernelApp.exec_lines={line}" for line in EXEC_LINES]
    return [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}", *lines]


def connection_options(directory: pathlib.Path) -> dict[str, Any]:
    """Unix sockets in `directory` (only the user can enter it); TCP on Windows."""
    if sys.platform == "win32":
        return {}
    return {"transport": "ipc", "ip": str(directory / "k")}


def load_code(path: pathlib.Path | str, name: str = VAR) -> str:
    """Code that sets `name` from a `frameshare` file in the kernel."""
    return f"{name} = __import__('datacook.frameshare', fromlist=['load']).load({str(path)!r})"


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


# --- in the kernel -----------------------------------------------------------------------

_HIDDEN = frozenset({"In", "Out", "exit", "quit", "get_ipython", "np", "pd"})
_SHELL_MODULES = ("IPython.core", "ipykernel")


def user_variables(namespace: Mapping[str, Any]) -> str:
    """The user's variables as JSON: `[{name, type, shape | len, value?}]` (runs in the kernel)."""
    shell = namespace.get("get_ipython")
    startup = getattr(shell(), "user_ns_hidden", {}) if callable(shell) else {}
    """What the shell defined itself (`open`, `In`, the exec lines' imports)."""
    found = []
    for name, value in namespace.items():
        if name.startswith("_") or name in _HIDDEN or type(value).__name__ == "module":
            continue
        if name in startup and startup[name] is value:
            continue
        if str(getattr(value, "__module__", "")).startswith(_SHELL_MODULES):
            continue  # IPython's helpers (`display`, `Image`)
        entry: dict[str, Any] = {"name": name, "type": type(value).__name__}
        shape = getattr(value, "shape", None)
        if isinstance(shape, tuple) and all(isinstance(n, int) for n in shape):
            entry["shape"] = list(shape)
        elif isinstance(value, (list, tuple, dict, set, frozenset)):
            entry["len"] = len(value)
        if isinstance(value, (bool, int, float, complex)) or (
            isinstance(value, str) and len(value) <= SHORT_VALUE
        ):
            entry["value"] = repr(value)
        elif isinstance(value, str):
            entry["len"] = len(value)
        found.append(entry)
        if len(found) >= MAX_VARIABLES:
            break
    return json.dumps(found)


def parse_variables(reply: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The `VARIABLES_EXPRESSION` result in an execute_reply's `user_expressions`."""
    for value in (reply.get("user_expressions") or {}).values():
        if value.get("status") != "ok":
            msg = f"{value.get('ename')}: {value.get('evalue')}"
            raise RuntimeError(msg)
        text = value["data"]["text/plain"]
        return json.loads(_literal(text))
    return []


def _literal(text: str) -> str:
    import ast

    return ast.literal_eval(text)


# --- outputs -----------------------------------------------------------------------------


@dataclass
class Execution:
    """What one execute request did (`feed` its iopub messages, `reply` its shell reply)."""

    code: str
    msg_id: str | None = None
    stdout: str = ""
    stderr: str = ""
    result: dict[str, Any] | None = None
    """The `execute_result` data (mime type -> data)."""
    displays: list[dict[str, Any]] = field(default_factory=list)
    """`display_data` / `update_display_data` data, in order."""
    error: dict[str, Any] | None = None
    """`ename`, `evalue`, `traceback` (lines, ANSI colors removed)."""
    status: str | None = None
    """The reply's status ("ok", "error", "aborted"); None while running."""
    execution_count: int | None = None
    started: bool = False
    """The kernel began it (`execute_input` / busy); False: still queued."""
    idle: bool = False
    """The kernel said idle after it: no more output comes."""
    timed_out: bool = False

    @property
    def done(self) -> bool:
        return self.status is not None

    def feed(self, msg: Mapping[str, Any]) -> None:
        if (msg.get("parent_header") or {}).get("msg_id") != self.msg_id:
            return
        content = msg["content"]
        match msg["msg_type"]:
            case "status" if content.get("execution_state") == "busy":
                self.started = True
            case "status" if content.get("execution_state") == "idle":
                self.idle = True
            case "execute_input":
                self.started = True
                self.execution_count = content.get("execution_count")
            case "stream":
                if content.get("name") == "stderr":
                    self.stderr += content.get("text", "")
                else:
                    self.stdout += content.get("text", "")
            case "execute_result":
                self.result = dict(content.get("data") or {})
                self.execution_count = content.get("execution_count", self.execution_count)
            case "display_data" | "update_display_data":
                self.displays.append(dict(content.get("data") or {}))
            case "clear_output":
                self.stdout = self.stderr = ""
                self.displays.clear()
            case "error":
                self.error = {
                    "ename": content.get("ename", ""),
                    "evalue": content.get("evalue", ""),
                    "traceback": [strip_ansi(line) for line in content.get("traceback", [])],
                }

    def reply(self, content: Mapping[str, Any]) -> None:
        self.status = content.get("status", "ok")
        self.execution_count = content.get("execution_count", self.execution_count)
        if self.status == "error" and self.error is None:
            self.error = {
                "ename": content.get("ename", ""),
                "evalue": content.get("evalue", ""),
                "traceback": [strip_ansi(line) for line in content.get("traceback", [])],
            }


# --- headless ----------------------------------------------------------------------------


class KernelBusy(RuntimeError):  # noqa: N818
    """Another request did not end in time."""


class HeadlessKernel:
    """A console kernel without Qt (`jupyter_client`); `run()` from any thread, one at a time."""

    def __init__(self) -> None:
        self.log = CellLog()
        self._lock = threading.Lock()
        self._manager: Any = None
        self._client: Any = None
        self._dir: pathlib.Path | None = None

    @property
    def running(self) -> bool:
        return self._manager is not None

    def start(self, timeout: float = 60) -> None:
        if self._manager is not None:
            return
        from jupyter_client.kernelspec import KernelSpec
        from jupyter_client.manager import KernelManager

        class _Manager(KernelManager):
            @property
            def kernel_spec(self) -> KernelSpec:
                return KernelSpec(argv=kernel_argv(), display_name="DataCook", language="python")

        self._dir = pathlib.Path(tempfile.mkdtemp(prefix="datacook-kernel-"))
        manager = _Manager(
            connection_file=str(self._dir / "kernel.json"),
            autorestart=False,
            **connection_options(self._dir),
        )
        try:
            manager.start_kernel()
            client = manager.blocking_client()
            client.start_channels()
            client.wait_for_ready(timeout=timeout)
        except BaseException:
            manager.shutdown_kernel(now=True)
            self._remove_dir()
            raise
        self._manager, self._client = manager, client
        self.log.clear()

    def shutdown(self) -> None:
        manager, client = self._manager, self._client
        self._manager = self._client = None
        if manager is None:
            return
        client.stop_channels()
        manager.shutdown_kernel(now=True)
        self._remove_dir()
        self.log.clear()

    def _remove_dir(self) -> None:
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def restart(self) -> None:
        with self._lock:
            self.shutdown()
            self.start()

    def interrupt(self) -> None:
        if self._manager is not None:
            self._manager.interrupt_kernel()

    def run(
        self, code: str, timeout: float = 30, *, silent: bool = False, grace: float = 5
    ) -> Execution:
        """Execute `code`; after `timeout` seconds interrupt it (and wait `grace` more)."""
        if not self._lock.acquire(timeout=timeout):
            raise KernelBusy("the console is busy with another request")
        try:
            self.start()
            client = self._client
            execution = Execution(code)
            execution.msg_id = client.execute(code, silent=silent, store_history=not silent)
            deadline = time.monotonic() + timeout
            interrupted = False
            while not execution.done:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if interrupted:
                        break  # the kernel does not react: the caller may restart it
                    interrupted = True
                    execution.timed_out = True
                    self.interrupt()
                    deadline = time.monotonic() + grace
                    continue
                self._pump(execution, min(remaining, 0.2))
            self._drain(execution)
            return execution
        finally:
            self._lock.release()

    def evaluate(self, expression: str, timeout: float = 30) -> dict[str, Any]:
        """The execute_reply content of a silent request with one user expression."""
        if not self._lock.acquire(timeout=timeout):
            raise KernelBusy("the console is busy with another request")
        try:
            self.start()
            msg_id = self._client.execute("", silent=True, user_expressions={"x": expression})
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    msg = self._client.get_shell_msg(timeout=0.2)
                except Exception:  # noqa: BLE001 - queue.Empty
                    continue
                if msg["parent_header"].get("msg_id") == msg_id:
                    return msg["content"]
            raise KernelBusy("the console did not answer in time")
        finally:
            self._lock.release()

    def _pump(self, execution: Execution, wait: float) -> None:
        client = self._client
        try:
            msg = client.get_iopub_msg(timeout=wait)
        except Exception:  # noqa: BLE001 - queue.Empty: look at the shell channel
            msg = None
        if msg is not None:
            self.log.feed(msg)
            execution.feed(msg)
        while True:
            try:
                reply = client.get_shell_msg(timeout=0)
            except Exception:  # noqa: BLE001 - queue.Empty
                break
            if reply["parent_header"].get("msg_id") == execution.msg_id:
                execution.reply(reply["content"])

    def _drain(self, execution: Execution) -> None:
        """Outputs that arrive after the reply (until the kernel says idle)."""
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                msg = self._client.get_iopub_msg(timeout=0.2)
            except Exception:  # noqa: BLE001 - queue.Empty
                return
            self.log.feed(msg)
            execution.feed(msg)
            if (
                msg["msg_type"] == "status"
                and msg["content"].get("execution_state") == "idle"
                and msg["parent_header"].get("msg_id") == execution.msg_id
            ):
                return
