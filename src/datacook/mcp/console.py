"""The console for agents: run code in the IPython kernel, send tables, list variables.

`Console` is what the console tools use; `HeadlessConsole` runs its own kernel
(`kernel.HeadlessKernel`, no Qt) for `datacook-app mcp`, the app's `AgentConsole`
(`app/agentconsole.py`) drives the Console dock, so the user sees every agent cell.
`execution_result()` turns an `Execution` into a bounded tool result: text as JSON, images
as MCP image content.

The console runs arbitrary Python: its tools exist only where agents may run code.
"""

import json
import re
import threading
from typing import TYPE_CHECKING, Any, Protocol

from mcp.types import ImageContent, TextContent

from datacook import frameshare, kernel


if TYPE_CHECKING:
    from datacook.engine.session import Session
    from datacook.kernel import Execution


MAX_STREAM = 8_000
"""Characters of stdout / stderr (the start and the end, the middle cut)."""
MAX_RESULT = 4_000
"""Characters of a result's or a display's text."""
MAX_TRACEBACK = 25
"""Last lines of a traceback."""
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 2_000_000
IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
DEFAULT_TIMEOUT = 30.0
MAX_TIMEOUT = 600.0
GRACE = 5.0
"""Seconds an interrupted cell gets to end."""
_TAGS = re.compile(r"<[^>]+>")
_DEFAULT_REPR = re.compile(r"^<[\w.]+ object( at 0x[0-9a-f]+)?>$")
"""`<IPython.core.display.HTML object>`: the other mime types say more."""
_SPACE = re.compile(r"\n\s*\n+")


class Console(Protocol):
    """The kernel an agent works in (headless or the app's Console dock)."""

    def run(self, code: str, timeout: float) -> Execution: ...

    def send(self, node_id: str, name: str) -> Execution:
        """Make the step's table `name` in the kernel."""
        ...

    def variables(self) -> list[dict[str, Any]]: ...

    def interrupt(self) -> None: ...

    def restart(self) -> None: ...

    def step_code(self) -> tuple[str | None, str]:
        """The step whose table is `df` in the console, and the code that changed it since."""
        ...

    def close(self) -> None: ...


class HeadlessConsole:
    """A kernel of its own (started on first use, ended by `close`)."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.kernel = kernel.HeadlessKernel()
        self.share = frameshare.FrameShare()
        self.sent_node: str | None = None
        self._lock = threading.Lock()

    def run(self, code: str, timeout: float) -> Execution:
        return self.kernel.run(code, timeout, grace=GRACE)

    def send(self, node_id: str, name: str) -> Execution:
        frame = self.session.materialize(node_id)
        with self._lock:  # one shared file at a time
            path = self.share.dump(frame)
            try:
                execution = self.kernel.run(kernel.load_code(path, name), MAX_TIMEOUT, silent=True)
            finally:
                frameshare.discard(path)  # loaded (and deleted by the load) or failed
        if execution.status == "ok" and name == kernel.VAR:
            self.kernel.log.table_sent(execution.msg_id or "")
            self.sent_node = node_id
        return execution

    def variables(self) -> list[dict[str, Any]]:
        return kernel.parse_variables(self.kernel.evaluate(kernel.VARIABLES_EXPRESSION))

    def interrupt(self) -> None:
        self.kernel.interrupt()

    def restart(self) -> None:
        self.kernel.restart()
        self.sent_node = None

    def step_code(self) -> tuple[str | None, str]:
        return self.sent_node, self.kernel.log.step_code()

    def close(self) -> None:
        self.kernel.shutdown()
        self.share.close()


# --- results -----------------------------------------------------------------------------


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n… ({len(text) - limit} characters cut) …\n{text[-tail:]}"


def _text_of(data: dict[str, Any]) -> str | None:
    """Plain text of a mime bundle; HTML without its tags if there is no plain text."""
    text = data.get("text/plain")
    if isinstance(text, str) and not (_DEFAULT_REPR.match(text) and len(data) > 1):
        return _clip(text, MAX_RESULT)
    if isinstance(html := data.get("text/html"), str):
        text = _SPACE.sub("\n", _TAGS.sub(" ", html)).strip()
        return _clip(text, MAX_RESULT)
    if isinstance(md := data.get("text/markdown"), str):
        return _clip(md, MAX_RESULT)
    return _clip(text, MAX_RESULT) if isinstance(text, str) else None


def execution_result(execution: Execution) -> tuple[dict[str, Any], list[ImageContent]]:
    """A bounded summary of a cell (JSON data) and its images."""
    out: dict[str, Any] = {}
    if execution.execution_count is not None:
        out["cell"] = execution.execution_count
    if not execution.started and execution.status is None:
        out["status"] = (
            "not started (the console was busy); nothing ran"
            if execution.msg_id is None
            else "not started yet (the console does not react); it may still run"
        )
        return out, []
    out["status"] = execution.status or "still running (did not stop after the interrupt)"
    if execution.timed_out:
        out["timed_out"] = "interrupted after the timeout"
    if execution.stdout:
        out["stdout"] = _clip(kernel.strip_ansi(execution.stdout), MAX_STREAM)
    if execution.stderr:
        out["stderr"] = _clip(kernel.strip_ansi(execution.stderr), MAX_STREAM)
    if execution.result is not None and (text := _text_of(execution.result)) is not None:
        out["result"] = text
    images: list[ImageContent] = []
    shown: list[str] = []
    for data in execution.displays:
        image = next((m for m in IMAGE_TYPES if m in data), None)
        if image is not None:
            raw = data[image]
            size = len(raw) * 3 // 4 if isinstance(raw, str) else 0
            if len(images) < MAX_IMAGES and isinstance(raw, str) and size <= MAX_IMAGE_BYTES:
                images.append(ImageContent(type="image", data=raw.strip(), mime_type=image))
                shown.append(f"[image {len(images)}: {image}]")
            else:
                shown.append(f"[{image} left out: {size:,} bytes or more than {MAX_IMAGES}]")
        elif (text := _text_of(data)) is not None:
            shown.append(text)
    if shown:
        out["displayed"] = shown
    if execution.error is not None:
        error = execution.error
        lines = [x for line in error.get("traceback", []) for x in str(line).splitlines()]
        out["error"] = f"{error.get('ename')}: {error.get('evalue')}"
        if lines:
            out["traceback"] = "\n".join(lines[-MAX_TRACEBACK:])
    return out, images


def as_content(data: dict[str, Any], images: list[ImageContent]) -> list[Any]:
    return [TextContent(type="text", text=json.dumps(data, ensure_ascii=False)), *images]
