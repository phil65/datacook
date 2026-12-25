"""Console tools for agents (headless): a real IPython kernel through the MCP client."""

import base64
import json
import os
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest


pytest.importorskip("fastmcp")

from fastmcp import Client
from fastmcp.exceptions import ToolError

from datacook import kernel
from datacook.mcp import console as console_mod
from datacook.mcp.backend import HeadlessBackend
from datacook.mcp.server import create_server


if TYPE_CHECKING:
    import pathlib


PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5E"
    "rkJggg=="
)
"""A 1 x 1 PNG."""
needs_kernel = pytest.mark.skipif(not kernel.available(), reason="needs the extra 'console'")


@pytest.fixture
def csv(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "t.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_csv(path, index=False)
    return path


async def call(client: Client, tool: str, /, **args: Any) -> tuple[dict[str, Any], list[Any]]:
    result = await client.call_tool(tool, args)
    text = json.loads(result.content[0].text)  # ty: ignore[unresolved-attribute]
    return text, result.content[1:]


@needs_kernel
async def test_console_round_trip(csv: pathlib.Path) -> None:
    backend = HeadlessBackend()
    try:
        async with Client(create_server(backend)) as client:
            opened, _ = await call(client, "open", path=str(csv))
            sent, _ = await call(client, "console_send")
            assert sent | {"note": ""} == {
                "sent": opened["id"],
                "as": "df",
                "rows": 3,
                "columns": 2,
                "note": "",
            }
            ran, _ = await call(
                client, "console_run", code="print(len(df)); df['c'] = df.a * 2\ndf.c.sum()"
            )
            assert ran == {"cell": 1, "status": "ok", "stdout": "3\n", "result": "12"}
            code = (
                "from IPython.display import Image, HTML, display\nimport base64\n"
                f"display(Image(data=base64.b64decode('{PNG}')))\n"
                "display(HTML('<b>bold</b> text'))"
            )
            shown, images = await call(client, "console_run", code=code)
            assert shown["displayed"] == ["[image 1: image/png]", "bold  text"]
            assert len(images) == 1
            assert images[0].type == "image"
            assert base64.b64decode(images[0].data).startswith(b"\x89PNG")
            failed, _ = await call(client, "console_run", code="1 / 0")
            assert failed["status"] == "error"
            assert failed["error"] == "ZeroDivisionError: division by zero"
            assert "----> 1 1 / 0" in failed["traceback"]
            stuck, _ = await call(
                client, "console_run", code="import time\nwhile True: time.sleep(0.05)", timeout=1
            )
            assert stuck["timed_out"] == "interrupted after the timeout"
            assert stuck["error"].startswith("KeyboardInterrupt")
            await call(client, "console_run", code="label = 'ok'; big = list(range(10_000))")
            variables, _ = await call(client, "console_vars")
            assert variables["variables"] == [  # no modules, nothing of IPython's own
                "df: DataFrame shape (3, 3)",
                "label: str = 'ok'",
                "big: list len 10000",
            ]
            step, _ = await call(client, "console_step_code")
            assert step["after"] == opened["id"]
            assert "df['c'] = df.a * 2" in step["code"]
            assert "1 / 0" not in step["code"]  # failed cells are left out
            added, _ = await call(
                client,
                "batch",
                steps=[{"op": "custom_code", "params": {"code": step["code"]}}],
            )
            assert added["steps"][0]["columns"] == {"added": {"c": "int64"}}
            await call(client, "console_send", name="other")
            named, _ = await call(client, "console_run", code="other.shape")
            assert named["result"] == "(3, 3)"  # the current step: the custom code one
            message = await _fail(client, "console_send", name="not a name")
            assert "not a Python variable name" in message
            lost, _ = await call(client, "console_run", code="import os; os._exit(1)", timeout=20)
            assert lost["error"].startswith("KernelLost")
            fresh, _ = await call(client, "console_run", code="'back'")
            assert fresh["result"] == "'back'"
            await call(client, "console_run", code="z = 1")
            await call(client, "console_restart")
            empty, _ = await call(client, "console_vars")
            assert empty == {"variables": [], "note": "no variables yet"}
            pid = backend.console().kernel._manager.provisioner.pid  # ty: ignore[unresolved-attribute]
    finally:
        backend.close()
    assert not _alive(pid)  # ended with the server


async def _fail(client: Client, tool: str, /, **args: Any) -> str:
    with pytest.raises(ToolError) as info:
        await client.call_tool(tool, args)
    return str(info.value)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


async def test_console_needs_code_permission(csv: pathlib.Path) -> None:
    backend = HeadlessBackend(allow_code=False)
    async with Client(create_server(backend)) as client:
        await call(client, "open", path=str(csv))
        for tool, args in (
            ("console_run", {"code": "1"}),
            ("console_send", {}),
            ("console_vars", {}),
            ("console_interrupt", {}),
            ("console_restart", {}),
            ("console_step_code", {}),
        ):
            assert "switched off for agents" in await _fail(client, tool, **args)
    assert backend._console is None  # no kernel was started
    backend.session.close()


async def test_console_without_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernel, "available", lambda: False)
    backend = HeadlessBackend()
    async with Client(create_server(backend)) as client:
        assert "datacook-app[console]" in await _fail(client, "console_run", code="1")
    backend.session.close()


def test_user_variables_are_short() -> None:
    namespace = {
        "_hidden": 1,
        "In": [],
        "pd": pd,
        "n": 3,
        "text": "x" * 100,
        "frame": pd.DataFrame({"a": range(5)}),
        "items": {"a": 1},
        "json": json,  # a module
    }
    assert json.loads(kernel.user_variables(namespace)) == [
        {"name": "n", "type": "int", "value": "3"},
        {"name": "text", "type": "str", "len": 100},
        {"name": "frame", "type": "DataFrame", "shape": [5, 1]},
        {"name": "items", "type": "dict", "len": 1},
    ]


def test_variables_of_a_request_that_did_not_run() -> None:
    with pytest.raises(RuntimeError, match="did not answer"):
        kernel.parse_variables({"status": "aborted"})


def test_a_cell_behind_a_stuck_one_does_not_run_later(tmp_path: pathlib.Path) -> None:
    release, log = tmp_path / "release", tmp_path / "log.txt"
    stuck = (
        "import pathlib, time\n"
        f"release = pathlib.Path({str(release)!r})\n"
        "while not release.exists():\n"
        "    try:\n"
        "        time.sleep(0.05)\n"
        "    except KeyboardInterrupt:\n"
        "        pass\n"
    )
    append = f"n = open({str(log)!r}, 'a').write('x')"
    console = kernel.HeadlessKernel()
    try:
        console.run("n = 0", timeout=60)
        first = console.run(stuck, timeout=1, grace=0.5)
        assert console_mod.execution_result(first)[0]["status"].startswith("still running")
        second = console.run(append, timeout=1, grace=0.5)
        nothing_ran = {"status": "not started (the console was busy); nothing ran"}
        assert console_mod.execution_result(second)[0] == nothing_ran
        with pytest.raises(kernel.KernelBusy):
            console.evaluate("n", timeout=0.5)
        release.touch()  # the first cell ends now
        assert console.run("n", timeout=60).result == {"text/plain": "0"}
        assert not log.exists()
        assert console.run(append, timeout=60).status == "ok"
        assert log.read_text(encoding="utf-8") == "x"
    finally:
        console.shutdown()


def test_a_console_that_ends_under_a_stuck_cell_is_reported(tmp_path: pathlib.Path) -> None:
    release = tmp_path / "release"
    stuck = (
        "import os, pathlib, time\n"
        f"while not pathlib.Path({str(release)!r}).exists():\n"
        "    try:\n"
        "        time.sleep(0.05)\n"
        "    except KeyboardInterrupt:\n"
        "        pass\n"
        "os._exit(1)"
    )
    console = kernel.HeadlessKernel()
    try:
        assert console.run(stuck, timeout=1, grace=0.5).status is None
        release.touch()
        lost = console.run("1", timeout=60)  # its variables are gone: not run in a new one
        assert (lost.error or {})["ename"] == "KernelLost"
        assert console.run("1", timeout=60).result == {"text/plain": "1"}
    finally:
        console.shutdown()


def test_execution_results_are_bounded() -> None:
    execution = kernel.Execution("x", msg_id="m")
    execution.started = True
    execution.reply({"status": "ok"})
    execution.stdout = "y" * 20_000
    execution.displays = [{"image/png": PNG}] * 6 + [{"text/plain": "z" * 10_000}]
    data, images = console_mod.execution_result(execution)
    assert len(data["stdout"]) < console_mod.MAX_STREAM + 100
    assert "characters cut" in data["stdout"]
    assert len(images) == console_mod.MAX_IMAGES
    assert data["displayed"][4].endswith("left out: 72 bytes or more than 4]")
    assert len(data["displayed"][-1]) < console_mod.MAX_RESULT + 100
    queued = kernel.Execution("x")
    assert console_mod.execution_result(queued)[0] == {
        "status": "not started (the console was busy); nothing ran"
    }
    queued.msg_id = "m"  # the kernel has it
    assert "it may still run" in console_mod.execution_result(queued)[0]["status"]
