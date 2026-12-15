"""Console script `datacook-app`: `datacook-app mcp [project | data file] [options]`.

The GUI is the `datacook` script (a GUI script: no console on Windows, so no stdio); this
one is for the terminal and for agents. `mcp` serves a headless session over stdio.
"""

import argparse
import logging
import pathlib
import sys
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="datacook-app", description="DataCook on the command line (the GUI: `datacook`)."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    mcp = commands.add_parser(
        "mcp",
        help="serve a DataCook session to agents (MCP over stdio)",
        description=(
            "Serve a headless DataCook session to agents (MCP over stdio). The agent opens "
            "data, adds steps and reads their code; a project / data file given here is "
            "opened first."
        ),
    )
    mcp.add_argument("path", nargs="?", type=pathlib.Path, help="project or data file to open")
    mcp.add_argument(
        "--no-code",
        action="store_true",
        help="agents may not run Python code (custom code steps, recipes with code, the console)",
    )
    mcp.add_argument(
        "--trust-project-code",
        action="store_true",
        help="run the code steps of the project given here (without: they stay blocked; "
        "recipes need the user's approval in the app either way)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "mcp":
        return serve_args(args)
    return 2


def serve(argv: Sequence[str] | None = None) -> int:
    """`python -m datacook.mcp`: the `mcp` command's arguments."""
    return main(["mcp", *(sys.argv[1:] if argv is None else argv)])


def serve_args(args: argparse.Namespace) -> int:
    from datacook import allocator

    allocator.configure()  # before pyarrow is imported
    try:
        from datacook.mcp.backend import HeadlessBackend, is_project
        from datacook.mcp.server import create_server
        from datacook.mcp.tools import Tools
    except ImportError as e:  # fastmcp missing
        print(f"datacook-app mcp needs the extra 'mcp' (datacook-app[mcp]): {e}", file=sys.stderr)
        return 1
    from fastmcp.exceptions import ToolError

    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)  # stdout is the protocol
    backend = HeadlessBackend(allow_code=not args.no_code)
    path: pathlib.Path | None = args.path
    if path is not None:
        try:
            if is_project(path):
                opened = backend.open_project(
                    path.expanduser().resolve(), run_code=args.trust_project_code
                )
                if opened.blocked:
                    print(
                        f"{len(opened.blocked)} code steps of {path} are blocked "
                        "(--trust-project-code runs them)",
                        file=sys.stderr,
                    )
            else:
                Tools(backend).open(str(path))
        except (OSError, ValueError, KeyError, ToolError) as e:
            print(f"Cannot open {path}: {e}", file=sys.stderr)
            backend.session.close()
            return 1
    try:
        # the MCP SDK diverts fd 1 to stderr while serving: print() in code steps is safe
        create_server(backend).run(transport="stdio", show_banner=False)
    finally:
        backend.close()  # the console's kernel
        backend.session.close()
    return 0
