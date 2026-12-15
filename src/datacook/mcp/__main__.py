"""`python -m datacook.mcp [project | data file]`: the headless MCP server (stdio)."""

from datacook.mcp.cli import serve


if __name__ == "__main__":
    raise SystemExit(serve())
