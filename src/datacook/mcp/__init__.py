"""MCP server: agents build an analysis with DataCook's ops (extra `mcp`, needs fastmcp).

- `tools.py`: the tools (find / describe ops, open, batch, preview, inspect, tree, code,
  save) on a `Backend`; bounded outputs.
- `backend.py`: where changes run: `HeadlessBackend` (a session of its own, `cli.py`) or
  the running app (`datacook.app.agentserver`: GUI thread, undo stack, the user's selection).
- `server.py`: the fastmcp server and the instructions that teach the workflow.
- `cli.py`: `datacook-app mcp [project | data file]` (stdio).
"""
