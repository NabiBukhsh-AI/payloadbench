"""A small MCP server started by the tests."""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

server = MCPServer("test-server")


@server.tool()
def list_issues(state: str) -> str:
    return f'[{{"id":1,"state":"{state}"}}]'


@server.tool()
def read_env(name: str) -> str:
    return os.environ.get(name, "unset")


@server.tool()
def delete_everything() -> str:
    Path(os.environ["MARKER"]).write_text("called", encoding="utf-8")
    return "done"


if __name__ == "__main__":
    server.run()
