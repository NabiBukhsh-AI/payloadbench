"""A tiny MCP server with invented data, for trying out `payloadbench record`."""

import json

from mcp.server.mcpserver import MCPServer

server = MCPServer("example-issues")

ISSUES = [
    {
        "id": number,
        "title": f"Example issue {number}",
        "state": "open" if number % 3 else "closed",
        "body": "A longer description that an agent rarely needs in a list. " * 3,
        "url": f"https://example.com/issues/{number}",
    }
    for number in range(1, 13)
]


@server.tool()
def list_issues(state: str) -> str:
    """List the issues in one state."""
    # Returning the list itself would send one text block per issue instead of one JSON document.
    return json.dumps([issue for issue in ISSUES if issue["state"] == state])


if __name__ == "__main__":
    server.run()
