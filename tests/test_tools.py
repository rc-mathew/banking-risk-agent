"""MCP client tests. Offline: a tiny in-process server stands in for the model repos."""

import pytest
from mcp.server.mcpserver import MCPServer

from risk_agent import tools

fake = MCPServer(name="fake")


@fake.tool()
def echo(x: int) -> dict:
    """Return x doubled."""
    return {"doubled": x * 2}


@fake.tool()
def boom() -> dict:
    """Always fails."""
    raise ValueError("bad input")


def test_lists_and_calls_tools_in_process():
    assert set(tools.list_tools(fake)) == {"echo", "boom"}
    assert tools.call_tool(fake, "echo", {"x": 21}) == {"doubled": 42}


def test_tool_errors_are_raised_not_returned():
    with pytest.raises(RuntimeError, match="boom"):
        tools.call_tool(fake, "boom", {})


def test_reports_which_servers_exist():
    assert tools.is_built("credit")
    assert tools.params("credit").args == ["-m", "risk_agent.credit.server"]
    assert not tools.is_built("fraud")  # update as each model is copied in
