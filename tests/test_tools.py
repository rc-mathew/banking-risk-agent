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
    assert set(tools.list_tools(fake)) == {"echo", "boom", "ids", "rows"}
    assert tools.call_tool(fake, "echo", {"x": 21}) == {"doubled": 42}


@fake.tool()
def ids(n: int) -> list[int]:
    """The first n ids."""
    return list(range(n))


@fake.tool()
def rows(n: int) -> list[dict]:
    """n dict rows."""
    return [{"i": i} for i in range(n)]


@pytest.mark.parametrize("n", [0, 1, 3])
def test_list_results_come_back_whole(n):
    assert tools.call_tool(fake, "ids", {"n": n}) == list(range(n))
    assert tools.call_tool(fake, "rows", {"n": n}) == [{"i": i} for i in range(n)]


def test_tool_errors_are_raised_not_returned():
    with pytest.raises(RuntimeError, match="boom"):
        tools.call_tool(fake, "boom", {})


def test_reports_which_servers_exist():
    assert tools.is_built("credit")
    assert tools.params("credit").args == ["-m", "risk_agent.credit.server"]
    assert all(tools.is_built(name) for name in tools.SERVERS)


def test_named_servers_stay_open_between_calls():
    args = {"features": {"feature_7": 104000}}
    tools.call_tool("credit", "score_customer", args)
    first = tools._sessions["credit"]
    with pytest.raises(RuntimeError, match="nope"):
        tools.call_tool("credit", "nope", {})  # a tool error keeps the session
    tools.call_tool("credit", "score_customer", args)
    assert tools._sessions["credit"] is first and not first.task.done()
