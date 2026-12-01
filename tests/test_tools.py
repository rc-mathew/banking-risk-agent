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


def test_server_launch_uses_the_model_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "REPOS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="RISK_AGENT_REPOS"):
        tools.params("credit")
    repo = tmp_path / "Bank_GoodCredit_Credit_Risk"
    (repo / "src" / "agent").mkdir(parents=True)
    assert tools.server_file("credit") is None
    (repo / "src" / "agent" / "mcp_server.py").touch()
    assert tools.server_file("credit") == repo / "src" / "agent" / "mcp_server.py"
    p = tools.params("credit")
    assert p.cwd == str(repo) and p.args == ["-m", "src.agent.mcp_server"]
