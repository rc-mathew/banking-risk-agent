"""The four model servers and a client to call them over MCP.

Each model is copied into this repo (src/risk_agent/<name>/) and serves itself over stdio MCP,
so one clone and one venv run the whole agent. The agent sees the models exactly as any MCP
host would.
"""

from __future__ import annotations

import asyncio
import json
import sys
from importlib.util import find_spec

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from policy_rag.tracing import traceable

# name: module that runs the MCP server over stdio
SERVERS = {
    "credit": "risk_agent.credit.server",
    "fraud": "risk_agent.fraud.server",
    "categoriser": "risk_agent.categoriser.server",
    "policy": "risk_agent.policy.server",
}


def is_built(name: str) -> bool:
    try:
        return find_spec(SERVERS[name]) is not None
    except ModuleNotFoundError:  # the model's package is not copied in yet
        return False


def params(name: str) -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=["-m", SERVERS[name]])


async def _list(target) -> list[str]:
    async with Client(target) as client:
        return [t.name for t in (await client.list_tools()).tools]


async def _call(target, tool: str, arguments: dict) -> dict | list:
    async with Client(target) as client:
        result = await client.call_tool(tool, arguments)
    if getattr(result, "is_error", False):
        raise RuntimeError(f"MCP tool {tool} failed: {result.content[0].text}")
    # A list return is split into one text block per item but arrives whole, wrapped as
    # {"result": [...]}, in structured_content. A plain dict return has no structured_content.
    if result.structured_content is not None:
        return result.structured_content["result"]
    return json.loads(result.content[0].text)


# shortcut: one subprocess per call (the credit model reloads each time, ~1-2 s);
# keep sessions open once the coordinator makes many calls per case.
def list_tools(server) -> list[str]:
    """`server`: a name from SERVERS, or an MCP server object (tests connect in-process)."""
    return asyncio.run(_list(params(server) if isinstance(server, str) else server))


@traceable(run_type="tool", name="mcp_tool")
def call_tool(server, tool: str, arguments: dict) -> dict | list:
    return asyncio.run(_call(params(server) if isinstance(server, str) else server, tool, arguments))
