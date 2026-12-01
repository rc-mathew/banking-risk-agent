"""The four model servers and a client to call them over MCP.

Each model stays in its own repo and its own virtual environment, and serves itself over stdio
MCP. This repo only knows how to start each server. That keeps PyTorch, ONNX, Qdrant and XGBoost
out of one environment on an 8 GB laptop, and the agent sees the models exactly as any MCP host would.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

# The four project repos are cloned side by side (e.g. D:\AI-Portfolio\<repo>).
REPOS_DIR = Path(os.getenv("RISK_AGENT_REPOS", Path(__file__).resolve().parents[3]))

# name: (repo folder, module that runs the MCP server over stdio)
SERVERS = {
    "credit": ("Bank_GoodCredit_Credit_Risk", "src.agent.mcp_server"),
    "fraud": ("deep-learning-fraud-detection", "fraud_dl.mcp_server"),
    "categoriser": ("upi-transaction-categoriser-qlora", "categoriser.mcp_server"),
    "policy": ("agentic-lending-policy-rag", "policy_rag.mcp_server"),
}


def _python(repo: Path) -> str:
    """The repo's own venv if it has one, else this interpreter."""
    for exe in (repo / ".venv" / "Scripts" / "python.exe", repo / ".venv" / "bin" / "python"):
        if exe.exists():
            return str(exe)
    return sys.executable


def server_file(name: str) -> Path | None:
    """Where the server module lives, or None if it is not written yet."""
    repo, module = SERVERS[name]
    rel = Path(*module.split(".")).with_suffix(".py")
    for path in (REPOS_DIR / repo / rel, REPOS_DIR / repo / "src" / rel):
        if path.exists():
            return path
    return None


def params(name: str) -> StdioServerParameters:
    repo, module = SERVERS[name]
    path = REPOS_DIR / repo
    if not path.is_dir():
        raise FileNotFoundError(f"{name}: no repo at {path} (set RISK_AGENT_REPOS)")
    return StdioServerParameters(command=_python(path), args=["-m", module], cwd=str(path))


async def _list(target) -> list[str]:
    async with Client(target) as client:
        return [t.name for t in (await client.list_tools()).tools]


async def _call(target, tool: str, arguments: dict) -> dict:
    async with Client(target) as client:
        result = await client.call_tool(tool, arguments)
    if getattr(result, "is_error", False):
        raise RuntimeError(f"MCP tool {tool} failed: {result.content[0].text}")
    return json.loads(result.content[0].text)


# shortcut: one subprocess per call (the credit model reloads each time, ~1-2 s);
# keep sessions open once the coordinator makes many calls per case.
def list_tools(server) -> list[str]:
    """`server`: a name from SERVERS, or an MCP server object (tests connect in-process)."""
    return asyncio.run(_list(params(server) if isinstance(server, str) else server))


def call_tool(server, tool: str, arguments: dict) -> dict:
    return asyncio.run(_call(params(server) if isinstance(server, str) else server, tool, arguments))
