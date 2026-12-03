"""The four model servers and a client to call them over MCP.

Each model is copied into this repo (src/risk_agent/<name>/) and serves itself over stdio MCP,
so one clone and one venv run the whole agent. The agent sees the models exactly as any MCP
host would. Each server process starts on its first call and stays open until exit.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import sys
import threading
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
    # The whole environment: MCP passes only a few safe variables by default, and the servers
    # need GEMINI_API_KEY and the model settings when they come from the environment (CI).
    return StdioServerParameters(command=sys.executable, args=["-m", SERVERS[name]],
                                 env=dict(os.environ))


async def _list(target) -> list[str]:
    async with Client(target) as client:
        return [t.name for t in (await client.list_tools()).tools]


def _unpack(tool: str, result) -> dict | list:
    if getattr(result, "is_error", False):
        raise RuntimeError(f"MCP tool {tool} failed: {result.content[0].text}")
    # A list return is split into one text block per item but arrives whole, wrapped as
    # {"result": [...]}, in structured_content. A plain dict return has no structured_content.
    if result.structured_content is not None:
        return result.structured_content["result"]
    return json.loads(result.content[0].text)


async def _call_once(target, tool: str, arguments: dict) -> dict | list:
    async with Client(target) as client:
        result = await client.call_tool(tool, arguments)
    return _unpack(tool, result)  # outside the context: an error raised inside gets wrapped


class _Session:
    """One server process kept open for the life of this process, so each model loads once
    (the policy tool's embedding model and re-ranker took seconds per call before). Calls to
    one server run one at a time. A broken connection closes the session; the next call
    starts a new process."""

    def __init__(self, name: str):
        self.name, self.queue = name, asyncio.Queue()
        self.task = asyncio.get_running_loop().create_task(self._serve())

    async def _serve(self) -> None:
        async with Client(params(self.name)) as client:
            while (job := await self.queue.get()) is not None:
                tool, arguments, fut = job
                try:
                    fut.set_result(_unpack(tool, await client.call_tool(tool, arguments)))
                except RuntimeError as e:  # the tool reported an error: the session is fine
                    fut.set_exception(e)
                except Exception as e:  # noqa: BLE001 - transport broke: fail this call, reconnect next time
                    fut.set_exception(e)
                    return

    async def call(self, tool: str, arguments: dict) -> dict | list:
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((tool, arguments, fut))
        done, _ = await asyncio.wait([fut, self.task], return_when=asyncio.FIRST_COMPLETED)
        if fut in done:
            return fut.result()
        self.task.result()  # the session died before answering: raise why
        raise RuntimeError(f"MCP server {self.name} closed")


_loop: asyncio.AbstractEventLoop | None = None
_sessions: dict[str, _Session] = {}
_lock = threading.Lock()


def _background_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, daemon=True, name="mcp").start()
            atexit.register(close)
    return _loop


async def _session_call(name: str, tool: str, arguments: dict) -> dict | list:
    session = _sessions.get(name)
    if session is None or session.task.done():
        session = _sessions[name] = _Session(name)
    return await session.call(tool, arguments)


def close() -> None:
    """Stop the open server processes (also runs at exit)."""
    if _loop is None:
        return
    for session in list(_sessions.values()):
        _loop.call_soon_threadsafe(session.queue.put_nowait, None)
    tasks = [s.task for s in _sessions.values()]
    if tasks:
        asyncio.run_coroutine_threadsafe(asyncio.wait(tasks, timeout=10), _loop).result(15)
    _sessions.clear()


def list_tools(server) -> list[str]:
    """`server`: a name from SERVERS, or an MCP server object (tests connect in-process)."""
    return asyncio.run(_list(params(server) if isinstance(server, str) else server))


@traceable(run_type="tool", name="mcp_tool")
def call_tool(server, tool: str, arguments: dict) -> dict | list:
    """Call a tool. A named server runs in a process kept open between calls; an MCP server
    object (tests) is connected in-process for this call only."""
    if not isinstance(server, str):
        return asyncio.run(_call_once(server, tool, arguments))
    future = asyncio.run_coroutine_threadsafe(_session_call(server, tool, arguments),
                                              _background_loop())
    return future.result(timeout=600)
