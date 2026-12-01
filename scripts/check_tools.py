"""Start each model's MCP server and list its tools.  Run:  python scripts/check_tools.py

No LLM calls. A server that is not copied in yet is reported, not treated as an error.
"""

from risk_agent.tools import SERVERS, is_built, list_tools

ok = True
for name, module in SERVERS.items():
    if not is_built(name):
        print(f"  {name:<12} not built yet ({module})")
        continue
    try:
        print(f"  {name:<12} {', '.join(list_tools(name))}")
    except Exception as e:  # noqa: BLE001 - report every server, then fail
        ok = False
        print(f"  {name:<12} FAILED: {type(e).__name__}: {e}")
raise SystemExit(0 if ok else 1)
