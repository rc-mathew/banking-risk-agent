"""Start each model's MCP server and list its tools.  Run:  python scripts/check_tools.py

No LLM calls. A server that is not written yet is reported, not treated as an error.
"""

from risk_agent.tools import REPOS_DIR, SERVERS, list_tools, server_file

print(f"Repos folder: {REPOS_DIR}")
ok = True
for name, (repo, module) in SERVERS.items():
    if server_file(name) is None:
        print(f"  {name:<12} not built yet ({repo}: {module})")
        continue
    try:
        print(f"  {name:<12} {', '.join(list_tools(name))}")
    except Exception as e:  # noqa: BLE001 - report every server, then fail
        ok = False
        print(f"  {name:<12} FAILED: {type(e).__name__}: {e}")
raise SystemExit(0 if ok else 1)
