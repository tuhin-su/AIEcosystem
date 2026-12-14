#!/usr/bin/env python3
"""Check /v1/models and MCP /mcp (tools/list) against AIEcosystem."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import MODEL_CATALOG, get_json, mcp_call


def main() -> int:
    models_resp = get_json("/v1/models")
    print("=== /v1/models ===")
    for item in models_resp.get("data", []):
        mid = item["id"]
        files = ", ".join(MODEL_CATALOG.get(mid, {}).get("files", ["(custom)"]))
        print(
            f"- {mid}: primary={item.get('primary')} active={item.get('active')} "
            f"ctx={item.get('recommended_ctx')} files=[{files}]"
        )

    mcp_tools = mcp_call("tools/list")
    print("\n=== /mcp tools/list ===")
    for tool in mcp_tools.get("tools", []):
        props = sorted((tool.get("inputSchema") or {}).get("properties", {}).keys())
        print(f"- {tool.get('name')}: args={props}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
