#!/usr/bin/env python3
"""Check /v1/models and Ollama /api/tags + /api/version against AIEcosystem."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import MODEL_CATALOG, get_json


def main() -> int:
    models_resp = get_json("/v1/models")
    print("=== /v1/models ===")
    for item in models_resp.get("data", []):
        mid = item["id"]
        files = ", ".join(MODEL_CATALOG.get(mid, {}).get("files", ["(custom)"]))
        print(
            f"- {mid}: primary={item.get('primary')} active={item.get('active')} "
            f"ctx={item.get('recommended_ctx')} caps={item.get('capabilities')} files=[{files}]"
        )

    tags_resp = get_json("/api/tags")
    version_resp = get_json("/api/version")
    print(f"\n=== /api/tags (Ollama API v{version_resp.get('version')}) ===")
    for item in tags_resp.get("models", []):
        print(f"- {item.get('name')}: caps={item.get('capabilities')} primary={item.get('primary')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
