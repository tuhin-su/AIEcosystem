#!/usr/bin/env python3
"""Explicit opt-in HTTP APIClient usage against aieco-api (127.0.0.1:7878)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from aiecosystem import APIClient


def main() -> int:
    client = APIClient()  # Connects to http://127.0.0.1:7878 using data/api-token
    print("Brain topology:", client.topology().get("models", [])[:2])

    res = client.chat(
        "Reply with API_CLIENT_OK only.",
        model="qwen3_vl_4b_primary",
        temperature=0.1,
        max_tokens=32,
        internal_brain=False,
        concise=True,
    )
    print("HTTP chat reply:", res.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
