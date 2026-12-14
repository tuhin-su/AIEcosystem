#!/usr/bin/env python3
"""Test deep thinking + request-named primary promotion (qwen3_vl_8b_thinking)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import brain_chat, get_json, post_json, print_model_header

MODEL_ID = "qwen3_vl_8b_thinking"


def main() -> int:
    print_model_header(MODEL_ID, "Deep Thinking & Dynamic Primary Promotion")

    resp = post_json(
        "/v1/chat/completions",
        {
            "model": MODEL_ID,
            "messages": [
                {
                    "role": "user",
                    "content": "A server responds in 12ms cached and 200ms uncached. For 10 requests where 1 is uncached and 9 are cached, what is total time in ms?",
                }
            ],
            "temperature": 0.2,
            "max_tokens": 1536,
        },
    )
    msg = resp["choices"][0]["message"]
    v1_text = (msg.get("content") or "").strip()
    print(f"/v1 reply      : {v1_text}")
    if msg.get("reasoning_content"):
        print(f"Reasoning preview: {msg['reasoning_content'][:140].strip()}...")
    assert v1_text, "Expected non-empty /v1 content from qwen3_vl_8b_thinking"

    models = get_json("/v1/models")["data"]
    entry = next(m for m in models if m["id"] == MODEL_ID)
    print(f"Dynamic primary state for {MODEL_ID}: primary={entry['primary']} active={entry['active']}")
    assert entry["primary"] is True and entry["active"] is True, "Named model should act as active primary"

    mcp_res = brain_chat(
        {
            "operation": "chat",
            "model": MODEL_ID,
            "prompt": "Give one security tip for reviewing CTF web login forms.",
            "max_tokens": 1536,
        }
    )
    mcp_text = mcp_res["content"][0]["text"].strip()
    print(f"MCP reply      : {mcp_text}")
    assert mcp_text, "Expected non-empty MCP reply from qwen3_vl_8b_thinking"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
