#!/usr/bin/env python3
"""Test primary chat + SSE streaming (qwen3_vl_4b_primary / Qwen3-VL-4B-Instruct-AD-Q4_K.gguf)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import post_chat_stream, post_json, print_model_header

MODEL_ID = "qwen3_vl_4b_primary"


def main() -> int:
    print_model_header(MODEL_ID, "Primary Chat + Streaming")

    resp = post_json(
        "/v1/chat/completions",
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "Reply with PRIMARY_CHAT_OK only."}],
            "temperature": 0.1,
            "max_tokens": 32,
        },
    )
    reply = resp["choices"][0]["message"]["content"].strip()
    print(f"Non-stream reply: {reply!r}")
    assert reply, "Expected non-empty reply"

    streamed = post_chat_stream(
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "Count 1, 2, 3 separated by commas."}],
            "temperature": 0.1,
            "max_tokens": 32,
        }
    ).strip()
    print(f"Streamed reply  : {streamed!r}")
    assert streamed, "Expected non-empty streamed reply"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
