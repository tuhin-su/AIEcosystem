#!/usr/bin/env python3
"""Test deep thinking + request-named primary promotion (qwen3_vl_8b_thinking)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import get_json, post_json, print_model_header

MODEL_ID = "qwen3_vl_8b_thinking"


def main() -> int:
    print_model_header(MODEL_ID, "Deep Thinking & Reasoning")
    v1_res = post_json(
        "/v1/chat/completions",
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "Give one security tip for reviewing CTF web login forms."}],
            "temperature": 0.3,
            "max_tokens": 1536,
            "thinking": True,
            "concise": True,
        },
        timeout=600,
    )
    msg = v1_res["choices"][0]["message"]
    v1_text = (msg.get("content") or "").strip()
    print(f"/v1 reply      : {v1_text}")
    if msg.get("reasoning_content"):
        print(f"Reasoning preview: {msg['reasoning_content'][:140].strip()}...")
    assert v1_text, "Expected non-empty /v1 content from qwen3_vl_8b_thinking"

    models = get_json("/v1/models")["data"]
    entry = next(m for m in models if m["id"] == MODEL_ID)
    print(f"Dynamic primary state for {MODEL_ID}: primary={entry['primary']} active={entry['active']}")
    assert entry["primary"] is True and entry["active"] is True, "Named model should act as active primary"

    ollama_res = post_json(
        "/api/chat",
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "Give one security tip for reviewing CTF web login forms."}],
            "stream": False,
            "think": True,
            "options": {"num_predict": 1536},
        },
        timeout=600,
    )
    ollama_text = ollama_res["message"]["content"].strip()
    print(f"/api/chat reply: {ollama_text}")
    assert ollama_text, "Expected non-empty /api/chat reply from qwen3_vl_8b_thinking"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
