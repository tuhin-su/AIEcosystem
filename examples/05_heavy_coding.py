#!/usr/bin/env python3
"""Test heavy coding & synthesis (qwen3_14b_heavy / huihui-ai_Qwen3-14B-abliterated-Q4_K_M.gguf)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import brain_chat, print_model_header

MODEL_ID = "qwen3_14b_heavy"


def main() -> int:
    print_model_header(MODEL_ID, "Heavy Reasoning & Coding")
    resp = brain_chat(
        {
            "operation": "chat",
            "model": MODEL_ID,
            "prompt": "Write a concise Python function `is_valid_port(port: int) -> bool` checking 1..65535.",
            "temperature": 0.2,
            "max_tokens": 1536,
        },
        timeout=600,
    )
    text = resp["content"][0]["text"].strip()
    print(text)
    assert text and "def is_valid_port" in text, "Expected non-empty Python function from qwen3_14b_heavy"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
