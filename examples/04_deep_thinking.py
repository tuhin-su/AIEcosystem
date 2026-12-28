#!/usr/bin/env python3
"""Test deep thinking + request-named primary promotion (qwen3_vl_8b_thinking)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import get_brain, print_model_header

MODEL_ID = "qwen3_vl_8b_thinking"


def main() -> int:
    print_model_header(MODEL_ID, "Deep Thinking & Reasoning")
    brain = get_brain()
    res = brain.chat(
        "Give one security tip for reviewing CTF web login forms.",
        model=MODEL_ID,
        temperature=0.3,
        max_tokens=2048,
        include_thinking=True,
        concise=True,
    )
    text = res.text.strip()
    print(f"Reply            : {text}")
    if res.thinking:
        print(f"Reasoning preview: {res.thinking[:140].strip()}...")
    assert text or res.thinking, "Expected non-empty content or thinking from qwen3_vl_8b_thinking"

    ps = brain.ps()
    print(f"Dynamic primary state: primary={ps.get('primary_model')} active={ps.get('active_model')}")
    assert ps.get("primary_model") == MODEL_ID and ps.get("active_model") == MODEL_ID
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
