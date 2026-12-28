#!/usr/bin/env python3
"""Test heavy coding & synthesis (qwen3_14b_heavy) via Brain Unix IPC."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import get_brain, print_model_header

MODEL_ID = "qwen3_14b_heavy"


def main() -> int:
    print_model_header(MODEL_ID, "Heavy Reasoning & Coding")
    brain = get_brain()
    resp = brain.chat(
        "Write a concise Python function `is_valid_port(port: int) -> bool` checking 1..65535.",
        model=MODEL_ID,
        temperature=0.2,
        max_tokens=1536,
    )
    text = resp.text.strip()
    print(text)
    assert text and "def is_valid_port" in text, "Expected non-empty Python function from qwen3_14b_heavy"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
