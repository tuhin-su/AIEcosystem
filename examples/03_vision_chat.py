#!/usr/bin/env python3
"""Test multimodal vision chat via Brain Unix IPC."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import ensure_sample_png, get_brain, print_model_header

MODEL_ID = "qwen3_vl_4b_primary"


def main() -> int:
    print_model_header(MODEL_ID, "Multimodal Vision Chat")
    brain = get_brain()
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()
    print(f"Input image : {img_path}")

    resp = brain.chat(
        "Briefly name the main shape and colors in this image.",
        model=MODEL_ID,
        images=[img_path],
        temperature=0.2,
        max_tokens=96,
    )
    text = resp.text.strip()
    print(f"Vision reply: {text}")
    assert text, "Expected non-empty vision response"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
