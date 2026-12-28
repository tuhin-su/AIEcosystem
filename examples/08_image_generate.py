#!/usr/bin/env python3
"""Test image generation via Brain Unix IPC."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import OUT_DIR, get_brain, print_model_header

MODEL_ID = "qwen_image_edit"


def main() -> int:
    print_model_header(MODEL_ID, "Image Generation (Qwen-Image-Edit-2511)")
    brain = get_brain()
    prompt = " ".join(sys.argv[1:]).strip() or "A sleek ginger cat sitting on a sunlit wooden table, sharp fur detail"
    print(f"Prompt      : {prompt}")

    res = brain.generate_image(
        prompt,
        model=MODEL_ID,
        width=512,
        height=512,
        enhance_prompt=False,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "generated_example.png"
    res.save(out_file)
    print(f"Saved copy  : {out_file} ({len(res.to_bytes())} bytes), server_path={res.output_path}")
    assert out_file.is_file() and out_file.stat().st_size > 1000
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
