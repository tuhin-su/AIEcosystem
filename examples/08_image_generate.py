#!/usr/bin/env python3
"""Test FLUX image generation (flux_3_klein / FLUX-3-Image-Klein-AD-Q4_K.gguf + ae.safetensors)."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import OUT_DIR, brain_chat, print_model_header

MODEL_ID = "flux_3_klein"


def main() -> int:
    print_model_header(MODEL_ID, "Image Generation (FLUX)")
    prompt = " ".join(sys.argv[1:]).strip() or "A sleek ginger cat sitting on a sunlit wooden table, sharp fur detail"
    print(f"Prompt      : {prompt}")

    res = brain_chat(
        {
            "operation": "image_generate",
            "model": MODEL_ID,
            "prompt": prompt,
            "width": 512,
            "height": 512,
            "enhance_prompt": False,
        },
        timeout=600,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "generated_example.png"
    for item in res.get("content", []):
        if item.get("type") == "text":
            print(item["text"])
        elif item.get("type") == "image" and item.get("data"):
            raw = base64.b64decode(item["data"])
            out_file.write_bytes(raw)
            print(f"Saved copy  : {out_file} ({len(raw)} bytes)")
    assert out_file.is_file() and out_file.stat().st_size > 1000
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
