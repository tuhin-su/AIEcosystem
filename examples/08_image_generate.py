#!/usr/bin/env python3
"""Test FLUX image generation via /v1/images/generations."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import OUT_DIR, post_json, print_model_header

MODEL_ID = "qwen_image_edit"


def main() -> int:
    print_model_header(MODEL_ID, "Image Generation (Qwen-Image-Edit-2511)")
    prompt = " ".join(sys.argv[1:]).strip() or "A sleek ginger cat sitting on a sunlit wooden table, sharp fur detail"
    print(f"Prompt      : {prompt}")

    res = post_json(
        "/v1/images/generations",
        {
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
    raw = base64.b64decode(res["data"][0]["b64_json"])
    out_file.write_bytes(raw)
    print(f"Saved copy  : {out_file} ({len(raw)} bytes), server_path={res.get('output_path')}")
    assert out_file.is_file() and out_file.stat().st_size > 1000
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
