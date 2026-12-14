#!/usr/bin/env python3
"""Test multimodal vision chat (qwen3_vl_4b_primary + mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import (
    brain_chat,
    ensure_sample_png,
    image_object_from_file,
    post_json,
    print_model_header,
)

MODEL_ID = "qwen3_vl_4b_primary"


def main() -> int:
    print_model_header(MODEL_ID, "Multimodal Vision Chat")
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()
    img_obj = image_object_from_file(img_path)
    data_url = f"data:{img_obj['mime_type']};base64,{img_obj['data']}"
    print(f"Input image : {img_path}")

    openai_resp = post_json(
        "/v1/chat/completions",
        {
            "model": MODEL_ID,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Briefly name the main shape and colors in this image."},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0.2,
            "max_tokens": 96,
        },
    )
    openai_text = openai_resp["choices"][0]["message"]["content"].strip()
    print(f"/v1 vision reply : {openai_text}")
    assert openai_text, "Expected non-empty OpenAI vision response"

    mcp_resp = brain_chat(
        {
            "operation": "vision",
            "model": MODEL_ID,
            "image": img_obj,
            "prompt": "Describe what you see in one sentence.",
            "max_tokens": 96,
        }
    )
    mcp_text = mcp_resp["content"][0]["text"].strip()
    print(f"MCP vision reply : {mcp_text}")
    assert mcp_text, "Expected non-empty MCP vision response"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
