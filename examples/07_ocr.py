#!/usr/bin/env python3
"""Test OCR (unlimited_ocr_2) via /v1/chat/completions."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import ensure_sample_png, image_object_from_file, post_json, print_model_header

MODEL_ID = "unlimited_ocr_2"


def main() -> int:
    print_model_header(MODEL_ID, "Document & Image OCR")
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()
    img_obj = image_object_from_file(img_path)
    data_url = f"data:{img_obj['mime_type']};base64,{img_obj['data']}"
    print(f"Input image : {img_path}")

    res = post_json(
        "/v1/chat/completions",
        {
            "model": MODEL_ID,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Transcribe any visible text or describe the visual contents cleanly."},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "max_tokens": 512,
        },
        timeout=600,
    )
    text = res["choices"][0]["message"]["content"].strip()
    print(f"OCR output  : {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
