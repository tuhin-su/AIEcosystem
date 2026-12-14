#!/usr/bin/env python3
"""Test OCR (unlimited_ocr_2 / Unlimited-OCR-2-BF16.gguf + mmproj-Unlimited-OCR-2-F16.gguf)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import brain_chat, ensure_sample_png, image_object_from_file, print_model_header

MODEL_ID = "unlimited_ocr_2"


def main() -> int:
    print_model_header(MODEL_ID, "Document & Image OCR")
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()
    print(f"Input image : {img_path}")

    res = brain_chat(
        {
            "operation": "ocr",
            "model": MODEL_ID,
            "image": image_object_from_file(img_path),
            "prompt": "Transcribe any visible text or describe the visual contents cleanly.",
            "max_tokens": 512,
        },
        timeout=600,
    )
    text = res["content"][0]["text"].strip()
    print(f"OCR output  : {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
