#!/usr/bin/env python3
"""Test OCR (unlimited_ocr_2) via Brain Unix IPC."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import ensure_sample_png, get_brain, print_model_header

MODEL_ID = "unlimited_ocr_2"


def main() -> int:
    print_model_header(MODEL_ID, "Document & Image OCR")
    brain = get_brain()
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()
    print(f"Input image : {img_path}")

    res = brain.ocr(
        img_path,
        prompt="Transcribe any visible text or describe the visual contents cleanly.",
        model=MODEL_ID,
        max_tokens=512,
    )
    text = res.text.strip()
    print(f"OCR output  : {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
