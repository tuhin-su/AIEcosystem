#!/usr/bin/env python3
"""Test 4x-UltraSharp image upscaling (up to 8K) via Brain Unix IPC."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import ensure_sample_png, get_brain, print_model_header

MODEL_ID = "ultrasharp_upscale"


def main() -> int:
    print_model_header(MODEL_ID, "Image Upscale (4x / 8K)")
    brain = get_brain()
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()
    res = brain.upscale(
        img_path,
        model=MODEL_ID,
        repeats=1,
        tile_size=128,
    )
    print(
        f"Upscaled    : {res.input_width}x{res.input_height} -> "
        f"{res.output_width}x{res.output_height} ({res.output_path})"
    )
    assert res.output_width == res.input_width * 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
