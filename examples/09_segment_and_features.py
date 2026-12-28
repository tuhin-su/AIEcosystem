#!/usr/bin/env python3
"""Test ONNX segmentation and visual features via Brain Unix IPC."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import (
    OUT_DIR,
    ensure_sample_png,
    get_brain,
    print_model_header,
)


def main() -> int:
    brain = get_brain()
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()

    print_model_header("cpsam_segmentation", "ONNX Segmentation")
    seg_res = brain.segment(
        img_path,
        model="cpsam_segmentation",
        point=(0.5, 0.5),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mask_path = OUT_DIR / "segment_mask.png"
    raw = seg_res.mask_bytes()
    mask_path.write_bytes(raw)
    print(f"Saved mask  : {mask_path} ({len(raw)} bytes)")
    assert mask_path.is_file() and mask_path.stat().st_size > 100

    print()
    print_model_header("dinov2_features", "ONNX Visual Features")
    feat_res = brain.features(
        img_path,
        model="dinov2_features",
    )
    print(f"Feature dim : {feat_res.dimensions}")
    assert len(feat_res.features) > 0 or feat_res.dimensions > 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
