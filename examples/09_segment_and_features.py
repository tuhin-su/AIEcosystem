#!/usr/bin/env python3
"""Test ONNX segmentation (/v1/images/segment) and visual features (/v1/images/features)."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import (
    OUT_DIR,
    ensure_sample_png,
    image_object_from_file,
    post_json,
    print_model_header,
)


def main() -> int:
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()
    img_obj = image_object_from_file(img_path)

    print_model_header("cpsam_segmentation", "ONNX Segmentation")
    seg_res = post_json(
        "/v1/images/segment",
        {
            "model": "cpsam_segmentation",
            "image": img_obj,
            "point": {"x": 0.5, "y": 0.5},
        },
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mask_path = OUT_DIR / "segment_mask.png"
    raw = base64.b64decode(seg_res["mask_png_base64"])
    mask_path.write_bytes(raw)
    print(f"Saved mask  : {mask_path} ({len(raw)} bytes)")
    assert mask_path.is_file() and mask_path.stat().st_size > 100

    print()
    print_model_header("dinov2_features", "ONNX Visual Features")
    feat_res = post_json(
        "/v1/images/features",
        {
            "model": "dinov2_features",
            "image": img_obj,
        },
    )
    vec = feat_res.get("features") or feat_res.get("embedding") or []
    print(f"Keys        : {sorted(feat_res.keys())}")
    print(f"Feature dim : {feat_res.get('dimensions', len(vec))}")
    assert len(vec) > 0 or feat_res.get("dimensions", 0) > 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
