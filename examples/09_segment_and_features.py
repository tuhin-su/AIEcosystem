#!/usr/bin/env python3
"""Test ONNX segmentation (cpsam_fp16.onnx) and visual features (DINOv2.onnx)."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import (
    OUT_DIR,
    brain_chat,
    ensure_sample_png,
    image_object_from_file,
    print_model_header,
)


def main() -> int:
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_sample_png()
    img_obj = image_object_from_file(img_path)

    print_model_header("cpsam_segmentation", "ONNX Segmentation")
    seg_res = brain_chat(
        {
            "operation": "segment",
            "model": "cpsam_segmentation",
            "image": img_obj,
            "point": {"x": 0.5, "y": 0.5},
        }
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mask_path = OUT_DIR / "segment_mask.png"
    for item in seg_res.get("content", []):
        if item.get("type") == "text":
            print(item["text"])
        elif item.get("type") == "image" and item.get("data"):
            raw = base64.b64decode(item["data"])
            mask_path.write_bytes(raw)
            print(f"Saved mask  : {mask_path} ({len(raw)} bytes)")
    assert mask_path.is_file() and mask_path.stat().st_size > 100

    print()
    print_model_header("dinov2_features", "ONNX Visual Features")
    feat_res = brain_chat(
        {
            "operation": "visual_features",
            "model": "dinov2_features",
            "image": img_obj,
        }
    )
    feat_json = json.loads(feat_res["content"][0]["text"])
    vec = feat_json.get("features") or feat_json.get("embedding") or []
    print(f"Keys        : {sorted(feat_json.keys())}")
    print(f"Feature dim : {feat_json.get('dimensions', len(vec))}")
    assert len(vec) > 0 or feat_json.get("dimensions", 0) > 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
