#!/usr/bin/env python3
"""Shared Unix IPC test helper for all AIEcosystem examples."""

from __future__ import annotations

import base64
import math
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "out"

# Complete model catalog matching models/manifest.toml
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "qwen3_vl_4b_primary": {
        "files": [
            "models/brain/primary/Qwen3-VL-4B-Instruct-AD-Q4_K.gguf",
            "models/brain/primary/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
        ],
        "capabilities": ["chat", "vision"],
    },
    "qwen3_vl_8b_thinking": {
        "files": [
            "models/brain/thinking/Qwen3-VL-8B-Thinking-abliterated-v1.Q4_K_M.gguf",
            "models/brain/thinking/Qwen3-VL-8B-Thinking-abliterated-v1.mmproj-Q8_0.gguf",
        ],
        "capabilities": ["chat", "vision", "thinking", "deep_reasoning"],
    },
    "qwen3_14b_heavy": {
        "files": ["models/brain/heavy/huihui-ai_Qwen3-14B-abliterated-Q4_K_M.gguf"],
        "capabilities": ["chat", "heavy_reasoning", "coding", "long_synthesis"],
    },
    "unlimited_ocr_2": {
        "files": [
            "models/utils/ocr/Unlimited-OCR-2-BF16.gguf",
            "models/utils/ocr/mmproj-Unlimited-OCR-2-F16.gguf",
        ],
        "capabilities": ["ocr", "vision"],
    },
    "nomic_embed": {
        "files": ["models/utils/embedding/nomic-embed-text-v1.5.Q8_0.gguf"],
        "capabilities": ["embeddings"],
    },
    "qwen_image_edit": {
        "files": [
            "models/utils/image_gen/diffusion/qwen-image-edit-2511-Q4_K_M.gguf",
            "models/utils/image_gen/text_encoder/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "models/utils/image_gen/text_encoder/Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf",
            "models/utils/image_gen/vae/qwen_image_vae.safetensors",
        ],
        "capabilities": ["image_generation", "image_editing", "nsfw"],
    },
    "ultrasharp_upscale": {
        "files": ["models/utils/upscale/4x-UltraSharp.pth"],
        "capabilities": ["upscale"],
    },
    "cpsam_segmentation": {
        "files": ["models/utils/segmentation/cpsam_fp16.onnx"],
        "capabilities": ["segmentation"],
    },
    "dinov2_features": {
        "files": ["models/utils/vision_features/DINOv2.onnx"],
        "capabilities": ["visual_features"],
    },
}


def get_brain():
    """Return a Brain instance connected to the local Unix IPC daemon."""
    py_dir = str(REPO_ROOT / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from aiecosystem import Brain

    env_home = os.environ.get("AIECO_HOME", "").strip()
    home = Path(env_home) if env_home else None
    return Brain(home=home, auto_start=True)


def ensure_sample_png(path: Path | None = None, width: int = 128, height: int = 128) -> Path:
    """Create a deterministic RGB PNG with geometric contrast if no sample image is given."""
    target = path or (OUT_DIR / "sample_test.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return target

    rows: list[bytes] = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            in_circle = (x - width // 2) ** 2 + (y - height // 2) ** 2 <= (min(width, height) // 3) ** 2
            if in_circle:
                row.extend((245, 165, 55))
            elif (x // 16 + y // 16) % 2 == 0:
                row.extend((32, 64, 128))
            else:
                row.extend((220, 232, 245))
        rows.append(bytes(row))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"".join(rows), level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    target.write_bytes(png_bytes)
    return target


def image_object_from_file(path: Path) -> dict[str, str]:
    suffix = path.suffix.lower()
    mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/webp" if suffix == ".webp" else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"mime_type": mime, "data": b64}


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def print_model_header(model_id: str, title: str) -> None:
    meta = MODEL_CATALOG.get(model_id, {})
    files = ", ".join(meta.get("files", []))
    caps = ", ".join(meta.get("capabilities", []))
    print(f"=== {title} ===")
    print(f"Model ID    : {model_id}")
    print(f"Model Files : {files}")
    print(f"Capabilities: [{caps}]")
