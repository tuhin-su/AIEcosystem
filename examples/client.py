#!/usr/bin/env python3
"""Shared pure-stdlib HTTP/MCP test helper for all AIEcosystem examples."""

from __future__ import annotations

import base64
import json
import math
import os
import struct
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = os.environ.get("AIECO_BASE_URL", "http://127.0.0.1:7878").rstrip("/")
DEFAULT_TOKEN_PATHS = [
    REPO_ROOT / "data/mcp-token",
    Path("/opt/aiecosystem/data/mcp-token"),
]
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
    "flux_3_klein": {
        "files": [
            "models/utils/image_gen/diffusion/FLUX-3-Image-Klein-AD-Q4_K.gguf",
            "models/utils/image_gen/vae/ae.safetensors",
        ],
        "capabilities": ["image_generation"],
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


def load_token() -> str:
    env_tok = os.environ.get("AIECO_TOKEN", "").strip()
    if env_tok:
        return env_tok
    for path in DEFAULT_TOKEN_PATHS:
        if path.is_file():
            tok = path.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    raise RuntimeError("Set AIECO_TOKEN or ensure data/mcp-token exists.")


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {load_token()}",
        "Content-Type": "application/json",
    }
    if extra:
        headers.update(extra)
    return headers


def get_json(path: str, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(f"{DEFAULT_BASE_URL}{path}", headers=_headers(), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_json(path: str, payload: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{DEFAULT_BASE_URL}{path}", data=data, headers=_headers(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {path}: {body}") from exc


def post_chat_stream(payload: dict[str, Any], timeout: int = 600) -> str:
    req_payload = {**payload, "stream": True}
    data = json.dumps(req_payload).encode("utf-8")
    req = urllib.request.Request(
        f"{DEFAULT_BASE_URL}/v1/chat/completions",
        data=data,
        headers=_headers({"Accept": "text/event-stream"}),
        method="POST",
    )
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            event = json.loads(body)
            delta = (event.get("choices") or [{}])[0].get("delta") or {}
            text = delta.get("content") or ""
            if text:
                chunks.append(text)
    return "".join(chunks)


def mcp_call(method: str, params: dict[str, Any] | None = None, req_id: int = 1, timeout: int = 600) -> dict[str, Any]:
    rpc = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        rpc["params"] = params
    res = post_json("/mcp", rpc, timeout=timeout)
    if "error" in res:
        raise RuntimeError(f"MCP error on {method}: {res['error']}")
    return res.get("result", res)


def brain_chat(arguments: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    result = mcp_call("tools/call", {"name": "brain_chat", "arguments": arguments}, timeout=timeout)
    if result.get("isError"):
        texts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        raise RuntimeError(f"brain_chat failed: {' '.join(texts) or result}")
    return result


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
