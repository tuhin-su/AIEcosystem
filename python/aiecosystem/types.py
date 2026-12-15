"""Typed dataclasses and helpers for the AIEcosystem Python SDK."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class AIEcosystemError(RuntimeError):
    """Raised when a Brain IPC, API, config, or model operation fails."""


@dataclass
class ModelInfo:
    id: str
    backend: str = "llama"
    capabilities: list[str] = field(default_factory=list)
    purpose: str | None = None
    enabled: bool = True
    is_primary: bool = False
    source: str = "manifest"
    path: str = ""
    mmproj_path: str | None = None
    vae_path: str | None = None
    size_mib: float = 0.0
    recommended_ctx: int | None = None
    gpu_layers: int | None = None
    kv_in_ram: bool | None = None
    kv_cache_type: str | None = None
    device: str | None = None
    estimated_vram_mib: int | None = None
    estimated_ram_mib: int | None = None
    provider: str | None = None
    remote_model: str | None = None
    base_url: str | None = None


@dataclass
class ChatResult:
    model: str
    text: str
    thinking: str | None = None
    delegation_chain: list[str] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_openai_json(cls, data: dict[str, Any], default_model: str = "") -> ChatResult:
        choices = data.get("choices") or [{}]
        first = choices[0] if choices else {}
        msg = first.get("message") or {}
        content = msg.get("content") or ""
        thinking = msg.get("reasoning_content")
        chain = list(data.get("aieco_delegation_chain") or [])
        return cls(
            model=data.get("model") or default_model,
            text=content,
            thinking=thinking,
            delegation_chain=chain,
            finish_reason=first.get("finish_reason"),
            usage=dict(data.get("usage") or {}),
            raw=data,
        )


@dataclass
class EmbeddingResult:
    model: str
    dimensions: int
    vectors: list[list[float]]
    raw: dict[str, Any] = field(default_factory=dict)

    def cosine(self, i: int = 0, j: int = 1) -> float:
        a, b = self.vectors[i], self.vectors[j]
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


@dataclass
class ImageResult:
    model: str
    output_path: Path | None = None
    bytes_data: bytes = b""
    width: int = 0
    height: int = 0
    model_chain: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def save(self, dest: str | Path) -> Path:
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.bytes_data:
            target.write_bytes(self.bytes_data)
        elif self.output_path and self.output_path.is_file():
            target.write_bytes(self.output_path.read_bytes())
        else:
            raise AIEcosystemError("ImageResult has no image bytes or output_path on disk")
        return target


@dataclass
class UpscaleResult:
    model: str
    output_path: Path | None = None
    input_size: tuple[int, int] = (0, 0)
    output_size: tuple[int, int] = (0, 0)
    bytes_data: bytes = b""
    raw: dict[str, Any] = field(default_factory=dict)

    def save(self, dest: str | Path) -> Path:
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.bytes_data:
            target.write_bytes(self.bytes_data)
        elif self.output_path and self.output_path.is_file():
            target.write_bytes(self.output_path.read_bytes())
        else:
            raise AIEcosystemError("UpscaleResult has no image bytes or output_path on disk")
        return target


@dataclass
class DebugEvent:
    ts: str
    kind: str
    model: str | None
    detail: str
    event_type: str = "trace"
    raw: dict[str, Any] = field(default_factory=dict)


def encode_image_input(image: str | Path | bytes, mime_type: str = "image/png") -> tuple[str, str]:
    """Convert a file path, bytes, raw base64, or data URL into (mime_type, base64_str)."""
    if isinstance(image, bytes):
        return mime_type, base64.b64encode(image).decode("ascii")
    if isinstance(image, Path) or (isinstance(image, str) and not image.startswith("data:") and len(image) < 512 and Path(image).is_file()):
        path = Path(image)
        suf = path.suffix.lower()
        detected = "image/jpeg" if suf in (".jpg", ".jpeg") else "image/webp" if suf == ".webp" else "image/png"
        return detected, base64.b64encode(path.read_bytes()).decode("ascii")
    if isinstance(image, str) and image.startswith("data:"):
        head, _, b64 = image.partition(",")
        mime = head[5:].split(";")[0] or mime_type
        return mime, b64
    if isinstance(image, str):
        return mime_type, image
    raise AIEcosystemError(f"Unsupported image input type: {type(image)!r}")


def image_to_data_url(image: str | Path | bytes, mime_type: str = "image/png") -> str:
    if isinstance(image, str) and (image.startswith("data:") or image.startswith("http://") or image.startswith("https://")):
        return image
    mime, b64 = encode_image_input(image, mime_type=mime_type)
    return f"data:{mime};base64,{b64}"
