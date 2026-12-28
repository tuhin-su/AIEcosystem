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
    architecture: str | None = None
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
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    delegation_chain: list[str] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    soul_memories_added: list[dict[str, Any]] = field(default_factory=list)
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
        tool_calls = list(msg.get("tool_calls") or [])
        chain = list(data.get("aieco_delegation_chain") or [])
        artifacts = list(data.get("aieco_artifacts") or [])
        soul_memories = list(data.get("aieco_soul_memories_added") or [])
        return cls(
            model=data.get("model") or default_model,
            text=content,
            thinking=thinking,
            tool_calls=tool_calls,
            delegation_chain=chain,
            artifacts=artifacts,
            soul_memories_added=soul_memories,
            finish_reason=first.get("finish_reason"),
            usage=dict(data.get("usage") or {}),
            raw=data,
        )

    def to_images(self) -> list["ImageResult"]:
        """Returns all image artifacts emitted by this Brain run (disk or RAM), in order."""
        images: list[ImageResult] = []
        for art in self.artifacts:
            p = art.get("path")
            b64 = art.get("b64_json")
            if p and not str(p).startswith("ram://"):
                path = Path(p)
                if path.is_file():
                    images.append(
                        ImageResult(
                            model=str(art.get("model") or self.model),
                            output_path=path,
                            bytes_data=path.read_bytes(),
                            model_chain=list(self.delegation_chain),
                            raw=art,
                        )
                    )
                    continue
            if b64:
                images.append(
                    ImageResult(
                        model=str(art.get("model") or self.model),
                        output_path=None,
                        bytes_data=base64.b64decode(b64),
                        model_chain=list(self.delegation_chain),
                        raw=art,
                    )
                )
        return images

    def to_image(self) -> "ImageResult | None":
        """Returns the latest image artifact emitted by this Brain run (disk or RAM), if any."""
        images = self.to_images()
        return images[-1] if images else None


@dataclass
class SoulMemoryEntry:
    """One persistent episodic memory note stored by the local Brain Soul."""

    ts: str
    kind: str
    model: str
    note: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SoulMemoryEntry:
        return cls(
            ts=str(data.get("ts") or ""),
            kind=str(data.get("kind") or "reflection"),
            model=str(data.get("model") or ""),
            note=str(data.get("note") or ""),
        )


@dataclass
class SoulSnapshot:
    """Live view of SOUL.md identity, runtime/hardware self-state, and episodic memories."""

    enabled: bool
    soul_path: str
    memory_path: str
    soul_md: str
    self_state: str
    memories: list[SoulMemoryEntry] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SoulSnapshot:
        return cls(
            enabled=bool(data.get("enabled", True)),
            soul_path=str(data.get("soul_path") or ""),
            memory_path=str(data.get("memory_path") or ""),
            soul_md=str(data.get("soul_md") or ""),
            self_state=str(data.get("self_state") or ""),
            memories=[SoulMemoryEntry.from_dict(e) for e in (data.get("memories") or [])],
            raw=data,
        )


@dataclass
class LogSnapshot:
    """Live view of runtime 5-level logging configuration and recent log lines."""

    enabled: bool
    loaded: bool
    level: str
    level_num: int
    console: bool
    dir: str
    file: str
    exists: bool
    size_bytes: int
    lines: list[str] = field(default_factory=list)
    levels: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogSnapshot:
        return cls(
            enabled=bool(data.get("enabled", False)),
            loaded=bool(data.get("loaded", False)),
            level=str(data.get("level") or "info"),
            level_num=int(data.get("level_num") or 3),
            console=bool(data.get("console", True)),
            dir=str(data.get("dir") or ""),
            file=str(data.get("file") or ""),
            exists=bool(data.get("exists", False)),
            size_bytes=int(data.get("size_bytes") or 0),
            lines=list(data.get("lines") or []),
            levels=list(data.get("levels") or []),
            raw=data,
        )


def _cosine_vectors(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


@dataclass
class EmbeddingResult:
    model: str
    dimensions: int
    vectors: list[list[float]]
    raw: dict[str, Any] = field(default_factory=dict)

    def cosine(self, i: int = 0, j: int = 1) -> float:
        return _cosine_vectors(self.vectors[i], self.vectors[j])

    def cosine_matrix(self) -> list[list[float]]:
        return [
            [_cosine_vectors(a, b) for b in self.vectors]
            for a in self.vectors
        ]


def _resolve_result_bytes(bytes_data: bytes, output_path: Path | None, label: str) -> bytes:
    if bytes_data:
        return bytes_data
    if output_path and output_path.is_file():
        return output_path.read_bytes()
    raise AIEcosystemError(f"{label} has no image bytes or output_path on disk")


def _save_result_bytes(
    bytes_data: bytes, output_path: Path | None, dest: str | Path, label: str
) -> Path:
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_resolve_result_bytes(bytes_data, output_path, label))
    return target


@dataclass
class ImageResult:
    model: str
    output_path: Path | None = None
    bytes_data: bytes = b""
    width: int = 0
    height: int = 0
    model_chain: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        return _resolve_result_bytes(self.bytes_data, self.output_path, "ImageResult")

    def __bytes__(self) -> bytes:
        return self.to_bytes()

    def save(self, dest: str | Path) -> Path:
        return _save_result_bytes(self.bytes_data, self.output_path, dest, "ImageResult")


@dataclass
class UpscaleResult:
    model: str
    output_path: Path | None = None
    input_size: tuple[int, int] = (0, 0)
    output_size: tuple[int, int] = (0, 0)
    bytes_data: bytes = b""
    raw: dict[str, Any] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        return _resolve_result_bytes(self.bytes_data, self.output_path, "UpscaleResult")

    def __bytes__(self) -> bytes:
        return self.to_bytes()

    def save(self, dest: str | Path) -> Path:
        return _save_result_bytes(self.bytes_data, self.output_path, dest, "UpscaleResult")


class SegmentResult(dict):
    """Segmentation output dict with direct byte/save/instance helpers."""

    @property
    def mask_bytes(self) -> bytes:
        b64 = self.get("mask_png_base64") or ""
        return base64.b64decode(b64) if b64 else b""

    @property
    def instance_mask_bytes(self) -> bytes:
        b64 = self.get("instance_mask_png_base64") or ""
        return base64.b64decode(b64) if b64 else b""

    @property
    def instances(self) -> list[dict[str, Any]]:
        return list(self.get("instances") or [])

    @property
    def instance_count(self) -> int:
        return int(self.get("instance_count", len(self.instances)))

    @property
    def embedding(self) -> list[float]:
        return list(self.get("embedding") or [])

    def save_mask(self, dest: str | Path) -> Path:
        raw = self.mask_bytes
        if not raw:
            raise AIEcosystemError("SegmentResult contains no mask_png_base64")
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return target

    def save_instance_mask(self, dest: str | Path) -> Path:
        raw = self.instance_mask_bytes
        if not raw:
            raise AIEcosystemError("SegmentResult contains no instance_mask_png_base64")
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return target

    def mask_image(self) -> ImageResult:
        """Wraps the binary segmentation mask PNG in RAM as an ImageResult for inpainting/upscaling."""
        raw = self.mask_bytes
        if not raw:
            raise AIEcosystemError("SegmentResult contains no mask_png_base64")
        return ImageResult(
            model=str(self.get("model") or "cpsam_segmentation"),
            output_path=None,
            bytes_data=raw,
            width=int(self.get("mask_width") or 0),
            height=int(self.get("mask_height") or 0),
            raw=dict(self),
        )

    def instance_image(self) -> ImageResult:
        """Wraps the colorized RGB instance mask PNG in RAM as an ImageResult."""
        raw = self.instance_mask_bytes
        if not raw:
            raise AIEcosystemError("SegmentResult contains no instance_mask_png_base64")
        return ImageResult(
            model=str(self.get("model") or "cpsam_segmentation"),
            output_path=None,
            bytes_data=raw,
            width=int(self.get("mask_width") or 0),
            height=int(self.get("mask_height") or 0),
            raw=dict(self),
        )


class FeaturesResult(dict):
    """Visual features output dict with CLS, patch grid, and cosine similarity helpers."""

    @property
    def features(self) -> list[float]:
        return list(self.get("features") or [])

    @property
    def patches(self) -> list[list[float]]:
        return list(self.get("patches") or [])

    @property
    def patch_grid(self) -> tuple[int, int]:
        g = self.get("patch_grid") or [0, 0]
        return (int(g[0]), int(g[1]))

    @property
    def patch_saliency(self) -> list[float]:
        return list(self.get("patch_saliency") or [])

    def cosine(self, other: FeaturesResult | list[float]) -> float:
        other_vec = other.features if isinstance(other, FeaturesResult) else list(other)
        return _cosine_vectors(self.features, other_vec)


ImageInput = str | Path | bytes | bytearray | memoryview | ImageResult | UpscaleResult | SegmentResult


@dataclass
class DebugEvent:
    ts: str
    kind: str
    model: str | None
    detail: str
    event_type: str = "trace"
    raw: dict[str, Any] = field(default_factory=dict)


def _mime_from_path(path: Path | None, default: str = "image/png") -> str:
    if path is None:
        return default
    suf = path.suffix.lower()
    if suf in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suf == ".webp":
        return "image/webp"
    return default


def encode_image_input(image: Any, mime_type: str = "image/png") -> tuple[str, str]:
    """Convert a path, bytes, ImageResult, UpscaleResult, SegmentResult, PIL image, or data URL into (mime_type, base64_str)."""
    if isinstance(image, SegmentResult):
        raw = image.mask_bytes or image.instance_mask_bytes
        if not raw:
            raise AIEcosystemError("SegmentResult contains neither mask_png_base64 nor instance_mask_png_base64")
        return "image/png", base64.b64encode(raw).decode("ascii")
    if isinstance(image, (ImageResult, UpscaleResult)):
        detected = _mime_from_path(image.output_path, mime_type)
        return detected, base64.b64encode(image.to_bytes()).decode("ascii")
    if isinstance(image, (bytes, bytearray, memoryview)):
        return mime_type, base64.b64encode(bytes(image)).decode("ascii")
    if isinstance(image, Path) or (isinstance(image, str) and not image.startswith("data:") and len(image) < 512 and Path(image).is_file()):
        path = Path(image)
        return _mime_from_path(path, mime_type), base64.b64encode(path.read_bytes()).decode("ascii")
    if isinstance(image, str) and image.startswith("data:"):
        head, _, b64 = image.partition(",")
        mime = head[5:].split(";")[0] or mime_type
        return mime, b64
    if isinstance(image, str):
        return mime_type, image
    # Support PIL.Image.Image (or compatible objects) without requiring a Pillow dependency
    if hasattr(image, "save") and hasattr(image, "mode"):
        import io

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return "image/png", base64.b64encode(buf.getvalue()).decode("ascii")
    raise AIEcosystemError(f"Unsupported image input type: {type(image)!r}")


def image_to_data_url(image: Any, mime_type: str = "image/png") -> str:
    if isinstance(image, str) and (image.startswith("data:") or image.startswith("http://") or image.startswith("https://")):
        return image
    mime, b64 = encode_image_input(image, mime_type=mime_type)
    return f"data:{mime};base64,{b64}"


def normalize_image_list(
    images: ImageInput | list[ImageInput] | tuple[ImageInput, ...] | None,
) -> list[Any]:
    if images is None:
        return []
    if isinstance(images, (list, tuple)):
        return list(images)
    return [images]


def normalize_lora_list(loras: Any) -> list[str]:
    """Normalize str, (name, weight), {name: weight}, {'name': ..., 'weight': ...}, or lists thereof into ['stem[:weight]']."""
    if loras is None:
        return []
    if isinstance(loras, dict):
        if "name" in loras or "id" in loras:
            name = str(loras.get("name") or loras.get("id") or "").strip()
            w = loras.get("weight", loras.get("scale"))
            return [f"{name}:{float(w)}" if w is not None else name] if name else []
        return [f"{str(k).strip()}:{float(v)}" for k, v in loras.items() if str(k).strip()]
    items = list(loras) if isinstance(loras, (list, tuple)) else [loras]
    out: list[str] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, str):
            for part in item.split(","):
                t = part.strip()
                if t:
                    out.append(t)
        elif isinstance(item, (list, tuple)) and len(item) >= 1:
            name = str(item[0]).strip()
            if name:
                out.append(f"{name}:{float(item[1])}" if len(item) > 1 and item[1] is not None else name)
        elif isinstance(item, dict):
            out.extend(normalize_lora_list(item))
        else:
            raise AIEcosystemError(f"Unsupported LoRA specification: {item!r}")
    return out


def build_hf_pull_payload(
    target: str,
    *,
    file: str | None = None,
    id: str | None = None,
    kind: str | None = None,
    quant: str | None = None,
    purpose: str | None = None,
    capabilities: list[str] | None = None,
    ctx: int | None = None,
    gpu_layers: int | None = None,
    primary: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Build a request payload for runtime `hf_minmap.toml` or arbitrary Hugging Face pulls."""
    clean_target = str(target or "").strip()
    if not clean_target:
        raise AIEcosystemError("'target' (minmap alias or Hugging Face owner/repo) must not be empty")
    payload: dict[str, Any] = {"target": clean_target}
    optional: dict[str, Any] = {
        "file": file,
        "id": id,
        "kind": kind,
        "quant": quant,
        "purpose": purpose,
        "capabilities": list(capabilities) if capabilities else None,
        "ctx": ctx,
        "gpu_layers": gpu_layers,
    }
    for k, v in optional.items():
        if v is not None:
            payload[k] = v
    if primary:
        payload["primary"] = True
    if force:
        payload["force"] = True
    return payload
