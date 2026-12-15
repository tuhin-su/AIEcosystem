"""AIEcosystem Python SDK — non-API Brain (Unix IPC) + explicit APIClient (HTTP)."""

from __future__ import annotations

from typing import Any

from .brain import Brain
from .components import BrainConfigManager, LogManager, ModelRegistry, SoulManager, scan_model_path
from .models import (
    ChatModel,
    EmbeddingModel,
    ImageGenModel,
    ModelHandle,
    ModelSet,
    OcrModel,
    OnnxModel,
    UpscaleModel,
)
from .types import (
    AIEcosystemError,
    ChatResult,
    DebugEvent,
    EmbeddingResult,
    FeaturesResult,
    ImageInput,
    ImageResult,
    LogSnapshot,
    ModelInfo,
    SegmentResult,
    SoulMemoryEntry,
    SoulSnapshot,
    UpscaleResult,
)
from .unix_transport import UnixBrainTransport

__all__ = [
    "APIClient",
    "AIEcosystemError",
    "Brain",
    "BrainConfigManager",
    "ChatModel",
    "ChatResult",
    "DebugEvent",
    "EmbeddingModel",
    "EmbeddingResult",
    "FeaturesResult",
    "ImageGenModel",
    "ImageInput",
    "ImageResult",
    "LogManager",
    "LogSnapshot",
    "ModelHandle",
    "ModelInfo",
    "ModelRegistry",
    "ModelSet",
    "OcrModel",
    "OnnxModel",
    "SegmentResult",
    "SoulManager",
    "SoulMemoryEntry",
    "SoulSnapshot",
    "UnixBrainTransport",
    "UpscaleModel",
    "UpscaleResult",
    "scan_model_path",
]


def __getattr__(name: str) -> Any:
    """Load HTTP APIClient only when explicitly imported."""
    if name == "APIClient":
        from .api_client import APIClient

        return APIClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
