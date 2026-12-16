"""AIEcosystem Python SDK — non-API Brain (Unix IPC) + explicit APIClient (HTTP)."""

from __future__ import annotations

from typing import Any

from .brain import Brain
from .catalog import (
    Capabilities,
    CapabilityName,
    CatalogNamespace,
    LiveCatalog,
    LogLevelName,
    LogLevels,
    LoraName,
    LoRAs,
    LoraSpec,
    Minmap,
    MinmapName,
    ModelName,
    Models,
    ProviderName,
    Providers,
    SchedulerName,
    Schedulers,
    SoulKindName,
    SoulKinds,
    TaskTypeName,
    TaskTypes,
    discover_catalog,
)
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
    "Capabilities",
    "CapabilityName",
    "CatalogNamespace",
    "ChatModel",
    "ChatResult",
    "DebugEvent",
    "EmbeddingModel",
    "EmbeddingResult",
    "FeaturesResult",
    "ImageGenModel",
    "ImageInput",
    "ImageResult",
    "LiveCatalog",
    "LogLevelName",
    "LogLevels",
    "LogManager",
    "LogSnapshot",
    "LoraName",
    "LoRAs",
    "LoraSpec",
    "Minmap",
    "MinmapName",
    "ModelHandle",
    "ModelInfo",
    "ModelName",
    "ModelRegistry",
    "Models",
    "ModelSet",
    "OcrModel",
    "OnnxModel",
    "ProviderName",
    "Providers",
    "SchedulerName",
    "Schedulers",
    "SegmentResult",
    "SoulKindName",
    "SoulKinds",
    "SoulManager",
    "SoulMemoryEntry",
    "SoulSnapshot",
    "TaskTypeName",
    "TaskTypes",
    "UnixBrainTransport",
    "UpscaleModel",
    "UpscaleResult",
    "discover_catalog",
    "scan_model_path",
]


def __getattr__(name: str) -> Any:
    """Load HTTP APIClient only when explicitly imported."""
    if name == "APIClient":
        from .api_client import APIClient

        return APIClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
