"""Typed autocomplete enums, Literal IDE hints, and dynamic catalog discovery."""

from __future__ import annotations

import json
import os
import re
import struct
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Union

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

try:
    from enum import StrEnum  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    class StrEnum(str, Enum):  # type: ignore[no-redef]
        def __str__(self) -> str:
            return str(self.value)


class _SuggestEnum(StrEnum):
    """Base StrEnum with prefix matching helper."""

    @classmethod
    def values(cls) -> list[str]:
        return [item.value for item in cls]

    @classmethod
    def suggest(cls, prefix: str = "") -> list[str]:
        q = prefix.strip().lower()
        return [v for v in cls.values() if not q or q in v.lower()]


class Models(_SuggestEnum):
    """Built-in Brain model identifiers (still accepts any imported/pulled string ID)."""

    PRIMARY = "primary"
    DEFAULT = "default"
    QWEN3_VL_4B_PRIMARY = "qwen3_vl_4b_primary"
    QWEN3_VL_8B_THINKING = "qwen3_vl_8b_thinking"
    QWEN3_14B_HEAVY = "qwen3_14b_heavy"
    UNLIMITED_OCR_2 = "unlimited_ocr_2"
    NOMIC_EMBED = "nomic_embed"
    QWEN25_VL_7B_ENCODER = "qwen25_vl_7b_encoder"
    QWEN_IMAGE_EDIT = "qwen_image_edit"
    CPSAM_SEGMENTATION = "cpsam_segmentation"
    DINOV2_FEATURES = "dinov2_features"
    ULTRASHARP_UPSCALE = "ultrasharp_upscale"


class LoRAs(_SuggestEnum):
    """On-demand image LoRA identifiers (none loaded by default)."""

    LIGHTNING_8STEPS = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16"
    LIGHTNING_4STEPS = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16"
    QWEN_EDIT_SKIN = "qwen-edit-skin"
    URP_20 = "URP_20"
    HRP_20 = "HRP_20"
    FACE_SWAP = "QIE-2509-Guided-Head-Face-Swap-3000"
    MULTIPLE_ANGLES = "qwen-image-edit-2511-multiple-angles-lora"
    ACTION_V1 = "QWEN_EDIT_ACTION_V1"
    NEXT_SCENE = "next-scene_lora-v2-3000"
    RELIGHT = "Qwen-Edit-Relight"
    LIGHT_RESTORATION = "Qwen-Image-Edit-2509-Light-Restoration-V2"
    UPSCALE_2511 = "qwen_image_edit_2511_upscale"
    UNBLUR_UPSCALE = "Qwen-Image-Edit-Unblur-Upscale_20"
    OBJECT_ADDER = "Qwen-Image-Edit-2511-Object-Adder"
    OBJECT_REMOVER = "Qwen-Image-Edit-2511-Object-Remover"
    PHOTO_TO_ANIME = "Qwen-Image-Edit-2509-Photo-to-Anime_000001000"
    ANIME_2000 = "Qwen-Image-Edit-2511-Anime-2000"
    PI3_20 = "PI3_20"
    NSFW_PLUS = "qwen-image-edit-plus-nsfw-lora"
    NSFW_SNOFS = "Qwen_Snofs_1_3"
    NSFW_SEXGOD = "SEXGOD_FemaleNudity_QwenEdit_2511_v2"

    def with_weight(self, weight: float = 1.0) -> str:
        """Return '<lora_name>:<weight>' for direct passing into generate_image / edit."""
        return f"{self.value}:{float(weight)}"

    @classmethod
    def for_architecture(cls, architecture: str) -> list[str]:
        """Return curated built-in LoRAs compatible with the given model architecture.
        This uses the same architecture normalization as the Rust side."""
        from .catalog import normalize_arch_family
        arch_norm = normalize_arch_family(architecture)
        # Only the qwen_image architecture has built-in LoRAs in this enum
        if arch_norm == "qwen_image":
            return [item.value for item in cls]
        return []


class Minmap(_SuggestEnum):
    """Curated Hugging Face minmap aliases (models/hf_minmap.toml) pullable via brain.pull()."""

    PRIMARY = "primary"
    DEFAULT = "default"
    ALL_LORAS = "all-loras"
    QWEN3_VL_4B_PRIMARY = "qwen3_vl_4b_primary"
    QWEN3_VL_8B_THINKING = "qwen3_vl_8b_thinking"
    QWEN3_14B_HEAVY = "qwen3_14b_heavy"
    UNLIMITED_OCR_2 = "unlimited_ocr_2"
    ULTRASHARP_UPSCALE = "ultrasharp_upscale"
    CPSAM_SEGMENTATION = "cpsam_segmentation"
    DINOV2_FEATURES = "dinov2_features"
    QWEN3_0_6B = "qwen3_0_6b"
    QWEN25_0_5B = "qwen25_0_5b"
    QWEN3_1_7B = "qwen3_1_7b"
    NOMIC_EMBED = "nomic_embed"
    QWEN25_VL_7B_ENCODER = "qwen25_vl_7b_encoder"
    QWEN_IMAGE_EDIT = "qwen_image_edit"
    LIGHTNING_8STEPS = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16"
    LIGHTNING_4STEPS = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16"
    QWEN_EDIT_SKIN = "qwen-edit-skin"
    URP_20 = "URP_20"
    HRP_20 = "HRP_20"
    FACE_SWAP = "QIE-2509-Guided-Head-Face-Swap-3000"
    MULTIPLE_ANGLES = "qwen-image-edit-2511-multiple-angles-lora"
    ACTION_V1 = "QWEN_EDIT_ACTION_V1"
    NEXT_SCENE = "next-scene_lora-v2-3000"
    RELIGHT = "Qwen-Edit-Relight"
    LIGHT_RESTORATION = "Qwen-Image-Edit-2509-Light-Restoration-V2"
    UPSCALE_2511 = "qwen_image_edit_2511_upscale"
    UNBLUR_UPSCALE = "Qwen-Image-Edit-Unblur-Upscale_20"
    OBJECT_ADDER = "Qwen-Image-Edit-2511-Object-Adder"
    OBJECT_REMOVER = "Qwen-Image-Edit-2511-Object-Remover"
    PHOTO_TO_ANIME = "Qwen-Image-Edit-2509-Photo-to-Anime_000001000"
    ANIME_2000 = "Qwen-Image-Edit-2511-Anime-2000"
    PI3_20 = "PI3_20"
    NSFW_PLUS = "qwen-image-edit-plus-nsfw-lora"
    NSFW_SNOFS = "Qwen_Snofs_1_3"
    NSFW_SEXGOD = "SEXGOD_FemaleNudity_QwenEdit_2511_v2"


class Capabilities(_SuggestEnum):
    """Capability tags supported across AIEcosystem models."""

    CHAT = "chat"
    VISION = "vision"
    THINKING = "thinking"
    OCR = "ocr"
    EMBEDDINGS = "embeddings"
    IMAGE_GENERATION = "image_generation"
    UPSCALE = "upscale"
    SEGMENTATION = "segmentation"
    VISUAL_FEATURES = "visual_features"
    TEXT_ENCODER = "text_encoder"
    LORA = "lora"


class Providers(_SuggestEnum):
    """Built-in external model provider presets."""

    NVIDIA = "nvidia"
    OPENROUTER = "openrouter"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OPENAI = "openai"
    GROQ = "groq"
    TOGETHER = "together"
    DEEPSEEK = "deepseek"
    MISTRAL = "mistral"
    CUSTOM_OPENAI = "custom_openai"


class LogLevels(_SuggestEnum):
    """5-level structured log severities."""

    ERROR = "error"
    WARN = "warn"
    INFO = "info"
    DEBUG = "debug"
    TRACE = "trace"


class TaskTypes(_SuggestEnum):
    """Embedding task-type prefixes supported by nomic_embed and embedding models."""

    SEARCH_QUERY = "search_query"
    SEARCH_DOCUMENT = "search_document"
    CLUSTERING = "clustering"
    CLASSIFICATION = "classification"
    SEMANTIC_SIMILARITY = "semantic_similarity"


class Schedulers(_SuggestEnum):
    """Diffusion sampler/scheduler names supported by stable-diffusion.cpp."""

    EULER = "euler"
    KARRAS = "karras"
    EXPONENTIAL = "exponential"
    AYS = "ays"
    SMOOTHSTEP = "smoothstep"


class SoulKinds(_SuggestEnum):
    """Episodic memory categories stored by SoulManager."""

    IDENTITY = "identity"
    USER = "user"
    FACT = "fact"
    PREFERENCE = "preference"
    GOAL = "goal"
    REFLECTION = "reflection"


# IDE Literal unions so editors autocomplete inside string quotes too while still permitting custom strings.
KnownModelLiteral = Literal[
    "primary",
    "default",
    "qwen3_vl_4b_primary",
    "qwen3_vl_8b_thinking",
    "qwen3_14b_heavy",
    "unlimited_ocr_2",
    "nomic_embed",
    "qwen25_vl_7b_encoder",
    "qwen_image_edit",
    "cpsam_segmentation",
    "dinov2_features",
    "ultrasharp_upscale",
]
KnownLoraLiteral = Literal[
    "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16",
    "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16",
    "qwen-edit-skin",
    "URP_20",
    "HRP_20",
    "QIE-2509-Guided-Head-Face-Swap-3000",
    "qwen-image-edit-2511-multiple-angles-lora",
    "QWEN_EDIT_ACTION_V1",
    "next-scene_lora-v2-3000",
    "Qwen-Edit-Relight",
    "Qwen-Image-Edit-2509-Light-Restoration-V2",
    "qwen_image_edit_2511_upscale",
    "Qwen-Image-Edit-Unblur-Upscale_20",
    "Qwen-Image-Edit-2511-Object-Adder",
    "Qwen-Image-Edit-2511-Object-Remover",
    "Qwen-Image-Edit-2509-Photo-to-Anime_000001000",
    "Qwen-Image-Edit-2511-Anime-2000",
    "PI3_20",
    "qwen-image-edit-plus-nsfw-lora",
    "Qwen_Snofs_1_3",
    "SEXGOD_FemaleNudity_QwenEdit_2511_v2",
]
KnownMinmapLiteral = Literal[
    "qwen3_0_6b",
    "qwen25_0_5b",
    "qwen3_1_7b",
    "nomic_embed",
    "qwen25_vl_7b_encoder",
    "qwen_image_edit",
]
KnownCapabilityLiteral = Literal[
    "chat",
    "vision",
    "thinking",
    "ocr",
    "embeddings",
    "image_generation",
    "upscale",
    "segmentation",
    "visual_features",
    "text_encoder",
    "lora",
]
KnownProviderLiteral = Literal[
    "nvidia",
    "openrouter",
    "anthropic",
    "google",
    "openai",
    "groq",
    "together",
    "deepseek",
    "mistral",
    "custom_openai",
]
KnownLogLevelLiteral = Literal["error", "warn", "info", "debug", "trace"]
KnownTaskTypeLiteral = Literal[
    "search_query",
    "search_document",
    "clustering",
    "classification",
    "semantic_similarity",
]
KnownSchedulerLiteral = Literal["euler", "karras", "exponential", "ays", "smoothstep"]
KnownSoulKindLiteral = Literal["identity", "user", "fact", "preference", "goal", "reflection"]

ModelName = Union[Models, KnownModelLiteral, str]
LoraName = Union[LoRAs, KnownLoraLiteral, str]
LoraSpec = Union[
    LoRAs,
    KnownLoraLiteral,
    str,
    Sequence[Union[LoraName, tuple[LoraName, float]]],
    Mapping[LoRAs, float],
    Mapping[KnownLoraLiteral, float],
    Mapping[str, float],
]
MinmapName = Union[Minmap, Models, KnownMinmapLiteral, KnownLoraLiteral, str]
CapabilityName = Union[Capabilities, KnownCapabilityLiteral, str]
ProviderName = Union[Providers, KnownProviderLiteral, str]
LogLevelName = Union[LogLevels, KnownLogLevelLiteral, str]
TaskTypeName = Union[TaskTypes, KnownTaskTypeLiteral, str]
SchedulerName = Union[Schedulers, KnownSchedulerLiteral, str]
SoulKindName = Union[SoulKinds, KnownSoulKindLiteral, str]


def _attr_key(raw: str) -> str:
    key = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").upper()
    if not key:
        return "ITEM"
    if key[0].isdigit():
        return f"ID_{key}"
    return key


class CatalogNamespace:
    """Attribute-accessible dynamic suggestion namespace supporting REPL Tab completion."""

    def __init__(self, entries: dict[str, str]) -> None:
        clean: dict[str, str] = {}
        for attr, val in entries.items():
            if val and val not in clean.values():
                clean[attr] = val
        self._entries = clean

    def __getattr__(self, name: str) -> str:
        if name in self._entries:
            return self._entries[name]
        raise AttributeError(f"{type(self).__name__} has no suggestion {name!r}")

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(self._entries.keys()))

    def __iter__(self):
        return iter(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, item: object) -> bool:
        return item in self._entries.values() or item in self._entries

    def values(self) -> list[str]:
        return list(self._entries.values())

    def items(self) -> list[tuple[str, str]]:
        return list(self._entries.items())

    def suggest(self, prefix: str = "") -> list[str]:
        q = prefix.strip().lower()
        return [v for v in self._entries.values() if not q or q in v.lower()]

    def __repr__(self) -> str:
        return f"CatalogNamespace(count={len(self._entries)})"


class LiveCatalog:
    """Combined static + runtime-imported suggestions for models, LoRAs, minmap, capabilities, and providers."""

    def __init__(
        self,
        *,
        models: CatalogNamespace,
        loras: CatalogNamespace,
        minmap: CatalogNamespace,
        capabilities: CatalogNamespace,
        providers: CatalogNamespace,
        log_levels: CatalogNamespace,
        task_types: CatalogNamespace,
        schedulers: CatalogNamespace,
        soul_kinds: CatalogNamespace,
        installed_loras_by_model: dict[str, list[str]] | None = None,
        installed_loras_all: list[str] | None = None,
        shared_loras: list[str] | None = None,
    ) -> None:
        self.models = models
        self.loras = loras
        self.minmap = minmap
        self.capabilities = capabilities
        self.providers = providers
        self.log_levels = log_levels
        self.task_types = task_types
        self.schedulers = schedulers
        self.soul_kinds = soul_kinds
        self._installed_loras_by_model = installed_loras_by_model or {}
        self._installed_loras_all = list(installed_loras_all or [])
        self._shared_loras = list(shared_loras or [])

    def loras_for(self, model_id: str | None = None, prefix: str = "") -> CatalogNamespace:
        """Return ONLY installed LoRAs we currently have that are compatible with `model_id`."""
        q = prefix.strip().lower()
        if model_id:
            vals = list(self._installed_loras_by_model.get(str(model_id), []))
        else:
            vals = list(self._installed_loras_all)
        filtered = [v for v in vals if not q or q in v.lower()]
        return _values_to_namespace(filtered)

    def shared_loras(self, prefix: str = "") -> CatalogNamespace:
        """Return installed shared LoRAs usable across compatible image models."""
        q = prefix.strip().lower()
        return _values_to_namespace([v for v in self._shared_loras if not q or q in v.lower()])

    def suggest(
        self,
        kind: str = "all",
        prefix: str = "",
        *,
        model: str | None = None,
    ) -> dict[str, list[str]]:
        mapping = {
            "models": self.models,
            "loras": self.loras_for(model) if model is not None else self.loras,
            "minmap": self.minmap,
            "capabilities": self.capabilities,
            "providers": self.providers,
            "log_levels": self.log_levels,
            "task_types": self.task_types,
            "schedulers": self.schedulers,
            "soul_kinds": self.soul_kinds,
        }
        clean_kind = kind.strip().lower()
        if clean_kind in ("all", "*", ""):
            return {k: ns.suggest(prefix) for k, ns in mapping.items()}
        if clean_kind in mapping:
            return {clean_kind: mapping[clean_kind].suggest(prefix)}
        raise ValueError(
            f"Unknown suggestion category {kind!r}. Choose from 'all' or {', '.join(mapping)}."
        )

    def to_dict(self) -> dict[str, list[str]]:
        return self.suggest("all")

    def __repr__(self) -> str:
        return (
            f"LiveCatalog(models={len(self.models)}, loras={len(self.loras)}, "
            f"minmap={len(self.minmap)}, capabilities={len(self.capabilities)})"
        )


def normalize_arch_family(raw: str) -> str:
    lower = re.sub(r"[-./]+", "_", raw.strip().lower())
    if "qwen" in lower and ("image" in lower or "edit" in lower):
        return "qwen_image"
    if "kontext" in lower or lower.startswith("flux") or "chroma" in lower:
        return "flux"
    if "sdxl" in lower or "pony" in lower or "illustrious" in lower:
        return "sdxl"
    if "sd3" in lower:
        return "sd3"
    if "sd_1_5" in lower or "sd15" in lower or "sd_15" in lower:
        return "sd15"
    return lower


def architectures_compatible(lora_arches: list[str], model_arch: str | None) -> bool:
    ma = (model_arch or "").strip()
    if not ma:
        return False
    mfam = normalize_arch_family(ma)
    return any(la.lower() == ma.lower() or normalize_arch_family(la) == mfam for la in lora_arches)


def inspect_safetensors_lora(path: str | Path) -> dict[str, Any]:
    """Read only the .safetensors JSON header (zero tensor weights loaded) to detect LoRA architecture."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 16:
        return {"is_lora": False, "compatible_architectures": []}
    with p.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
            return {"is_lora": False, "compatible_architectures": []}
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    meta = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else {}
    keys = [k for k in hdr.keys() if k != "__metadata__"]
    low = [k.lower() for k in keys]
    is_lora = any(
        tok in kl
        for kl in low
        for tok in ("lora_a", "lora_b", "lora_unet", "lora_te", "lora_down", "lora_up", ".lora.")
    ) or any(kl.endswith(".alpha") for kl in low) or "ss_network_module" in meta

    arches: list[str] = []
    if is_lora:
        if any(
            "transformer_blocks" in kl
            and any(t in kl for t in ("add_k_proj", "add_q_proj", "img_mod", "txt_mod", "to_added_kv"))
            for kl in low
        ):
            arches = ["qwen_image_edit", "qwen_image"]
        elif any("double_blocks" in kl or "single_blocks" in kl for kl in low):
            arches = ["flux", "flux_kontext"]
        elif any("lora_te2" in kl or "conditioner.embedders.1" in kl or "add_embedding" in kl for kl in low):
            arches = ["sdxl"]
        elif any("joint_blocks" in kl for kl in low):
            arches = ["sd3"]
        elif any("down_blocks" in kl or "up_blocks" in kl for kl in low):
            arches = ["sd15"]
        else:
            ma = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").strip()
            if ma:
                fam = normalize_arch_family(ma)
                if fam == "qwen_image":
                    arches = ["qwen_image_edit", "qwen_image"]
                elif fam == "flux":
                    arches = ["flux", "flux_kontext"]
                else:
                    arches = [fam]
    return {
        "is_lora": is_lora,
        "compatible_architectures": arches,
        "tensor_count": len(keys),
        "source_repo": meta.get("repoId"),
    }


def _values_to_namespace(values: list[str]) -> CatalogNamespace:
    out: dict[str, str] = {}
    for val in values:
        if val not in out.values():
            attr = _attr_key(val)
            while attr in out and out[attr] != val:
                attr = f"{attr}_ALT"
            out[attr] = val
    return CatalogNamespace(out)


def _merge_enum_and_dynamic(enum_cls: type[_SuggestEnum], dynamic_values: list[str]) -> CatalogNamespace:
    merged: dict[str, str] = {m.name: m.value for m in enum_cls}
    for val in dynamic_values:
        if val not in merged.values():
            attr = _attr_key(val)
            while attr in merged and merged[attr] != val:
                attr = f"{attr}_ALT"
            merged[attr] = val
    return CatalogNamespace(merged)


def _default_home(home: str | Path | None = None) -> Path:
    if home is not None:
        return Path(home).expanduser().resolve()
    env_home = os.environ.get("AIECO_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    opt = Path("/opt/aiecosystem")
    if (opt / "models/manifest.toml").is_file() or (opt / "config/config.json").is_file():
        return opt
    return Path.cwd()


def discover_catalog(
    home: str | Path | None = None,
    config_path: str | Path | None = None,
) -> LiveCatalog:
    """Discover both built-in suggestions and any runtime-imported/pulled models, LoRAs, and providers."""
    root = _default_home(home)
    cfg_file = Path(config_path) if config_path is not None else (root / "config/config.json")
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file

    dyn_models: list[str] = []
    dyn_caps: list[str] = []
    dyn_providers: list[str] = []
    dyn_loras: list[str] = []
    dyn_minmap: list[str] = []
    shared_dir = root / "models/utils/image_gen/loras"
    lora_dirs: list[Path] = [shared_dir]
    # Add per-architecture shared LoRA directories
    for arch_dir in ["models/utils/flux/loras", "models/utils/sdxl/loras", "models/utils/sd3/loras", "models/utils/sd15/loras", "models/utils/llama/loras", "models/utils/onnx/loras", "models/utils/upscale/loras", "models/utils/loras"]:
        p = root / arch_dir
        if p.is_dir() and p not in lora_dirs:
            lora_dirs.append(p)
    img_models_meta: dict[str, dict[str, Any]] = {}
    minmap_lora_meta: dict[str, dict[str, Any]] = {}
    cfg_loras_meta: dict[str, dict[str, Any]] = {}

    manifest_path = root / "models/manifest.toml"
    if tomllib is not None and manifest_path.is_file():
        try:
            manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
            for row in manifest.get("models") or []:
                mid = str(row.get("id") or "").strip()
                if mid:
                    dyn_models.append(mid)
                caps = [str(c).strip() for c in (row.get("capabilities") or [])]
                dyn_caps.extend(caps)
                ldir = row.get("lora_dir")
                if ldir:
                    p = Path(str(ldir))
                    lora_dirs.append(p if p.is_absolute() else (root / p))
                # Include ALL models that can use LoRAs, not just image_generation
                backend = str(row.get("backend") or "llama").lower()
                supports_lora = (
                    (backend == "stable_diffusion" and ("image_generation" in caps or "image_editing" in caps or "upscale" in caps))
                    or (backend in ("llama", "llama_ocr2") and ("chat" in caps or "embeddings" in caps or "vision" in caps or "ocr" in caps))
                    or (backend == "onnx" and ("segmentation" in caps or "visual_features" in caps))
                )
                if row.get("enabled", True) and supports_lora:
                    img_models_meta[mid] = {
                        "architecture": row.get("architecture"),
                        "lora_dir": row.get("lora_dir"),
                    }
        except Exception:
            pass

    minmap_path = root / "models/hf_minmap.toml"
    if tomllib is not None and minmap_path.is_file():
        try:
            mm = tomllib.loads(minmap_path.read_text(encoding="utf-8"))
            for row in mm.get("entries") or []:
                eid = str(row.get("id") or "").strip()
                if eid:
                    dyn_minmap.append(eid)
                for cap in row.get("capabilities") or []:
                    dyn_caps.append(str(cap).strip())
                if str(row.get("kind") or "").lower() == "lora":
                    minmap_lora_meta[eid] = {
                        "arches": list(row.get("compatible_architectures") or []),
                        "models": list(row.get("compatible_models") or []),
                        "shared": bool(row.get("shared", True)),
                    }
        except Exception:
            pass

    if cfg_file.is_file():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            disabled_set = set(cfg.get("disabled_models") or [])
            for mid, row in (cfg.get("models") or {}).items():
                mid_s = str(mid).strip()
                dyn_models.append(mid_s)
                if isinstance(row, dict):
                    caps = [str(c).strip() for c in (row.get("capabilities") or [])]
                    dyn_caps.extend(caps)
                    if row.get("lora_dir"):
                        p = Path(str(row["lora_dir"]))
                        lora_dirs.append(p if p.is_absolute() else (root / p))
                    backend = str(row.get("backend") or "llama").lower()
                    supports_lora = (
                        (backend == "stable_diffusion" and ("image_generation" in caps or "image_editing" in caps or "upscale" in caps))
                        or (backend in ("llama", "llama_ocr2") and ("chat" in caps or "embeddings" in caps or "vision" in caps or "ocr" in caps))
                        or (backend == "onnx" and ("segmentation" in caps or "visual_features" in caps))
                    )
                    if row.get("enabled", True) and mid_s not in disabled_set and supports_lora:
                        existing = img_models_meta.setdefault(mid_s, {})
                        if row.get("architecture") is not None:
                            existing["architecture"] = row.get("architecture")
                        if row.get("lora_dir") is not None:
                            existing["lora_dir"] = row.get("lora_dir")
            for mid_d in disabled_set:
                img_models_meta.pop(mid_d, None)
            for lid, lrow in (cfg.get("loras") or {}).items():
                if isinstance(lrow, dict):
                    cfg_loras_meta[str(lid)] = {
                        "arches": list(lrow.get("compatible_architectures") or []),
                        "models": list(lrow.get("compatible_models") or []),
                        "shared": bool(lrow.get("shared", True)),
                    }
            for pname in (cfg.get("external_providers") or {}).keys():
                dyn_providers.append(str(pname).strip())
        except Exception:
            pass

    discovered_files: dict[str, Path] = {}
    seen_dirs: set[Path] = set()
    for ldir in lora_dirs:
        if ldir in seen_dirs or not ldir.is_dir():
            continue
        seen_dirs.add(ldir)
        for child in sorted(ldir.iterdir()):
            if child.is_file() and child.suffix.lower() in (".safetensors", ".gguf", ".pt", ".bin"):
                discovered_files.setdefault(child.stem, child)

    installed_by_model: dict[str, list[str]] = {mid: [] for mid in img_models_meta}
    installed_all: list[str] = []
    shared_loras_list: list[str] = []
    for stem, fpath in sorted(discovered_files.items()):
        arches: list[str] = []
        explicit_models: list[str] = []
        shared_flag = True
        if fpath.suffix.lower() == ".safetensors":
            try:
                insp = inspect_safetensors_lora(fpath)
                arches = list(insp.get("compatible_architectures") or [])
            except Exception:
                pass
        if stem in cfg_loras_meta:
            if not arches:
                arches = list(cfg_loras_meta[stem]["arches"])
            explicit_models = list(cfg_loras_meta[stem]["models"])
            shared_flag = cfg_loras_meta[stem]["shared"]
        if stem in minmap_lora_meta:
            if not arches:
                arches = list(minmap_lora_meta[stem]["arches"])
            if not explicit_models:
                explicit_models = list(minmap_lora_meta[stem]["models"])
            shared_flag = minmap_lora_meta[stem]["shared"]

        matched_models: list[str] = []
        for mid, mmeta in img_models_meta.items():
            eff_arch = mmeta.get("architecture") or mid
            ok = (mid in explicit_models) or (
                bool(arches) and architectures_compatible(arches, eff_arch)
            ) or (not arches and not explicit_models)
            if ok:
                matched_models.append(mid)
                installed_by_model[mid].append(stem)

        if matched_models or not img_models_meta:
            dyn_loras.append(stem)
            installed_all.append(stem)
            if shared_flag or len(matched_models) > 1:
                shared_loras_list.append(stem)

    return LiveCatalog(
        models=_merge_enum_and_dynamic(Models, dyn_models),
        loras=_merge_enum_and_dynamic(LoRAs, dyn_loras),
        minmap=_merge_enum_and_dynamic(Minmap, dyn_minmap),
        capabilities=_merge_enum_and_dynamic(Capabilities, dyn_caps),
        providers=_merge_enum_and_dynamic(Providers, dyn_providers),
        log_levels=_merge_enum_and_dynamic(LogLevels, []),
        task_types=_merge_enum_and_dynamic(TaskTypes, []),
        schedulers=_merge_enum_and_dynamic(Schedulers, []),
        soul_kinds=_merge_enum_and_dynamic(SoulKinds, []),
        installed_loras_by_model=installed_by_model,
        installed_loras_all=installed_all,
        shared_loras=shared_loras_list,
    )


__all__ = [
    "Capabilities",
    "CapabilityName",
    "CatalogNamespace",
    "LiveCatalog",
    "LogLevelName",
    "LogLevels",
    "LoraName",
    "LoRAs",
    "Minmap",
    "MinmapName",
    "ModelName",
    "Models",
    "ProviderName",
    "Providers",
    "SchedulerName",
    "Schedulers",
    "SoulKindName",
    "SoulKinds",
    "TaskTypeName",
    "TaskTypes",
    "discover_catalog",
]
