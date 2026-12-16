"""Modular BrainConfigManager and ModelRegistry components."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .catalog import (
    CapabilityName,
    LogLevelName,
    ModelName,
    ProviderName,
    SoulKindName,
    architectures_compatible,
    discover_catalog,
    inspect_safetensors_lora,
)
from .types import AIEcosystemError, LogSnapshot, ModelInfo, SoulMemoryEntry, SoulSnapshot

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]


def _parse_manifest_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"models": []}
    raw = path.read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(raw)
    # Minimal fallback parser for [[models]] blocks on Python 3.10
    models: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s == "[[models]]":
            if current is not None:
                models.append(current)
            current = {}
            continue
        if s.startswith("["):
            if current is not None:
                models.append(current)
                current = None
            continue
        if current is not None and "=" in s:
            k, _, v = s.partition("=")
            k = k.strip()
            v = v.strip()
            if v.startswith('"') and v.endswith('"'):
                current[k] = v[1:-1]
            elif v in ("true", "false"):
                current[k] = v == "true"
            elif v.startswith("[") and v.endswith("]"):
                current[k] = [x.strip().strip('"').strip("'") for x in v[1:-1].split(",") if x.strip()]
            else:
                try:
                    current[k] = int(v) if "." not in v else float(v)
                except ValueError:
                    current[k] = v
    if current is not None:
        models.append(current)
    return {"models": models}


EXTERNAL_PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "nvidia": {
        "display_name": "NVIDIA NIM",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "env_var": "NVIDIA_API_KEY",
    },
    "openrouter": {
        "display_name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "env_var": "OPENROUTER_API_KEY",
    },
    "anthropic": {
        "display_name": "Anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "env_var": "ANTHROPIC_API_KEY",
    },
    "google": {
        "display_name": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "env_var": "GEMINI_API_KEY",
    },
    "openai": {
        "display_name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "env_var": "OPENAI_API_KEY",
    },
    "groq": {
        "display_name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "env_var": "GROQ_API_KEY",
    },
    "together": {
        "display_name": "Together AI",
        "base_url": "https://api.together.xyz/v1",
        "env_var": "TOGETHER_API_KEY",
    },
    "deepseek": {
        "display_name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "env_var": "DEEPSEEK_API_KEY",
    },
    "mistral": {
        "display_name": "Mistral AI",
        "base_url": "https://api.mistral.ai/v1",
        "env_var": "MISTRAL_API_KEY",
    },
    "custom_openai": {
        "display_name": "Custom OpenAI-Compatible",
        "base_url": "http://127.0.0.1:8000/v1",
        "env_var": "CUSTOM_OPENAI_API_KEY",
    },
}

_PROVIDER_ALIASES: dict[str, str] = {
    "nim": "nvidia",
    "nvidia-nim": "nvidia",
    "nv": "nvidia",
    "open-router": "openrouter",
    "claude": "anthropic",
    "gemini": "google",
    "google-gemini": "google",
    "custom": "custom_openai",
    "openai_compat": "custom_openai",
    "openai-compatible": "custom_openai",
}


def _resolve_provider_meta(
    provider: str,
    base_url: str | None = None,
    protocol: str | None = None,
    cfg: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, str]]:
    norm = provider.strip().lower().replace(" ", "_")
    canonical = _PROVIDER_ALIASES.get(norm, norm.replace("-", "_"))
    if canonical in EXTERNAL_PROVIDER_PRESETS:
        return canonical, canonical, dict(EXTERNAL_PROVIDER_PRESETS[canonical])

    clean_id = sanitize_model_id(provider)
    existing = ((cfg or {}).get("external_providers") or {}).get(clean_id)
    if existing or (base_url and base_url.strip()):
        kind_map = {
            "openai": "custom_openai",
            "openai_compat": "custom_openai",
            "custom_openai": "custom_openai",
            "anthropic": "anthropic",
            "google": "google",
            "gemini": "google",
        }
        kind = kind_map.get((protocol or "").strip().lower()) or (
            existing.get("kind") if isinstance(existing, dict) else "custom_openai"
        )
        return (
            clean_id,
            kind,
            {
                "display_name": provider.strip(),
                "base_url": (base_url or (existing or {}).get("base_url") or "http://127.0.0.1:8000/v1").strip(),
                "env_var": f"{clean_id.upper()}_API_KEY",
            },
        )
    raise AIEcosystemError(
        f"Unknown external provider '{provider}'. Pass base_url=... for any custom OpenAI-compatible provider, or choose from: {', '.join(EXTERNAL_PROVIDER_PRESETS)}"
    )


def sanitize_model_id(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")


def scan_model_path(target: str | Path) -> dict[str, Any]:
    """Scan a model file or directory (GGUF, ONNX, Safetensors, Diffusers) and infer metadata."""
    p = Path(target).expanduser().resolve()
    if not p.exists():
        raise AIEcosystemError(f"Model path does not exist: {p}")

    if p.is_dir():
        if (p / "model_index.json").is_file() or ((p / "unet").is_dir() and (p / "vae").is_dir()):
            return {
                "kind": "diffusers",
                "default_id": sanitize_model_id(p.name),
                "backend": "stable_diffusion",
                "path": str(p),
                "mmproj_path": None,
                "capabilities": ["image_generation"],
                "recommended_ctx": 0,
                "gpu_layers": None,
            }
        ggufs = sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() == ".gguf")
        if ggufs:
            mm = next((x for x in ggufs if "mmproj" in x.name.lower()), None)
            main = next((x for x in ggufs if x != mm), ggufs[0])
            info = scan_model_path(main)
            if mm and not info["mmproj_path"]:
                info["mmproj_path"] = str(mm)
                if "vision" not in info["capabilities"]:
                    info["capabilities"].append("vision")
            return info
        for ext in (".onnx", ".safetensors", ".pth", ".ckpt"):
            found = next((x for x in p.iterdir() if x.is_file() and x.suffix.lower() == ext), None)
            if found:
                return scan_model_path(found)
        raise AIEcosystemError(f"No supported model files found inside {p}")

    ext = p.suffix.lower().lstrip(".")
    lower = p.stem.lower()
    if ext == "gguf":
        mm = next(
            (
                x
                for x in p.parent.iterdir()
                if x.is_file() and x != p and x.suffix.lower() == ".gguf" and "mmproj" in x.name.lower()
            ),
            None,
        )
        if "ocr" in lower:
            backend, caps, ctx, ngl = "llama_ocr2", ["ocr", "vision"], 8192, 16
        elif "embed" in lower or "nomic" in lower or "bge" in lower:
            backend, caps, ctx, ngl = "llama", ["embeddings"], 4096, 0
        elif "think" in lower or "r1" in lower:
            backend, caps, ctx, ngl = "llama", ["chat", "thinking"], 16384, -1
        else:
            backend, caps, ctx, ngl = "llama", ["chat"], 16384, -1
        if mm and "vision" not in caps:
            caps.append("vision")
        return {
            "kind": "gguf",
            "default_id": sanitize_model_id(p.stem),
            "backend": backend,
            "path": str(p),
            "mmproj_path": str(mm) if mm else None,
            "capabilities": caps,
            "recommended_ctx": ctx,
            "gpu_layers": ngl,
            "size_mib": p.stat().st_size / (1024 * 1024),
        }
    if ext == "onnx":
        cap = "segmentation" if ("sam" in lower or "seg" in lower) else "visual_features"
        return {
            "kind": "onnx",
            "default_id": sanitize_model_id(p.stem),
            "backend": "onnx",
            "path": str(p),
            "mmproj_path": None,
            "capabilities": [cap],
            "recommended_ctx": 0,
            "gpu_layers": 0,
            "size_mib": p.stat().st_size / (1024 * 1024),
        }
    if ext in ("safetensors", "ckpt", "pth"):
        if ext == "safetensors":
            insp = inspect_safetensors_lora(p)
            if insp.get("is_lora"):
                return {
                    "kind": "lora",
                    "default_id": p.stem,
                    "backend": "stable_diffusion",
                    "path": str(p),
                    "mmproj_path": None,
                    "capabilities": ["lora"],
                    "compatible_architectures": list(insp.get("compatible_architectures") or []),
                    "recommended_ctx": 0,
                    "gpu_layers": None,
                    "size_mib": p.stat().st_size / (1024 * 1024),
                }
        is_upscale = ext == "pth" or any(k in lower for k in ("esrgan", "ultrasharp", "upscale"))
        return {
            "kind": ext,
            "default_id": sanitize_model_id(p.stem),
            "backend": "stable_diffusion",
            "path": str(p),
            "mmproj_path": None,
            "capabilities": ["upscale" if is_upscale else "image_generation"],
            "recommended_ctx": 0,
            "gpu_layers": None,
            "size_mib": p.stat().st_size / (1024 * 1024),
        }
    raise AIEcosystemError(f"Unsupported model extension '.{ext}' for {p}")


class BrainConfigManager:
    """Read, toggle, persist, and live-reload config/config.json flags."""

    def __init__(self, home: Path, config_path: Path, reload_fn: Any = None) -> None:
        self.home = home
        self.config_path = config_path
        self._reload_fn = reload_fn

    def read(self) -> dict[str, Any]:
        if not self.config_path.is_file():
            return {}
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def write(self, data: dict[str, Any]) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.config_path)

    def get_flag(self, key: str) -> bool | None:
        cfg = self.read()
        if key.startswith("brain."):
            sub = key.split(".", 1)[1]
            return bool(cfg.get("brain", {}).get(sub, True))
        if key.startswith("api."):
            sub = key.split(".", 1)[1]
            return bool(cfg.get("api", {}).get(sub, True))
        if key.startswith("log."):
            sub = key.split(".", 1)[1]
            return bool(cfg.get("log", {}).get(sub, True))
        if key.startswith("storage."):
            sub = key.split(".", 1)[1]
            return bool(cfg.get("storage", {}).get(sub, False))
        if key.startswith("model:"):
            mid = key.split(":", 1)[1].strip()
            if mid in (cfg.get("disabled_models") or []):
                return False
            ov = (cfg.get("models") or {}).get(mid, {})
            return bool(ov.get("enabled", True))
        if key in ("single_model_mode", "always_load_when_idle", "disable_thinking", "concise_responses"):
            return bool(cfg.get(key, False))
        return None

    def set_flag(self, key: str, value: bool, reload_live: bool = False) -> dict[str, Any]:
        cfg = self.read()
        if key.startswith("brain."):
            sub = key.split(".", 1)[1]
            cfg.setdefault("brain", {})[sub] = bool(value)
        elif key.startswith("api."):
            sub = key.split(".", 1)[1]
            cfg.setdefault("api", {})[sub] = bool(value)
        elif key.startswith("log."):
            sub = key.split(".", 1)[1]
            cfg.setdefault("log", {})[sub] = bool(value)
        elif key.startswith("storage."):
            sub = key.split(".", 1)[1]
            cfg.setdefault("storage", {})[sub] = bool(value)
        elif key.startswith("model:"):
            mid = key.split(":", 1)[1].strip()
            disabled = list(cfg.get("disabled_models") or [])
            if value:
                disabled = [m for m in disabled if m != mid]
            elif mid not in disabled:
                disabled.append(mid)
            cfg["disabled_models"] = disabled
            if mid in (cfg.get("models") or {}):
                cfg["models"][mid]["enabled"] = bool(value)
        elif key in ("single_model_mode", "always_load_when_idle", "disable_thinking", "concise_responses"):
            cfg[key] = bool(value)
        else:
            raise AIEcosystemError(f"Unknown config key: {key}")
        self.write(cfg)
        if reload_live and self._reload_fn is not None:
            self._reload_fn()
        return cfg

    def enable(self, key: str, reload_live: bool = False) -> dict[str, Any]:
        return self.set_flag(key, True, reload_live=reload_live)

    def disable(self, key: str, reload_live: bool = False) -> dict[str, Any]:
        return self.set_flag(key, False, reload_live=reload_live)

    def reload(self) -> dict[str, Any]:
        if self._reload_fn is None:
            raise AIEcosystemError("No live transport attached to reload config")
        return self._reload_fn()


class ModelRegistry:
    """Dynamic zero-hardcode registry merging manifest.toml + config.json (built-in, --register, .xz)."""

    def __init__(self, home: Path, config_mgr: BrainConfigManager) -> None:
        self.home = home
        self.config_mgr = config_mgr

    def _find_aieco_bin(self) -> str:
        for candidate in (
            self.home / "target/release/aieco",
            self.home / "target/debug/aieco",
            Path("/opt/aiecosystem/target/release/aieco"),
        ):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        found = shutil.which("aieco")
        if found:
            return found
        raise AIEcosystemError("Could not locate 'aieco' CLI binary")

    def _run_aieco(self, args: list[str]) -> str:
        bin_path = self._find_aieco_bin()
        proc = subprocess.run(
            [bin_path, "--home", str(self.home), "--config", str(self.config_mgr.config_path), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AIEcosystemError(
                f"aieco {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return proc.stdout.strip()

    def list(self, include_disabled: bool = False) -> list[ModelInfo]:
        cfg = self.config_mgr.read()
        manifest_rel = cfg.get("manifest_path", "models/manifest.toml")
        mpath = Path(manifest_rel) if Path(manifest_rel).is_absolute() else (self.home / manifest_rel)
        manifest = _parse_manifest_toml(mpath)

        primary_id = cfg.get("primary_model") or (manifest.get("lifecycle") or {}).get("primary_model") or ""
        disabled_set = set(cfg.get("disabled_models") or [])
        enabled_only = set(cfg["enabled_models"]) if cfg.get("enabled_models") is not None else None
        overrides: dict[str, dict[str, Any]] = dict(cfg.get("models") or {})

        by_id: dict[str, ModelInfo] = {}
        for m in manifest.get("models") or []:
            mid = m.get("id")
            if not mid:
                continue
            by_id[mid] = ModelInfo(
                id=mid,
                backend=m.get("backend", "llama"),
                capabilities=list(m.get("capabilities") or []),
                purpose=m.get("purpose"),
                enabled=bool(m.get("enabled", True)),
                is_primary=(mid == primary_id),
                source="manifest",
                path=m.get("path", ""),
                mmproj_path=m.get("mmproj_path"),
                vae_path=m.get("vae_path"),
                size_mib=float(m.get("size_mib", 0.0)),
                architecture=m.get("architecture"),
                recommended_ctx=m.get("recommended_ctx"),
                gpu_layers=m.get("gpu_layers"),
                kv_in_ram=m.get("kv_in_ram"),
                kv_cache_type=m.get("kv_cache_type"),
                device=m.get("device"),
                estimated_vram_mib=m.get("estimated_vram_mib"),
                estimated_ram_mib=m.get("estimated_ram_mib"),
                provider=m.get("provider"),
                remote_model=m.get("remote_model"),
                base_url=m.get("base_url"),
            )

        for mid, ov in overrides.items():
            info = by_id.get(mid)
            if info is None:
                info = ModelInfo(id=mid, source="config_override")
                by_id[mid] = info
            else:
                info.source = "manifest+override"
            for field_name in (
                "backend",
                "architecture",
                "provider",
                "remote_model",
                "base_url",
                "purpose",
                "path",
                "mmproj_path",
                "vae_path",
                "recommended_ctx",
                "gpu_layers",
                "kv_in_ram",
                "kv_cache_type",
            ):
                if ov.get(field_name) is not None:
                    setattr(info, field_name, ov[field_name])
            if ov.get("capabilities") is not None:
                info.capabilities = list(ov["capabilities"])
            if ov.get("size_mib") is not None:
                info.size_mib = float(ov["size_mib"])
            if ov.get("enabled") is not None:
                info.enabled = bool(ov["enabled"])
            info.is_primary = mid == primary_id

        result: list[ModelInfo] = []
        for mid, info in by_id.items():
            if mid in disabled_set:
                info.enabled = False
            if enabled_only is not None and mid not in enabled_only:
                info.enabled = False
            if include_disabled or info.enabled:
                result.append(info)
        return result

    def get(self, model_id: ModelName) -> ModelInfo | None:
        return next((m for m in self.list(include_disabled=True) if m.id == model_id), None)

    def by_capability(self, capability: CapabilityName) -> list[ModelInfo]:
        return [m for m in self.list() if capability in m.capabilities]

    def suggest(self, prefix: str = "") -> list[str]:
        """Suggest built-in, manifest, imported, and registered model IDs."""
        return discover_catalog(self.home, self.config_mgr.config_path).models.suggest(prefix)

    def set_primary(self, model_id: ModelName) -> None:
        cfg = self.config_mgr.read()
        cfg["primary_model"] = model_id
        self.config_mgr.write(cfg)

    def set_params(
        self,
        model_id: str,
        *,
        enabled: bool | None = None,
        ctx: int | None = None,
        gpu_layers: int | None = None,
        kv_in_ram: bool | None = None,
        kv_cache_type: str | None = None,
        capabilities: list[str] | None = None,
        purpose: str | None = None,
        backend: str | None = None,
        architecture: str | None = None,
        reload_live: bool = False,
    ) -> dict[str, Any]:
        """Persist pin-point per-model hardware/load/capability parameters in config.json."""
        cfg = self.config_mgr.read()
        ov = cfg.setdefault("models", {}).setdefault(model_id, {})
        if enabled is not None:
            ov["enabled"] = bool(enabled)
            disabled = list(cfg.get("disabled_models") or [])
            if enabled:
                cfg["disabled_models"] = [m for m in disabled if m != model_id]
            elif model_id not in disabled:
                disabled.append(model_id)
                cfg["disabled_models"] = disabled
        if ctx is not None:
            ov["recommended_ctx"] = int(ctx)
        if gpu_layers is not None:
            ov["gpu_layers"] = int(gpu_layers)
        if kv_in_ram is not None:
            ov["kv_in_ram"] = bool(kv_in_ram)
        if kv_cache_type is not None:
            ov["kv_cache_type"] = kv_cache_type
        if capabilities is not None:
            ov["capabilities"] = list(capabilities)
        if purpose is not None:
            ov["purpose"] = purpose
        if backend is not None:
            ov["backend"] = backend
        if architecture is not None:
            ov["architecture"] = architecture
        self.config_mgr.write(cfg)
        if reload_live and self.config_mgr._reload_fn is not None:
            self.config_mgr._reload_fn()
        return ov

    def scan(self, path: str | Path) -> dict[str, Any]:
        return scan_model_path(path)

    def register_model(
        self,
        path: str | Path,
        *,
        model_id: str | None = None,
        purpose: str | None = None,
        backend: str | None = None,
        architecture: str | None = None,
        capabilities: list[str] | None = None,
        ctx: int | None = None,
        gpu_layers: int | None = None,
        kv_in_ram: bool | None = None,
        kv_cache_type: str | None = None,
        set_primary: bool = False,
    ) -> ModelInfo:
        """Non-interactive Python equivalent of `aieco --register <path>`."""
        scanned = scan_model_path(path)
        mid = sanitize_model_id(model_id or scanned["default_id"])
        if not mid:
            raise AIEcosystemError("Registered model_id cannot be empty")
        cfg = self.config_mgr.read()
        entry: dict[str, Any] = {
            "enabled": True,
            "backend": backend or scanned["backend"],
            "path": scanned["path"],
            "capabilities": list(capabilities or scanned["capabilities"]),
            "purpose": purpose or f"Registered {scanned['kind']} model ({mid})",
        }
        if scanned.get("mmproj_path"):
            entry["mmproj_path"] = scanned["mmproj_path"]
        if scanned.get("size_mib") is not None:
            entry["size_mib"] = scanned["size_mib"]
        if architecture is not None:
            entry["architecture"] = architecture
        eff_ctx = ctx if ctx is not None else scanned.get("recommended_ctx")
        if eff_ctx is not None:
            entry["recommended_ctx"] = eff_ctx
        eff_ngl = gpu_layers if gpu_layers is not None else scanned.get("gpu_layers")
        if eff_ngl is not None:
            entry["gpu_layers"] = eff_ngl
        if kv_in_ram is not None:
            entry["kv_in_ram"] = kv_in_ram
        if kv_cache_type is not None:
            entry["kv_cache_type"] = kv_cache_type

        cfg.setdefault("models", {})[mid] = entry
        cfg["disabled_models"] = [m for m in (cfg.get("disabled_models") or []) if m != mid]
        if set_primary:
            cfg["primary_model"] = mid
        self.config_mgr.write(cfg)
        info = self.get(mid)
        assert info is not None
        return info

    def import_lora(
        self,
        path: str | Path,
        *,
        lora_id: str | None = None,
        purpose: str | None = None,
        force: bool = False,
        reload_live: bool = True,
    ) -> dict[str, Any]:
        """Verify safetensors LoRA architecture against installed image models and import into shared pool."""
        src = Path(path).expanduser().resolve()
        scanned = scan_model_path(src)
        if scanned.get("kind") != "lora" and not force:
            raise AIEcosystemError(
                f"File '{src}' does not look like a LoRA adapter (detected kind={scanned.get('kind')}). Pass force=True to import anyway."
            )
        arches = list(scanned.get("compatible_architectures") or [])
        args = ["import-lora", str(src)]
        if lora_id:
            args.extend(["--id", lora_id])
        if purpose:
            args.extend(["--purpose", purpose])
        if force:
            args.append("--force")
        out = self._run_aieco(args)
        if reload_live and self.config_mgr._reload_fn is not None:
            try:
                self.config_mgr._reload_fn()
            except Exception:
                pass
        try:
            return json.loads(out)
        except Exception:
            return {
                "id": lora_id or src.stem,
                "compatible_architectures": arches,
                "shared": True,
                "raw": out,
            }

    def export_xz(
        self,
        model_id: str,
        output: str | Path | None = None,
        *,
        set_primary: bool = False,
    ) -> Path:
        out_path = Path(output) if output is not None else Path(f"{model_id}.aieco.tar.xz")
        args = ["export-model", model_id, "--output", str(out_path)]
        if set_primary:
            args.append("--set-primary")
        self._run_aieco(args)
        return out_path

    def import_xz(
        self,
        bundle_xz: str | Path,
        *,
        model_id: str | None = None,
        primary: bool = False,
    ) -> str:
        args = ["import-model", str(bundle_xz)]
        if model_id:
            args.extend(["--id", model_id])
        if primary:
            args.append("--primary")
        return self._run_aieco(args)

    def external_presets(self) -> dict[str, dict[str, str]]:
        """Return built-in external provider presets (NVIDIA NIM, OpenRouter, Anthropic, Google, ...)."""
        return {k: dict(v) for k, v in EXTERNAL_PROVIDER_PRESETS.items()}

    def register_external(
        self,
        provider: ProviderName,
        remote_model: str,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        base_url: str | None = None,
        protocol: str | None = None,
        headers: dict[str, str] | None = None,
        purpose: str | None = None,
        capabilities: list[str] | None = None,
        recommended_ctx: int | None = None,
        set_primary: bool = False,
        reload_live: bool = False,
    ) -> ModelInfo:
        """Register ANY preset or custom external provider model as a Brain component (keys saved to 0600 secrets.json)."""
        cfg = self.config_mgr.read()
        prov, kind, preset = _resolve_provider_meta(
            provider, base_url=base_url, protocol=protocol, cfg=cfg
        )
        remote = remote_model.strip()
        if not remote:
            raise AIEcosystemError("remote_model cannot be empty")
        mid = sanitize_model_id(model_id or f"{prov}_{remote}")
        if not mid:
            raise AIEcosystemError("Registered model_id cannot be empty")

        secrets_rel = cfg.get("secrets_file", "config/secrets.json")
        secrets_path = (
            Path(secrets_rel) if Path(secrets_rel).is_absolute() else (self.home / secrets_rel)
        )
        ref_key = f"provider:{prov}"
        if api_key is not None and api_key.strip():
            secrets_path.parent.mkdir(parents=True, exist_ok=True)
            data = (
                json.loads(secrets_path.read_text(encoding="utf-8"))
                if secrets_path.is_file()
                else {"secrets": {}}
            )
            data.setdefault("secrets", {})[ref_key] = api_key.strip()
            tmp = secrets_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            os.chmod(tmp, 0o600)
            tmp.replace(secrets_path)
            os.chmod(secrets_path, 0o600)

        ext_providers = cfg.setdefault("external_providers", {})
        if prov not in ext_providers:
            ext_entry: dict[str, Any] = {
                "kind": kind,
                "api_key_env": api_key_env or preset["env_var"],
                "secret_ref": ref_key,
            }
            if base_url and base_url.strip():
                ext_entry["base_url"] = base_url.strip()
            if headers:
                ext_entry["headers"] = dict(headers)
            ext_providers[prov] = ext_entry

        caps = list(capabilities) if capabilities else (
            ["embeddings"] if "embed" in remote.lower() else ["chat"]
        )
        entry: dict[str, Any] = {
            "enabled": True,
            "backend": "external",
            "provider": prov,
            "remote_model": remote,
            "api_key_env": api_key_env or preset["env_var"],
            "secret_ref": ref_key,
            "path": f"external://{prov}/{remote}",
            "tier": "external",
            "capabilities": caps,
            "purpose": purpose or f"{preset['display_name']} external model ({remote})",
            "recommended_ctx": int(recommended_ctx) if recommended_ctx is not None else 32768,
        }
        if base_url and base_url.strip():
            entry["base_url"] = base_url.strip()

        cfg.setdefault("models", {})[mid] = entry
        cfg["disabled_models"] = [m for m in (cfg.get("disabled_models") or []) if m != mid]
        if set_primary:
            cfg["primary_model"] = mid
        self.config_mgr.write(cfg)
        if reload_live and self.config_mgr._reload_fn is not None:
            self.config_mgr._reload_fn()
        info = self.get(mid)
        assert info is not None
        return info

    def list_external(self, include_disabled: bool = False) -> list[ModelInfo]:
        return [m for m in self.list(include_disabled=include_disabled) if m.backend == "external"]

    def remove_external(self, model_id: str, reload_live: bool = False) -> None:
        cfg = self.config_mgr.read()
        models = cfg.get("models") or {}
        if model_id not in models:
            raise AIEcosystemError(f"External model '{model_id}' not found in config")
        del models[model_id]
        if cfg.get("primary_model") == model_id:
            cfg.pop("primary_model", None)
        cfg["disabled_models"] = [m for m in (cfg.get("disabled_models") or []) if m != model_id]
        self.config_mgr.write(cfg)
        if reload_live and self.config_mgr._reload_fn is not None:
            self.config_mgr._reload_fn()


class SoulManager:
    """Manage the persistent SOUL.md persona, self-state, and episodic memories."""

    def __init__(
        self,
        *,
        get_fn: Any,
        set_fn: Any,
        remember_fn: Any,
        clear_fn: Any,
    ) -> None:
        self._get_fn = get_fn
        self._set_fn = set_fn
        self._remember_fn = remember_fn
        self._clear_fn = clear_fn

    def get(self) -> SoulSnapshot:
        """Fetch live Soul persona, hardware/brain self-state, and episodic memories."""
        return SoulSnapshot.from_dict(self._get_fn())

    def read(self) -> str:
        """Return the active SOUL.md markdown text."""
        return self.get().soul_md

    def write(self, soul_md: str) -> SoulSnapshot:
        """Update SOUL.md markdown on disk and return the refreshed SoulSnapshot."""
        if not isinstance(soul_md, str) or not soul_md.strip():
            raise AIEcosystemError("soul_md must be a non-empty markdown string")
        return SoulSnapshot.from_dict(self._set_fn(soul_md))

    def remember(
        self,
        note: str,
        *,
        kind: SoulKindName = "reflection",
        model: ModelName | None = None,
    ) -> list[SoulMemoryEntry]:
        """Store an episodic note (preference, reflection, or fact) and return updated entries."""
        clean = note.strip()
        if not clean:
            raise AIEcosystemError("note cannot be empty")
        data = self._remember_fn(clean, kind, model)
        return [SoulMemoryEntry.from_dict(e) for e in (data.get("memories") or [])]

    def memories(self) -> list[SoulMemoryEntry]:
        """List stored episodic memories."""
        return self.get().memories

    def forget_all(self) -> None:
        """Clear all stored episodic memories while preserving SOUL.md."""
        self._clear_fn()


_VALID_LOG_LEVELS: dict[str | int, str] = {
    1: "error",
    "1": "error",
    "l1": "error",
    "err": "error",
    "error": "error",
    2: "warn",
    "2": "warn",
    "l2": "warn",
    "warn": "warn",
    "warning": "warn",
    3: "info",
    "3": "info",
    "l3": "info",
    "info": "info",
    4: "debug",
    "4": "debug",
    "l4": "debug",
    "debug": "debug",
    5: "trace",
    "5": "trace",
    "l5": "trace",
    "trace": "trace",
}


def normalize_log_level(level: int | str) -> str:
    key: int | str = level.strip().lower() if isinstance(level, str) else level
    if key in _VALID_LOG_LEVELS and not isinstance(key, bool):
        return _VALID_LOG_LEVELS[key]
    raise AIEcosystemError(
        f"Invalid log level {level!r}; expected 1..5 or error|warn|info|debug|trace"
    )


class LogManager:
    """Manage 5-level runtime logging (error..trace) and readable flow log inspection."""

    def __init__(
        self,
        *,
        get_fn: Any,
        config_fn: Any,
        clear_fn: Any,
    ) -> None:
        self._get_fn = get_fn
        self._config_fn = config_fn
        self._clear_fn = clear_fn

    def get(self, lines: int = 100) -> LogSnapshot:
        """Fetch log config, loaded state, 5-level catalog, and latest readable lines."""
        return LogSnapshot.from_dict(self._get_fn(int(lines)))

    def tail(self, lines: int = 50) -> list[str]:
        """Return recent timestamped log lines."""
        return self.get(lines=lines).lines

    def set_level(self, level: int | LogLevelName, *, persist: bool = True) -> LogSnapshot:
        """Set log level (1..5 or error|warn|info|debug|trace) cleanly."""
        norm = normalize_log_level(level)
        return LogSnapshot.from_dict(self._config_fn({"level": norm, "persist": bool(persist)}))

    def enable(
        self,
        *,
        level: int | LogLevelName | None = None,
        console: bool | None = None,
        persist: bool = True,
    ) -> LogSnapshot:
        """Enable and load the runtime log subsystem."""
        payload: dict[str, Any] = {"enabled": True, "persist": bool(persist)}
        if level is not None:
            payload["level"] = normalize_log_level(level)
        if console is not None:
            payload["console"] = bool(console)
        return LogSnapshot.from_dict(self._config_fn(payload))

    def disable(self, *, persist: bool = True) -> LogSnapshot:
        """Disable and unload the runtime log subsystem."""
        return LogSnapshot.from_dict(self._config_fn({"enabled": False, "persist": bool(persist)}))

    def clear(self) -> None:
        """Clear persisted log files."""
        self._clear_fn()
