"""Hermes model-provider plugin for AIEcosystem FullBrain (zero-HTTP Unix IPC)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from .client import FullBrainClient, list_local_brain_models, normalize_fullbrain_model, resolve_aieco_home

_DEFAULT_BRAIN_BIN = "/home/master/Projects/AIEcosystem/target/release/aieco-brain"


def _default_process_command() -> str:
    env_bin = os.environ.get("AIECO_BRAIN_BIN", "").strip() or os.environ.get("FULLBRAIN_BIN", "").strip()
    if env_bin:
        return env_bin
    home = resolve_aieco_home()
    for candidate in (
        home / "target/release/aieco-brain",
        home / "target/debug/aieco-brain",
        Path("/opt/aiecosystem/target/release/aieco-brain"),
        Path(_DEFAULT_BRAIN_BIN),
    ):
        if candidate.is_file():
            return str(candidate)
    return "aieco-brain"


class FullBrainProfile(ProviderProfile):
    """Routes Hermes directly to the AIEcosystem Brain over ``data/brain.sock``."""

    def create_client(self, **client_kwargs: Any) -> FullBrainClient:
        allowed = {"api_key", "base_url", "command", "args", "timeout"}
        return FullBrainClient(**{k: v for k, v in client_kwargs.items() if k in allowed})

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        try:
            return list_local_brain_models()
        except Exception:
            return list(self.static_models)

    def normalize_model_id(self, model: str, *, api_key: str = "") -> str | None:
        raw = str(model or "").strip()
        normalized = normalize_fullbrain_model(raw)
        return normalized if normalized != raw else None

    def resolve_aux_model(self, *, vision: bool = False) -> str:
        try:
            models = list_local_brain_models()
            if models:
                return models[0]
        except Exception:
            pass
        return self.default_aux_model

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(reasoning_config, dict):
            return {}, {}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        if reasoning_config.get("enabled") is False or effort == "none":
            return {"disable_thinking": True}, {}
        if reasoning_config.get("enabled") is True:
            return {"disable_thinking": False}, {}
        return {}, {}

    def missing_command_hint(self) -> str:
        return (
            "Build AIEcosystem binaries cleanly (`cargo build --release --offline`) "
            "or set AIECO_BRAIN_BIN to your `aieco-brain` binary path."
        )


fullbrain = FullBrainProfile(
    name="fullbrain",
    aliases=("full-brain", "full_brain", "aieco-brain", "aiecosystem"),
    display_name="FullBrain (AIEcosystem Local Brain)",
    description=(
        "Local AIEcosystem FullBrain over direct Unix socket IPC "
        "(no HTTP API — unified Soul, vision, OCR, FLUX, ESRGAN, ONNX & embeddings)"
    ),
    base_url="unix://aieco-brain",
    auth_type="external_process",
    api_mode="chat_completions",
    process_command=_default_process_command(),
    process_command_env_vars=("AIECO_BRAIN_BIN", "FULLBRAIN_BIN"),
    supports_streaming=False,
    supports_health_check=False,
    supports_vision=True,
    strict_client=True,
    static_models=("qwen3_vl_4b_primary", "qwen3_vl_8b_thinking", "qwen3_14b_heavy", "primary"),
    fallback_models=("qwen3_vl_4b_primary", "qwen3_vl_8b_thinking", "qwen3_14b_heavy"),
    default_aux_model="qwen3_vl_4b_primary",
    catalog_aliases=True,
    picker_after="nous",
)

register_provider(fullbrain)

__all__ = ["FullBrainProfile", "fullbrain"]
