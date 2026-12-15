"""Pin-point per-model handles and multi-model composition (ModelSet)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .types import (
    AIEcosystemError,
    ChatResult,
    EmbeddingResult,
    ImageInput,
    ImageResult,
    ModelInfo,
    UpscaleResult,
)


class ModelHandle:
    """Universal handle for ANY built-in, --register'ed, or .xz-imported model."""

    def __init__(self, backend: Any, model_id: str, **default_params: Any) -> None:
        self._backend = backend
        self.model_id = model_id
        self.defaults: dict[str, Any] = dict(default_params)

    def with_params(self, **params: Any) -> ModelHandle:
        merged = {**self.defaults, **params}
        return self.__class__(self._backend, self.model_id, **merged)

    def info(self) -> ModelInfo | None:
        return self._backend.models.get(self.model_id)

    def enable(self, reload_live: bool = True) -> None:
        self._backend.config.enable(f"model:{self.model_id}", reload_live=reload_live)

    def disable(self, reload_live: bool = True) -> None:
        self._backend.config.disable(f"model:{self.model_id}", reload_live=reload_live)

    def configure(
        self,
        *,
        enabled: bool | None = None,
        ctx: int | None = None,
        gpu_layers: int | None = None,
        kv_in_ram: bool | None = None,
        kv_cache_type: str | None = None,
        capabilities: list[str] | None = None,
        purpose: str | None = None,
        reload_live: bool = False,
    ) -> dict[str, Any]:
        return self._backend.models.set_params(
            self.model_id,
            enabled=enabled,
            ctx=ctx,
            gpu_layers=gpu_layers,
            kv_in_ram=kv_in_ram,
            kv_cache_type=kv_cache_type,
            capabilities=capabilities,
            purpose=purpose,
            reload_live=reload_live,
        )

    def export_xz(self, output: str | Path | None = None, *, set_primary: bool = False) -> Path:
        return self._backend.models.export_xz(self.model_id, output, set_primary=set_primary)

    def run(self, input_data: Any, **params: Any) -> Any:
        info = self.info()
        caps = set(info.capabilities) if info else set()
        merged = {**self.defaults, **params}
        if "embeddings" in caps:
            return self._backend.embed(input_data, model=self.model_id)
        if "image_generation" in caps:
            return self._backend.generate_image(str(input_data), model=self.model_id, **merged)
        if "upscale" in caps or "image_upscale" in caps:
            return self._backend.upscale(input_data, model=self.model_id, **merged)
        if "segmentation" in caps:
            return self._backend.segment(input_data, model=self.model_id, **merged)
        if "visual_features" in caps:
            return self._backend.features(input_data, model=self.model_id)
        if "ocr" in caps and "chat" not in caps:
            return self._backend.ocr(input_data, model=self.model_id, **merged)
        return self._backend.chat(input_data, model=self.model_id, **merged)


class ChatModel(ModelHandle):
    """Chat / reasoning / vision model handle with pin-point sampling and Brain scoping controls."""

    def __init__(self, backend: Any, model_id: str | None = None, **default_params: Any) -> None:
        resolved = model_id or "primary"
        super().__init__(backend, resolved, **default_params)

    def ask(self, prompt: str, **params: Any) -> ChatResult:
        merged = {**self.defaults, **params}
        return self._backend.chat(prompt, model=self.model_id, **merged)

    def chat(self, messages: list[dict[str, Any]], **params: Any) -> ChatResult:
        merged = {**self.defaults, **params}
        return self._backend.chat(messages, model=self.model_id, **merged)


class OcrModel(ModelHandle):
    def __init__(self, backend: Any, model_id: str = "unlimited_ocr_2", **default_params: Any) -> None:
        super().__init__(backend, model_id, **default_params)

    def read(
        self,
        image: ImageInput,
        prompt: str = "Extract all text accurately as markdown.",
        **params: Any,
    ) -> ChatResult:
        merged = {**self.defaults, **params}
        return self._backend.ocr(image, prompt=prompt, model=self.model_id, **merged)


class EmbeddingModel(ModelHandle):
    def __init__(self, backend: Any, model_id: str = "nomic_embed", **default_params: Any) -> None:
        super().__init__(backend, model_id, **default_params)

    def embed(self, inputs: str | list[str]) -> EmbeddingResult:
        return self._backend.embed(inputs, model=self.model_id)


class ImageGenModel(ModelHandle):
    def __init__(self, backend: Any, model_id: str = "flux_3_klein", **default_params: Any) -> None:
        super().__init__(backend, model_id, **default_params)

    def generate(self, prompt: str, **params: Any) -> ImageResult:
        merged = {**self.defaults, **params}
        return self._backend.generate_image(prompt, model=self.model_id, **merged)

    def edit(
        self,
        image: ImageInput | list[ImageInput] | tuple[ImageInput, ...],
        prompt: str,
        **params: Any,
    ) -> ImageResult:
        """Reference-guided image-to-image editing with one or more reference images."""
        return self.generate(prompt, ref_images=image, **params)


class UpscaleModel(ModelHandle):
    def __init__(self, backend: Any, model_id: str = "ultrasharp_upscale", **default_params: Any) -> None:
        super().__init__(backend, model_id, **default_params)

    def upscale(self, image: ImageInput, **params: Any) -> UpscaleResult:
        merged = {**self.defaults, **params}
        return self._backend.upscale(image, model=self.model_id, **merged)


class OnnxModel(ModelHandle):
    def __init__(self, backend: Any, model_id: str = "cpsam_segmentation", **default_params: Any) -> None:
        super().__init__(backend, model_id, **default_params)

    def segment(
        self,
        image: ImageInput,
        point: tuple[float, float] | list[float] | None = None,
    ) -> dict[str, Any]:
        return self._backend.segment(image, point=point, model=self.model_id)

    def features(self, image: ImageInput) -> dict[str, Any]:
        return self._backend.features(image, model=self.model_id)


class ModelSet:
    """Compose and control many models together (ask_all, pipeline, or scoped coupled brain)."""

    def __init__(self, backend: Any, model_ids: Iterable[str] | None = None) -> None:
        self._backend = backend
        if model_ids is None:
            self.model_ids = [m.id for m in backend.models.list()]
        else:
            self.model_ids = list(model_ids)
        self.handles: dict[str, ModelHandle] = {
            mid: backend.model(mid) for mid in self.model_ids
        }

    def __getitem__(self, model_id: str) -> ModelHandle:
        if model_id not in self.handles:
            raise KeyError(f"Model '{model_id}' is not in this ModelSet ({self.model_ids})")
        return self.handles[model_id]

    def __iter__(self):
        return iter(self.handles.values())

    def __len__(self) -> int:
        return len(self.handles)

    def get(self, model_id: str) -> ModelHandle | None:
        return self.handles.get(model_id)

    def by_capability(self, capability: str) -> list[ModelHandle]:
        matched: list[ModelHandle] = []
        for mid, handle in self.handles.items():
            info = self._backend.models.get(mid)
            if info and capability in info.capabilities:
                matched.append(handle)
        return matched

    def ask_all(self, prompt: str, **params: Any) -> dict[str, ChatResult]:
        """Run the same prompt independently across all chat-capable models in this set."""
        results: dict[str, ChatResult] = {}
        for mid in self.model_ids:
            info = self._backend.models.get(mid)
            if info and "chat" not in info.capabilities and "ocr" not in info.capabilities:
                continue
            results[mid] = self._backend.chat(prompt, model=mid, **params)
        return results

    def chat_coupled(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        primary: str | None = None,
        max_hops: int = 4,
        **params: Any,
    ) -> ChatResult:
        """Run a primary model with autonomous Brain calling scoped strictly to this ModelSet."""
        if not self.model_ids:
            raise AIEcosystemError("ModelSet is empty")
        leader = primary or self.model_ids[0]
        peers = [mid for mid in self.model_ids if mid != leader]
        return self._backend.chat(
            prompt,
            model=leader,
            internal_brain=True,
            allowed_models=peers,
            max_hops=max_hops,
            **params,
        )

    def pipeline(self, steps: list[dict[str, Any]], initial_input: Any = None) -> list[Any]:
        """Execute a deterministic multi-model chain; step dicts use {'model': ..., 'prompt': ...}."""
        outputs: list[Any] = []
        prev: Any = initial_input
        for step in steps:
            mid = step["model"]
            handle = self.handles.get(mid) or self._backend.model(mid)
            info = handle.info()
            caps = set(info.capabilities) if info else set()
            params = {k: v for k, v in step.items() if k not in ("model", "input", "prompt")}
            is_image_prev = isinstance(prev, (ImageResult, UpscaleResult))
            is_ocr_only = "ocr" in caps and "chat" not in caps

            if is_image_prev and is_ocr_only and "input" not in step:
                raw_input = prev
                if "prompt" in step:
                    params["prompt"] = step["prompt"]
            elif is_image_prev and "chat" in caps and "input" not in step:
                raw_input = step.get("prompt", "Describe this image.")
                params.setdefault("images", [prev])
            elif is_image_prev and "image_generation" in caps and "input" not in step:
                raw_input = step.get("prompt", "")
                params.setdefault("ref_images", [prev])
            else:
                raw_input = step.get("prompt", step.get("input", prev))
                if isinstance(raw_input, str) and "{prev}" in raw_input:
                    raw_input = raw_input.replace("{prev}", str(prev if prev is not None else ""))

            res = handle.run(raw_input, **params)
            outputs.append(res)
            prev = res.text if isinstance(res, ChatResult) else res
        return outputs
