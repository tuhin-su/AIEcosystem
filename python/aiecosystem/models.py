"""Pin-point per-model handles and multi-model composition (ModelSet)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .catalog import CapabilityName, LoraSpec, ModelName, SchedulerName

from .types import (
    AIEcosystemError,
    ChatResult,
    EmbeddingResult,
    FeaturesResult,
    ImageInput,
    ImageResult,
    ModelInfo,
    SegmentResult,
    UpscaleResult,
)


def _resolve_backend(backend: Any) -> Any:
    if backend is None:
        from .brain import Brain

        return Brain(auto_start=True)
    if isinstance(backend, str):
        kind = backend.strip().lower()
        if kind in ("", "aiecosystem", "brain", "local"):
            from .brain import Brain

            return Brain(auto_start=True)
        if kind in ("api", "http", "apiclient"):
            from .api_client import APIClient

            return APIClient()
        raise AIEcosystemError(
            f"Unsupported backend '{backend}'. Pass a Brain/APIClient instance or 'aiecosystem' / 'api'."
        )
    return backend


def _resolve_default_model_id(
    backend: Any, model_id: str | None, capability: str | None = None
) -> str:
    cleaned = (model_id or "").strip()
    if cleaned and cleaned != "default":
        return cleaned
    if capability == "chat":
        return "primary"
    if capability and hasattr(backend, "models"):
        try:
            matches = backend.models.by_capability(capability)
            if matches:
                primary = next((m for m in matches if getattr(m, "is_primary", False)), None)
                return (primary or matches[0]).id
        except Exception:
            pass
    return ""


class ModelHandle:
    """Universal handle for ANY built-in, --register'ed, or .xz-imported model."""

    def __init__(self, backend: Any = None, model_id: ModelName | None = None, **default_params: Any) -> None:
        self._backend = _resolve_backend(backend)
        self.model_id = (model_id or "").strip()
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
        if "text_encoder" in caps and len(caps) == 1:
            raise AIEcosystemError(
                f"'{self.model_id}' is a companion text encoder bound to image generation models; invoke ImageGenModel instead."
            )
        if "embeddings" in caps:
            return self._backend.embed(input_data, model=self.model_id, **merged)
        if "image_generation" in caps:
            return self._backend.generate_image(str(input_data), model=self.model_id, **merged)
        if "upscale" in caps or "image_upscale" in caps:
            return self._backend.upscale(input_data, model=self.model_id, **merged)
        if "segmentation" in caps:
            return self._backend.segment(input_data, model=self.model_id, **merged)
        if "visual_features" in caps:
            return self._backend.features(input_data, model=self.model_id, **merged)
        if "ocr" in caps and "chat" not in caps:
            return self._backend.ocr(input_data, model=self.model_id, **merged)
        if isinstance(input_data, (ImageResult, UpscaleResult, SegmentResult)) and "images" not in merged:
            merged["images"] = [input_data]
            return self._backend.chat("Analyze or describe this image.", model=self.model_id, **merged)
        return self._backend.chat(input_data, model=self.model_id, **merged)


class ChatModel(ModelHandle):
    """Chat / reasoning / vision model handle with pin-point sampling and Brain scoping controls."""

    def __init__(self, backend: Any = None, model_id: ModelName | None = None, **default_params: Any) -> None:
        resolved_backend = _resolve_backend(backend)
        resolved = _resolve_default_model_id(resolved_backend, model_id, "chat")
        super().__init__(resolved_backend, resolved, **default_params)

    def ask(self, prompt: str, **params: Any) -> ChatResult:
        merged = {**self.defaults, **params}
        return self._backend.chat(prompt, model=self.model_id or None, **merged)

    def ask_json(
        self,
        prompt: str,
        schema: dict[str, Any] | None = None,
        **params: Any,
    ) -> ChatResult:
        """Requests structured JSON output (via json_object or json_schema response_format)."""
        fmt: dict[str, Any] = (
            {"type": "json_schema", "json_schema": schema}
            if schema is not None
            else {"type": "json_object"}
        )
        return self.ask(prompt, response_format=fmt, **params)

    def chat(self, messages: list[dict[str, Any]], **params: Any) -> ChatResult:
        merged = {**self.defaults, **params}
        return self._backend.chat(messages, model=self.model_id or None, **merged)


class OcrModel(ModelHandle):
    def __init__(self, backend: Any = None, model_id: ModelName | None = None, **default_params: Any) -> None:
        resolved_backend = _resolve_backend(backend)
        resolved = _resolve_default_model_id(resolved_backend, model_id, "ocr")
        super().__init__(resolved_backend, resolved, **default_params)

    def read(
        self,
        image: ImageInput | list[ImageInput] | tuple[ImageInput, ...],
        prompt: str | None = "Extract all text accurately as markdown.",
        **params: Any,
    ) -> ChatResult:
        merged = {**self.defaults, **params}
        return self._backend.ocr(image, prompt=prompt, model=self.model_id or None, **merged)


class EmbeddingModel(ModelHandle):
    def __init__(self, backend: Any = None, model_id: ModelName | None = None, **default_params: Any) -> None:
        resolved_backend = _resolve_backend(backend)
        resolved = _resolve_default_model_id(resolved_backend, model_id, "embeddings")
        super().__init__(resolved_backend, resolved, **default_params)

    def embed(self, inputs: str | list[str], **params: Any) -> EmbeddingResult:
        merged = {**self.defaults, **params}
        return self._backend.embed(inputs, model=self.model_id or None, **merged)

    def embed_query(self, query: str, **params: Any) -> EmbeddingResult:
        return self.embed(query, task_type="search_query", **params)

    def embed_documents(self, docs: list[str], **params: Any) -> EmbeddingResult:
        return self.embed(docs, task_type="search_document", **params)


class ImageGenModel(ModelHandle):
    def __init__(self, backend: Any = None, model_id: ModelName | None = None, **default_params: Any) -> None:
        resolved_backend = _resolve_backend(backend)
        resolved = _resolve_default_model_id(resolved_backend, model_id, "image_generation")
        super().__init__(resolved_backend, resolved, **default_params)

    def loras(self, *, compatible_only: bool = True) -> list[dict[str, Any]]:
        """List optional LoRA adapters usable with this image model (including shared LoRAs)."""
        return self._backend.loras(model_id=self.model_id or None, compatible_only=compatible_only)

    def suggest_loras(self, prefix: str = "") -> list[str]:
        """Suggest ONLY installed/usable LoRA names compatible with this image model."""
        if hasattr(self._backend, "suggest"):
            return self._backend.suggest("loras", prefix, model=self.model_id or None).get("loras", [])
        return [row["name"] for row in self.loras() if not prefix or prefix.lower() in row["name"].lower()]

    def with_params(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        enhance_prompt: bool | None = None,
        ref_images: ImageInput | list[ImageInput] | tuple[ImageInput, ...] | None = None,
        init_image: ImageInput | None = None,
        strength: float | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        guidance: float | None = None,
        sampling_method: str | None = None,
        scheduler: SchedulerName | None = None,
        vae_tiling: bool | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        mask_image: ImageInput | None = None,
        control_image: ImageInput | None = None,
        control_strength: float | None = None,
        control_type: str | None = None,
        loras: LoraSpec | None = None,
        **extra_params: Any,
    ) -> ImageGenModel:
        """Return a new handle with default generation/LoRA parameters pinned."""
        explicit = {
            k: v
            for k, v in {
                "width": width,
                "height": height,
                "enhance_prompt": enhance_prompt,
                "ref_images": ref_images,
                "init_image": init_image,
                "strength": strength,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "guidance": guidance,
                "sampling_method": sampling_method,
                "scheduler": scheduler,
                "vae_tiling": vae_tiling,
                "seed": seed,
                "negative_prompt": negative_prompt,
                "mask_image": mask_image,
                "control_image": control_image,
                "control_strength": control_strength,
                "control_type": control_type,
                "loras": loras,
            }.items()
            if v is not None
        }
        return super().with_params(**explicit, **extra_params)  # type: ignore[return-value]

    def generate(
        self,
        prompt: str,
        *,
        width: int | None = None,
        height: int | None = None,
        enhance_prompt: bool | None = None,
        ref_images: ImageInput | list[ImageInput] | tuple[ImageInput, ...] | None = None,
        init_image: ImageInput | None = None,
        strength: float | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        guidance: float | None = None,
        sampling_method: str | None = None,
        scheduler: SchedulerName | None = None,
        vae_tiling: bool | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        mask_image: ImageInput | None = None,
        control_image: ImageInput | None = None,
        control_strength: float | None = None,
        control_type: str | None = None,
        loras: LoraSpec | None = None,
        **extra_params: Any,
    ) -> ImageResult:
        """Generate an image; pass loras=[LoRAs.LIGHTNING_4STEPS] or loras={LoRAs.SKIN: 0.7} to load LoRAs on demand."""
        merged = dict(self.defaults)
        for k, v in (
            ("width", width),
            ("height", height),
            ("enhance_prompt", enhance_prompt),
            ("ref_images", ref_images),
            ("init_image", init_image),
            ("strength", strength),
            ("steps", steps),
            ("cfg_scale", cfg_scale),
            ("guidance", guidance),
            ("sampling_method", sampling_method),
            ("scheduler", scheduler),
            ("vae_tiling", vae_tiling),
            ("seed", seed),
            ("negative_prompt", negative_prompt),
            ("mask_image", mask_image),
            ("control_image", control_image),
            ("control_strength", control_strength),
            ("control_type", control_type),
            ("loras", loras),
        ):
            if v is not None:
                merged[k] = v
        merged.update(extra_params)
        return self._backend.generate_image(prompt, model=self.model_id or None, **merged)

    def edit(
        self,
        image: ImageInput | list[ImageInput] | tuple[ImageInput, ...],
        prompt: str,
        *,
        width: int | None = None,
        height: int | None = None,
        enhance_prompt: bool | None = None,
        strength: float | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        guidance: float | None = None,
        sampling_method: str | None = None,
        scheduler: SchedulerName | None = None,
        vae_tiling: bool | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        loras: LoraSpec | None = None,
        **extra_params: Any,
    ) -> ImageResult:
        """Reference-guided image-to-image editing with one or more reference images."""
        return self.generate(
            prompt,
            width=width,
            height=height,
            enhance_prompt=enhance_prompt,
            ref_images=image,
            strength=strength,
            steps=steps,
            cfg_scale=cfg_scale,
            guidance=guidance,
            sampling_method=sampling_method,
            scheduler=scheduler,
            vae_tiling=vae_tiling,
            seed=seed,
            negative_prompt=negative_prompt,
            loras=loras,
            **extra_params,
        )

    def inpaint(
        self,
        image: ImageInput,
        mask_image: ImageInput,
        prompt: str,
        *,
        strength: float = 0.85,
        width: int | None = None,
        height: int | None = None,
        enhance_prompt: bool | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        guidance: float | None = None,
        sampling_method: str | None = None,
        scheduler: SchedulerName | None = None,
        vae_tiling: bool | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        loras: LoraSpec | None = None,
        **extra_params: Any,
    ) -> ImageResult:
        """Masked image-to-image inpainting using init_image + mask_image (accepts SegmentResult directly)."""
        return self.generate(
            prompt,
            width=width,
            height=height,
            enhance_prompt=enhance_prompt,
            init_image=image,
            mask_image=mask_image,
            strength=strength,
            steps=steps,
            cfg_scale=cfg_scale,
            guidance=guidance,
            sampling_method=sampling_method,
            scheduler=scheduler,
            vae_tiling=vae_tiling,
            seed=seed,
            negative_prompt=negative_prompt,
            loras=loras,
            **extra_params,
        )

    def control(
        self,
        control_image: ImageInput,
        prompt: str,
        *,
        control_strength: float = 0.9,
        control_type: str | None = None,
        width: int | None = None,
        height: int | None = None,
        enhance_prompt: bool | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        guidance: float | None = None,
        sampling_method: str | None = None,
        scheduler: SchedulerName | None = None,
        vae_tiling: bool | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        loras: LoraSpec | None = None,
        **extra_params: Any,
    ) -> ImageResult:
        """Conditioned generation using a control guide image (or SegmentResult mask)."""
        return self.generate(
            prompt,
            width=width,
            height=height,
            enhance_prompt=enhance_prompt,
            control_image=control_image,
            control_strength=control_strength,
            control_type=control_type,
            steps=steps,
            cfg_scale=cfg_scale,
            guidance=guidance,
            sampling_method=sampling_method,
            scheduler=scheduler,
            vae_tiling=vae_tiling,
            seed=seed,
            negative_prompt=negative_prompt,
            loras=loras,
            **extra_params,
        )


class UpscaleModel(ModelHandle):
    def __init__(self, backend: Any = None, model_id: ModelName | None = None, **default_params: Any) -> None:
        resolved_backend = _resolve_backend(backend)
        resolved = _resolve_default_model_id(resolved_backend, model_id, "upscale")
        super().__init__(resolved_backend, resolved, **default_params)

    def upscale(self, image: ImageInput, **params: Any) -> UpscaleResult:
        merged = {**self.defaults, **params}
        return self._backend.upscale(image, model=self.model_id or None, **merged)


class OnnxModel(ModelHandle):
    def __init__(self, backend: Any = None, model_id: ModelName | None = None, **default_params: Any) -> None:
        resolved_backend = _resolve_backend(backend)
        # Keep model_id empty when omitted so .segment() and .features() each auto-select their own default model.
        resolved = (model_id or "").strip()
        if resolved == "default":
            resolved = ""
        super().__init__(resolved_backend, resolved, **default_params)

    def segment(
        self,
        image: ImageInput,
        point: tuple[float, float] | list[float] | None = None,
        **params: Any,
    ) -> SegmentResult:
        merged = {**self.defaults, **params}
        return self._backend.segment(image, point=point, model=self.model_id or None, **merged)

    def features(self, image: ImageInput, **params: Any) -> FeaturesResult:
        merged = {**self.defaults, **params}
        return self._backend.features(image, model=self.model_id or None, **merged)


class ModelSet:
    """Compose and control many models together (ask_all, pipeline, or scoped coupled brain)."""

    def __init__(self, backend: Any, model_ids: Iterable[ModelName] | None = None) -> None:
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

    def get(self, model_id: ModelName) -> ModelHandle | None:
        return self.handles.get(model_id)

    def by_capability(self, capability: CapabilityName) -> list[ModelHandle]:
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
        """Execute a deterministic multi-model chain passing text, images, masks, features, and embeddings in RAM."""
        outputs: list[Any] = []
        prev: Any = initial_input
        last_visual: Any = initial_input if isinstance(initial_input, (ImageResult, UpscaleResult)) else None
        for step in steps:
            mid = step["model"]
            handle = self.handles.get(mid) or self._backend.model(mid)
            info = handle.info()
            caps = set(info.capabilities) if info else set()
            params = {k: v for k, v in step.items() if k not in ("model", "input", "prompt")}
            is_image_prev = isinstance(prev, (ImageResult, UpscaleResult))
            is_seg_prev = isinstance(prev, SegmentResult)
            is_ocr_only = "ocr" in caps and "chat" not in caps

            if is_seg_prev and "image_generation" in caps and "input" not in step:
                raw_input = step.get("prompt", "")
                params.setdefault("mask_image", prev.mask_image())
                if last_visual is not None:
                    params.setdefault("init_image", last_visual)
            elif is_seg_prev and ("upscale" in caps or "image_upscale" in caps) and "input" not in step:
                raw_input = prev.instance_image()
            elif is_image_prev and is_ocr_only and "input" not in step:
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
                    if isinstance(prev, FeaturesResult):
                        prev_repr = f"dim={len(prev.features)}, patch_grid={prev.patch_grid}"
                    elif isinstance(prev, EmbeddingResult):
                        prev_repr = f"count={len(prev.vectors)}, dimensions={prev.dimensions}"
                    elif isinstance(prev, SegmentResult):
                        prev_repr = f"instances={prev.instance_count}, foreground_ratio={prev.get('foreground_ratio')}"
                    else:
                        prev_repr = str(prev if prev is not None else "")
                    raw_input = raw_input.replace("{prev}", prev_repr)

            res = handle.run(raw_input, **params)
            outputs.append(res)
            if isinstance(res, (ImageResult, UpscaleResult)):
                last_visual = res
            elif isinstance(res, ChatResult):
                art_img = res.to_image()
                if art_img is not None:
                    last_visual = art_img
            prev = res.text if isinstance(res, ChatResult) else res
        return outputs
