"""Direct non-API Brain interface (AF_UNIX data/brain.sock via aieco-brain, zero HTTP)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .catalog import (
    CapabilityName,
    LiveCatalog,
    LoraName,
    MinmapName,
    ModelName,
    SchedulerName,
    TaskTypeName,
    discover_catalog,
)
from .components import BrainConfigManager, LogManager, ModelRegistry, SoulManager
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
    SegmentResult,
    UpscaleResult,
    build_hf_pull_payload,
    encode_image_input,
    image_to_data_url,
    normalize_image_list,
    normalize_lora_list,
)
from .unix_transport import UnixBrainTransport


def _build_chat_payload(
    prompt_or_messages: str | list[dict[str, Any]],
    *,
    model: str | None = None,
    system: str | None = None,
    images: list[ImageInput] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    repeat_penalty: float | None = None,
    repeat_last_n: int | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    stop: str | list[str] | None = None,
    seed: int | None = None,
    response_format: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
    reasoning_effort: str | None = None,
    include_thinking: bool | None = None,
    disable_thinking: bool | None = None,
    concise: bool | None = None,
    internal_brain: bool | None = None,
    soul: bool | None = None,
    allowed_models: list[str] | None = None,
    max_hops: int | None = None,
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(prompt_or_messages, str):
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_or_messages}]
            for img in images:
                parts.append({"type": "image_url", "image_url": {"url": image_to_data_url(img)}})
            messages.append({"role": "user", "content": parts})
        else:
            messages.append({"role": "user", "content": prompt_or_messages})
    else:
        messages = list(prompt_or_messages)
        if system and not any(m.get("role") == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": system})

    payload: dict[str, Any] = {"messages": messages}
    if model:
        payload["model"] = model
    if include_thinking is True and disable_thinking is None:
        disable_thinking = False
    optional = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
        "repeat_last_n": repeat_last_n,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "stop": stop,
        "seed": seed,
        "response_format": response_format,
        "tools": tools,
        "tool_choice": tool_choice,
        "parallel_tool_calls": parallel_tool_calls,
        "reasoning_effort": reasoning_effort,
        "disable_thinking": disable_thinking,
        "concise": concise,
        "internal_brain": internal_brain,
        "soul": soul,
        "allowed_models": allowed_models,
        "max_hops": max_hops,
    }
    for k, v in optional.items():
        if v is not None:
            payload[k] = v
    if extra_params:
        payload.update(extra_params)
    return payload


class Brain:
    """Local AIEcosystem Brain controller using direct Unix socket IPC (zero HTTP/API)."""

    def __init__(
        self,
        home: str | Path | None = None,
        config_path: str | Path | None = None,
        sock_path: str | Path | None = None,
        auto_start: bool = False,
        timeout: float = 600.0,
    ) -> None:
        self._auto_start = auto_start
        self.transport = UnixBrainTransport(
            home=home,
            config_path=config_path,
            sock_path=sock_path,
            auto_start=auto_start,
            timeout=timeout,
        )
        self.config = BrainConfigManager(
            self.transport.home,
            self.transport.config_path,
            reload_fn=self.reload_config,
        )
        self.models = ModelRegistry(self.transport.home, self.config)
        self.soul = SoulManager(
            get_fn=lambda: self.transport.request("soul_get")["soul"],
            set_fn=lambda text: self.transport.request("soul_set", {"soul_md": text})["soul"],
            remember_fn=lambda note, kind, model: self.transport.request(
                "soul_remember",
                {
                    k: v
                    for k, v in {"note": note, "kind": kind, "model": model}.items()
                    if v is not None
                },
            ),
            clear_fn=lambda: self.transport.request("soul_clear"),
        )
        self.logs = LogManager(
            get_fn=lambda lines: self.transport.request("logs_get", {"lines": lines})["logs"],
            config_fn=lambda payload: self.transport.request("logs_config", payload)["logs"],
            clear_fn=lambda: self.transport.request("logs_clear"),
        )

    def __enter__(self) -> Brain:
        if self._auto_start:
            self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def start(self, startup_timeout: float = 15.0) -> None:
        self.transport.ensure_running(startup_timeout=startup_timeout)

    def stop(self) -> None:
        self.transport.stop()

    def is_running(self) -> bool:
        return self.transport.is_running()

    def ps(self) -> dict[str, Any]:
        return self.transport.request("ps")["ps"]

    def topology(self) -> dict[str, Any]:
        return self.transport.request("topology")["topology"]

    def loras(
        self,
        model_id: ModelName | None = None,
        *,
        compatible_only: bool = True,
    ) -> list[dict[str, Any]]:
        """List usable optional LoRA adapters (filtered to compatible/shared LoRAs for `model_id`)."""
        items = list(self.transport.request("loras").get("loras") or [])
        if compatible_only:
            items = [row for row in items if row.get("usable", True)]
        if model_id:
            return [
                row
                for row in items
                if row.get("model") == model_id
                or model_id in (row.get("compatible_models") or [])
            ]
        return items

    def catalog(self) -> LiveCatalog:
        """Return live autocomplete namespace merging built-in and imported/pulled IDs."""
        return discover_catalog(self.transport.home, self.transport.config_path)

    def suggest(
        self,
        kind: str = "all",
        prefix: str = "",
        *,
        model: ModelName | None = None,
    ) -> dict[str, list[str]]:
        """Return typed/string suggestions (when `model` is set, shows only usable compatible LoRAs)."""
        return self.catalog().suggest(kind, prefix, model=model)

    def minmap(self) -> dict[str, Any]:
        """Inspect `models/hf_minmap.toml` entries and local install/registration status."""
        return self.transport.request("minmap")["minmap"]

    def pull(
        self,
        target: MinmapName,
        *,
        file: str | None = None,
        id: str | None = None,
        kind: str | None = None,
        quant: str | None = None,
        purpose: str | None = None,
        capabilities: list[CapabilityName] | None = None,
        ctx: int | None = None,
        gpu_layers: int | None = None,
        primary: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Download and live-register any `hf_minmap.toml` alias or Hugging Face repo (`owner/repo`)."""
        payload = build_hf_pull_payload(
            target,
            file=file,
            id=id,
            kind=kind,
            quant=quant,
            purpose=purpose,
            capabilities=capabilities,
            ctx=ctx,
            gpu_layers=gpu_layers,
            primary=primary,
            force=force,
        )
        return self.transport.request("pull", payload)["result"]

    def download(self, target: MinmapName, **kwargs: Any) -> dict[str, Any]:
        """Alias for `Brain.pull(...)`."""
        return self.pull(target, **kwargs)

    def reload_config(self) -> dict[str, Any]:
        return self.transport.request("reload")["brain"]

    def debug_stream(self) -> Iterator[DebugEvent]:
        return self.transport.stream_events("debug_stream")

    def model(self, model_id: ModelName, **default_params: Any) -> ModelHandle:
        info = self.models.get(model_id)
        caps = set(info.capabilities) if info else set()
        if "embeddings" in caps:
            return EmbeddingModel(self, model_id, **default_params)
        if "image_generation" in caps:
            return ImageGenModel(self, model_id, **default_params)
        if "upscale" in caps or "image_upscale" in caps:
            return UpscaleModel(self, model_id, **default_params)
        if "segmentation" in caps or "visual_features" in caps:
            return OnnxModel(self, model_id, **default_params)
        if "ocr" in caps and "chat" not in caps:
            return OcrModel(self, model_id, **default_params)
        if "chat" in caps:
            return ChatModel(self, model_id, **default_params)
        return ModelHandle(self, model_id, **default_params)

    def use(self, model_ids: Iterable[ModelName] | None = None) -> ModelSet:
        return ModelSet(self, model_ids)

    def chat(
        self,
        prompt_or_messages: str | list[dict[str, Any]],
        *,
        model: ModelName | None = None,
        system: str | None = None,
        images: list[ImageInput] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        repeat_last_n: int | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        stop: str | list[str] | None = None,
        seed: int | None = None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        include_thinking: bool | None = None,
        disable_thinking: bool | None = None,
        concise: bool | None = None,
        internal_brain: bool | None = None,
        soul: bool | None = None,
        allowed_models: list[str] | None = None,
        max_hops: int | None = None,
        **extra_params: Any,
    ) -> ChatResult:
        payload = _build_chat_payload(
            prompt_or_messages,
            model=model,
            system=system,
            images=images,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repeat_penalty=repeat_penalty,
            repeat_last_n=repeat_last_n,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            stop=stop,
            seed=seed,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            reasoning_effort=reasoning_effort,
            include_thinking=include_thinking,
            disable_thinking=disable_thinking,
            concise=concise,
            internal_brain=internal_brain,
            soul=soul,
            allowed_models=allowed_models,
            max_hops=max_hops,
            extra_params=extra_params or None,
        )
        req: dict[str, Any] = {"payload": payload}
        if model:
            req["model"] = model
        resp = self.transport.request("chat", req)
        return ChatResult.from_openai_json(resp["response"], default_model=model or "")

    def stream(
        self,
        prompt_or_messages: str | list[dict[str, Any]],
        *,
        model: ModelName | None = None,
        **params: Any,
    ) -> Iterator[str]:
        """Streams assistant token chunks directly over Brain Unix IPC (zero HTTP/API)."""
        payload = _build_chat_payload(prompt_or_messages, model=model, **params)
        payload["stream"] = True
        req: dict[str, Any] = {"payload": payload, "stream": True}
        if model:
            req["model"] = model
        for ev in self.transport.stream_request("chat", req):
            data = ev.get("data") or {}
            delta = (data.get("choices") or [{}])[0].get("delta") or {}
            text = delta.get("content") or ""
            if text:
                yield text

    def ocr(
        self,
        image: ImageInput | list[ImageInput] | tuple[ImageInput, ...],
        prompt: str | None = "Extract all text accurately as markdown.",
        *,
        model: ModelName | None = None,
        **params: Any,
    ) -> ChatResult:
        pages = normalize_image_list(image)
        text = "" if prompt is None else prompt
        target_model = (model or "").strip()
        if not target_model:
            matches = self.models.by_capability("ocr")
            target_model = matches[0].id if matches else "unlimited_ocr_2"
        return self.chat(text, model=target_model, images=pages, **params)

    def embed(
        self,
        inputs: str | list[str],
        *,
        dimensions: int | None = None,
        task_type: TaskTypeName | None = None,
        model: ModelName | None = None,
    ) -> EmbeddingResult:
        items = [inputs] if isinstance(inputs, str) else list(inputs)
        req: dict[str, Any] = {"inputs": items}
        if dimensions is not None:
            req["dimensions"] = int(dimensions)
        if task_type is not None:
            req["task_type"] = task_type
        if model:
            req["model"] = model
        resp = self.transport.request("embed", req)["response"]
        return EmbeddingResult(
            model=resp.get("model", model or ""),
            dimensions=int(resp.get("dimensions", 0)),
            vectors=list(resp.get("embeddings") or []),
            raw=resp,
        )

    def generate_image(
        self,
        prompt: str,
        *,
        width: int = 512,
        height: int = 512,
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
        loras: LoraName | Sequence[LoraName | tuple[LoraName, float]] | dict[LoraName, float] | None = None,
        model: ModelName | None = None,
    ) -> ImageResult:
        req: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
        }
        if enhance_prompt is not None:
            req["enhance_prompt"] = enhance_prompt
        refs = normalize_image_list(ref_images)
        if refs:
            req["ref_images"] = [encode_image_input(img)[1] for img in refs]
        if init_image is not None:
            req["init_image"] = encode_image_input(init_image)[1]
        if strength is not None:
            req["strength"] = float(strength)
        if steps is not None:
            req["steps"] = int(steps)
        if cfg_scale is not None:
            req["cfg_scale"] = float(cfg_scale)
        if guidance is not None:
            req["guidance"] = float(guidance)
        if sampling_method is not None:
            req["sampling_method"] = sampling_method
        if scheduler is not None:
            req["scheduler"] = scheduler
        if vae_tiling is not None:
            req["vae_tiling"] = bool(vae_tiling)
        if seed is not None:
            req["seed"] = int(seed)
        if negative_prompt is not None:
            req["negative_prompt"] = negative_prompt
        if mask_image is not None:
            req["mask_image"] = encode_image_input(mask_image)[1]
        if control_image is not None:
            req["control_image"] = encode_image_input(control_image)[1]
        if control_strength is not None:
            req["control_strength"] = float(control_strength)
        if control_type is not None:
            req["control_type"] = control_type
        norm_loras = normalize_lora_list(loras)
        if norm_loras:
            req["loras"] = norm_loras
        if model:
            req["model"] = model
        resp = self.transport.request("generate_image", req)
        out_path = Path(resp["output_path"]) if resp.get("output_path") else None
        b64 = resp.get("b64_json") or ""
        if b64:
            bytes_data = base64.b64decode(b64)
        elif out_path and out_path.is_file():
            bytes_data = out_path.read_bytes()
        else:
            bytes_data = b""
        resolved_model = (
            resp.get("model")
            or (resp.get("model_chain") or [None])[-1]
            or model
            or ""
        )
        return ImageResult(
            model=resolved_model,
            output_path=out_path,
            bytes_data=bytes_data,
            width=width,
            height=height,
            model_chain=list(resp.get("model_chain") or []),
            raw=resp,
        )

    def upscale(
        self,
        image: ImageInput,
        *,
        target_8k: bool = False,
        repeats: int = 1,
        tile_size: int = 256,
        model: ModelName | None = None,
    ) -> UpscaleResult:
        _mime, b64 = encode_image_input(image)
        req: dict[str, Any] = {
            "image": b64,
            "target_8k": target_8k,
            "repeats": repeats,
            "tile_size": tile_size,
        }
        if model:
            req["model"] = model
        resp = self.transport.request("upscale", req)
        out_path = Path(resp["output_path"]) if resp.get("output_path") else None
        b64 = resp.get("b64_json") or ""
        if b64:
            bytes_data = base64.b64decode(b64)
        elif out_path and out_path.is_file():
            bytes_data = out_path.read_bytes()
        else:
            bytes_data = b""
        in_sz = resp.get("input_size") or [0, 0]
        out_sz = resp.get("output_size") or [0, 0]
        return UpscaleResult(
            model=resp.get("model") or model or "",
            output_path=out_path,
            input_size=(int(in_sz[0]), int(in_sz[1])),
            output_size=(int(out_sz[0]), int(out_sz[1])),
            bytes_data=bytes_data,
            raw=resp,
        )

    def segment(
        self,
        image: ImageInput,
        *,
        point: tuple[float, float] | list[float] | None = None,
        cellprob_threshold: float | None = None,
        flow_threshold: float | None = None,
        min_size: int | None = None,
        include_flows: bool = False,
        model: str | None = None,
    ) -> SegmentResult:
        _mime, b64 = encode_image_input(image)
        req: dict[str, Any] = {"image": b64}
        if point is not None:
            req["point"] = [float(point[0]), float(point[1])]
        if cellprob_threshold is not None:
            req["cellprob_threshold"] = float(cellprob_threshold)
        if flow_threshold is not None:
            req["flow_threshold"] = float(flow_threshold)
        if min_size is not None:
            req["min_size"] = int(min_size)
        if include_flows:
            req["include_flows"] = True
        if model:
            req["model"] = model
        return SegmentResult(self.transport.request("segment", req)["response"])

    def features(
        self,
        image: ImageInput,
        *,
        include_patches: bool = False,
        image_size: int | None = None,
        model: str | None = None,
    ) -> FeaturesResult:
        _mime, b64 = encode_image_input(image)
        req: dict[str, Any] = {"image": b64}
        if include_patches:
            req["include_patches"] = True
        if image_size is not None:
            req["image_size"] = int(image_size)
        if model:
            req["model"] = model
        return FeaturesResult(self.transport.request("features", req)["response"])
