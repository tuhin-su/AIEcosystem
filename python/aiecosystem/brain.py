"""Direct non-API Brain interface (AF_UNIX data/brain.sock via aieco-brain, zero HTTP)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Iterator

from .components import BrainConfigManager, ModelRegistry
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
    ImageInput,
    ImageResult,
    UpscaleResult,
    encode_image_input,
    image_to_data_url,
    normalize_image_list,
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
    disable_thinking: bool | None = None,
    concise: bool | None = None,
    internal_brain: bool | None = None,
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
        "disable_thinking": disable_thinking,
        "concise": concise,
        "internal_brain": internal_brain,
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

    def reload_config(self) -> dict[str, Any]:
        return self.transport.request("reload")["brain"]

    def debug_stream(self) -> Iterator[DebugEvent]:
        return self.transport.stream_events("debug_stream")

    def model(self, model_id: str, **default_params: Any) -> ModelHandle:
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

    def use(self, model_ids: Iterable[str] | None = None) -> ModelSet:
        return ModelSet(self, model_ids)

    def chat(
        self,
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
        disable_thinking: bool | None = None,
        concise: bool | None = None,
        internal_brain: bool | None = None,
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
            disable_thinking=disable_thinking,
            concise=concise,
            internal_brain=internal_brain,
            allowed_models=allowed_models,
            max_hops=max_hops,
            extra_params=extra_params or None,
        )
        req: dict[str, Any] = {"payload": payload}
        if model:
            req["model"] = model
        resp = self.transport.request("chat", req)
        return ChatResult.from_openai_json(resp["response"], default_model=model or "")

    def ocr(
        self,
        image: ImageInput,
        prompt: str = "Extract all text accurately as markdown.",
        *,
        model: str = "unlimited_ocr_2",
        **params: Any,
    ) -> ChatResult:
        return self.chat(prompt, model=model, images=[image], **params)

    def embed(
        self,
        inputs: str | list[str],
        *,
        model: str | None = None,
    ) -> EmbeddingResult:
        items = [inputs] if isinstance(inputs, str) else list(inputs)
        req: dict[str, Any] = {"inputs": items}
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
        model: str | None = None,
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
        if model:
            req["model"] = model
        resp = self.transport.request("generate_image", req)
        out_path = Path(resp["output_path"]) if resp.get("output_path") else None
        bytes_data = out_path.read_bytes() if out_path and out_path.is_file() else b""
        return ImageResult(
            model=model or "flux_3_klein",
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
        model: str | None = None,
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
        bytes_data = out_path.read_bytes() if out_path and out_path.is_file() else b""
        in_sz = resp.get("input_size") or [0, 0]
        out_sz = resp.get("output_size") or [0, 0]
        return UpscaleResult(
            model=model or "ultrasharp_upscale",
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
        model: str | None = None,
    ) -> dict[str, Any]:
        _mime, b64 = encode_image_input(image)
        req: dict[str, Any] = {"image": b64}
        if point is not None:
            req["point"] = [float(point[0]), float(point[1])]
        if model:
            req["model"] = model
        return self.transport.request("segment", req)["response"]

    def features(
        self,
        image: ImageInput,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        _mime, b64 = encode_image_input(image)
        req: dict[str, Any] = {"image": b64}
        if model:
            req["model"] = model
        return self.transport.request("features", req)["response"]
