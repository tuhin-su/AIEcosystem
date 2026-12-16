"""Explicit opt-in HTTP REST APIClient (used ONLY when explicitly imported)."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .brain import _build_chat_payload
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
    normalize_image_list,
    normalize_lora_list,
)
from .unix_transport import resolve_engine_home


class APIClient:
    """Explicit HTTP REST client for aieco-api (OpenAI /v1/* and Ollama /api/*)."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        home: str | Path | None = None,
        config_path: str | Path | None = None,
        timeout: float = 600.0,
    ) -> None:
        self.home = resolve_engine_home(home)
        if config_path is not None:
            cp = Path(config_path)
            self.config_path = cp if cp.is_absolute() else (self.home / cp)
        else:
            self.config_path = self.home / "config/config.json"

        self.config = BrainConfigManager(self.home, self.config_path, reload_fn=self.reload_config)
        self.models = ModelRegistry(self.home, self.config)
        self.soul = SoulManager(
            get_fn=lambda: self.get_json("/v1/brain/soul"),
            set_fn=lambda text: self.post_json("/v1/brain/soul", {"soul_md": text}),
            remember_fn=lambda note, kind, model: self.post_json(
                "/v1/brain/soul/remember",
                {
                    k: v
                    for k, v in {"note": note, "kind": kind, "model": model}.items()
                    if v is not None
                },
            ),
            clear_fn=lambda: self.delete_json("/v1/brain/soul/memory"),
        )
        self.logs = LogManager(
            get_fn=lambda lines: self.get_json(f"/v1/logs?lines={int(lines)}"),
            config_fn=lambda payload: self.post_json("/v1/logs/config", payload),
            clear_fn=lambda: self.delete_json("/v1/logs"),
        )
        cfg = self.config.read()
        api_cfg = cfg.get("api") or {}
        default_bind = api_cfg.get("http_bind", "127.0.0.1:7878")
        self.base_url = (
            base_url or os.environ.get("AIECO_BASE_URL") or f"http://{default_bind}"
        ).rstrip("/")
        self._explicit_token = token
        self._token_file = Path(api_cfg.get("token_file", "data/api-token"))
        if not self._token_file.is_absolute():
            self._token_file = self.home / self._token_file
        self.timeout = timeout

    def _load_token(self) -> str:
        if self._explicit_token:
            return self._explicit_token
        env_tok = (
            os.environ.get("AIECO_API_TOKEN", "").strip()
            or os.environ.get("AIECO_TOKEN", "").strip()
        )
        if env_tok:
            return env_tok
        if self._token_file.is_file():
            tok = self._token_file.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        raise AIEcosystemError(
            f"Missing API token. Pass token=..., set AIECO_API_TOKEN, or ensure {self._token_file} exists."
        )

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self._load_token()}",
            "Content-Type": "application/json",
        }
        if extra:
            h.update(extra)
        return h

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=self._headers(), method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise AIEcosystemError(f"HTTP {exc.code} {method} {path}: {body}") from exc
        except urllib.error.URLError as exc:
            raise AIEcosystemError(f"Failed to reach {self.base_url}{path}: {exc}") from exc

    def get_json(self, path: str) -> dict[str, Any]:
        return self._request_json("GET", path)

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", path, payload)

    def delete_json(self, path: str) -> dict[str, Any]:
        return self._request_json("DELETE", path)

    def ps(self) -> dict[str, Any]:
        return self.get_json("/v1/ps")

    def topology(self) -> dict[str, Any]:
        return self.get_json("/v1/brain/topology")

    def loras(
        self,
        model_id: ModelName | None = None,
        *,
        compatible_only: bool = True,
    ) -> list[dict[str, Any]]:
        """List usable optional LoRA adapters exposed by the HTTP API (not loaded by default)."""
        items = list(self.get_json("/v1/images/loras").get("data") or [])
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
        return discover_catalog(self.home, self.config_path)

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
        return self.get_json("/v1/models/minmap")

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
        return self.post_json("/v1/models/pull", payload)["result"]

    def download(self, target: MinmapName, **kwargs: Any) -> dict[str, Any]:
        """Alias for `APIClient.pull(...)`."""
        return self.pull(target, **kwargs)

    def reload_config(self) -> dict[str, Any]:
        return self.post_json("/v1/config/reload", {})

    def list_remote_models(self) -> list[dict[str, Any]]:
        return list(self.get_json("/v1/models").get("data") or [])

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
        resp = self.post_json("/v1/chat/completions", payload)
        return ChatResult.from_openai_json(resp, default_model=model or "")

    def stream(
        self,
        prompt_or_messages: str | list[dict[str, Any]],
        *,
        model: str | None = None,
        **params: Any,
    ) -> Iterator[str]:
        payload = _build_chat_payload(prompt_or_messages, model=model, **params)
        payload["stream"] = True
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers=self._headers({"Accept": "text/event-stream"}),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                ev = json.loads(body)
                delta = (ev.get("choices") or [{}])[0].get("delta") or {}
                text = delta.get("content") or ""
                if text:
                    yield text

    def ocr(
        self,
        image: ImageInput | list[ImageInput] | tuple[ImageInput, ...],
        prompt: str | None = "Extract all text accurately as markdown.",
        *,
        model: str | None = None,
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
        payload: dict[str, Any] = {"input": items}
        if dimensions is not None:
            payload["dimensions"] = int(dimensions)
        if task_type is not None:
            payload["task_type"] = task_type
        if model:
            payload["model"] = model
        resp = self.post_json("/v1/embeddings", payload)
        vectors = [row["embedding"] for row in (resp.get("data") or [])]
        dims = len(vectors[0]) if vectors else 0
        return EmbeddingResult(model=resp.get("model", model or ""), dimensions=dims, vectors=vectors, raw=resp)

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
        payload: dict[str, Any] = {
            "prompt": prompt,
            "size": f"{width}x{height}",
        }
        if enhance_prompt is not None:
            payload["enhance_prompt"] = enhance_prompt
        refs = normalize_image_list(ref_images)
        if refs:
            payload["ref_images"] = [
                {"mime_type": mime, "data": b64}
                for mime, b64 in (encode_image_input(img) for img in refs)
            ]
        if init_image is not None:
            mime, b64 = encode_image_input(init_image)
            payload["init_image"] = {"mime_type": mime, "data": b64}
        if strength is not None:
            payload["strength"] = float(strength)
        if steps is not None:
            payload["steps"] = int(steps)
        if cfg_scale is not None:
            payload["cfg_scale"] = float(cfg_scale)
        if guidance is not None:
            payload["guidance"] = float(guidance)
        if sampling_method is not None:
            payload["sampling_method"] = sampling_method
        if scheduler is not None:
            payload["scheduler"] = scheduler
        if vae_tiling is not None:
            payload["vae_tiling"] = bool(vae_tiling)
        if seed is not None:
            payload["seed"] = int(seed)
        if negative_prompt is not None:
            payload["negative_prompt"] = negative_prompt
        if mask_image is not None:
            mime, b64 = encode_image_input(mask_image)
            payload["mask_image"] = {"mime_type": mime, "data": b64}
        if control_image is not None:
            mime, b64 = encode_image_input(control_image)
            payload["control_image"] = {"mime_type": mime, "data": b64}
        if control_strength is not None:
            payload["control_strength"] = float(control_strength)
        if control_type is not None:
            payload["control_type"] = control_type
        norm_loras = normalize_lora_list(loras)
        if norm_loras:
            payload["loras"] = norm_loras
        if model:
            payload["model"] = model
        resp = self.post_json("/v1/images/generations", payload)
        b64 = ((resp.get("data") or [{}])[0]).get("b64_json", "")
        raw_bytes = base64.b64decode(b64) if b64 else b""
        out_path = Path(resp["output_path"]) if resp.get("output_path") else None
        resolved_model = (
            resp.get("model")
            or (resp.get("model_chain") or [None])[-1]
            or model
            or ""
        )
        return ImageResult(
            model=resolved_model,
            output_path=out_path,
            bytes_data=raw_bytes,
            width=int(resp.get("width", width)),
            height=int(resp.get("height", height)),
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
        mime, b64 = encode_image_input(image)
        payload: dict[str, Any] = {
            "image": {"mime_type": mime, "data": b64},
            "target_8k": target_8k,
            "upscale_repeats": repeats,
            "upscale_tile_size": tile_size,
        }
        if model:
            payload["model"] = model
        resp = self.post_json("/v1/images/upscale", payload)
        b64_out = ((resp.get("data") or [{}])[0]).get("b64_json", "")
        out_path = Path(resp["output_path"]) if resp.get("output_path") else None
        bytes_data = base64.b64decode(b64_out) if b64_out else b""
        return UpscaleResult(
            model=resp.get("model", model or ""),
            output_path=out_path,
            input_size=(int(resp.get("input_width", 0)), int(resp.get("input_height", 0))),
            output_size=(int(resp.get("output_width", 0)), int(resp.get("output_height", 0))),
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
        mime, b64 = encode_image_input(image)
        payload: dict[str, Any] = {"image": {"mime_type": mime, "data": b64}}
        if point is not None:
            payload["point"] = [float(point[0]), float(point[1])]
        if cellprob_threshold is not None:
            payload["cellprob_threshold"] = float(cellprob_threshold)
        if flow_threshold is not None:
            payload["flow_threshold"] = float(flow_threshold)
        if min_size is not None:
            payload["min_size"] = int(min_size)
        if include_flows:
            payload["include_flows"] = True
        if model:
            payload["model"] = model
        return SegmentResult(self.post_json("/v1/images/segment", payload))

    def features(
        self,
        image: ImageInput,
        *,
        include_patches: bool = False,
        image_size: int | None = None,
        model: str | None = None,
    ) -> FeaturesResult:
        mime, b64 = encode_image_input(image)
        payload: dict[str, Any] = {"image": {"mime_type": mime, "data": b64}}
        if include_patches:
            payload["include_patches"] = True
        if image_size is not None:
            payload["image_size"] = int(image_size)
        if model:
            payload["model"] = model
        return FeaturesResult(self.post_json("/v1/images/features", payload))

    def ollama_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post_json("/api/chat", {**payload, "stream": False})

    def ollama_generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post_json("/api/generate", {**payload, "stream": False})

    def debug_stream(self) -> Iterator[DebugEvent]:
        req = urllib.request.Request(
            f"{self.base_url}/v1/debug/stream",
            headers=self._headers({"Accept": "text/event-stream"}),
            method="GET",
        )
        cur_ev = "trace"
        cur_data: list[str] = []
        with urllib.request.urlopen(req, timeout=None) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if cur_data:
                        data = json.loads("\n".join(cur_data))
                        yield DebugEvent(
                            ts=str(data.get("ts", "")),
                            kind=str(data.get("kind", cur_ev.upper())),
                            model=data.get("model"),
                            detail=str(data.get("detail", "")),
                            event_type=cur_ev,
                            raw=data,
                        )
                        cur_data.clear()
                    cur_ev = "trace"
                elif line.startswith("event:"):
                    cur_ev = line[6:].strip()
                elif line.startswith("data:"):
                    cur_data.append(line[5:].lstrip())
