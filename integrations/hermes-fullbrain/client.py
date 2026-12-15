"""Non-API OpenAI-SDK-shaped client wrapping AIEcosystem's direct Unix IPC Brain."""

from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

_DEFAULT_AIECO_HOME = Path("/home/master/Projects/AIEcosystem")
_BRAIN_CACHE_LOCK = threading.Lock()
_BRAIN_CACHE: dict[Path, Any] = {}

_STRIP_MESSAGE_KEYS = frozenset({
    "codex_reasoning_items",
    "codex_message_items",
    "tool_name",
    "effect_disposition",
    "timestamp",
    "platform_message_id",
    "message_id",
    "api_content",
    "anthropic_content_blocks",
    "bedrock_content_blocks",
    "message_uid",
    "data_use",
})

_PROVIDER_PREFIXES = (
    "fullbrain/",
    "full-brain/",
    "full_brain/",
    "aieco-brain/",
    "aiecosystem/",
)


def resolve_aieco_home(explicit: str | Path | None = None) -> Path:
    """Resolve the AIEcosystem repository/install home cleanly even under ``python -I``."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env_home = os.environ.get("AIECO_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    for candidate in (
        Path.cwd(),
        _DEFAULT_AIECO_HOME,
        Path("/opt/aiecosystem"),
        Path.home() / ".local/share/aiecosystem",
    ):
        if (candidate / "models/manifest.toml").is_file():
            return candidate.resolve()
    return _DEFAULT_AIECO_HOME


def _ensure_sdk_importable(home: Path) -> None:
    """Make ``aiecosystem`` importable even when Hermes launches Python with ``-I``."""
    try:
        import aiecosystem  # noqa: F401
        return
    except ImportError:
        pass
    for candidate in (home / "python", _DEFAULT_AIECO_HOME / "python"):
        if (candidate / "aiecosystem/__init__.py").is_file():
            path_str = str(candidate)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            return


def _get_brain(home: Path, *, timeout: float = 600.0) -> Any:
    _ensure_sdk_importable(home)
    from aiecosystem import Brain

    resolved = home.resolve()
    with _BRAIN_CACHE_LOCK:
        brain = _BRAIN_CACHE.get(resolved)
        if brain is None:
            brain = Brain(home=resolved, auto_start=False, timeout=timeout)
            _BRAIN_CACHE[resolved] = brain
        elif timeout and brain.transport.timeout != timeout:
            brain.transport.timeout = timeout
        return brain


def normalize_fullbrain_model(model: str | None) -> str:
    """Strip ``fullbrain/`` provider prefixes and resolve generic names to ``primary``."""
    raw = str(model or "").strip()
    lower = raw.lower()
    for prefix in _PROVIDER_PREFIXES:
        if lower.startswith(prefix):
            raw = raw[len(prefix):].strip()
            lower = raw.lower()
            break
    if not raw or lower in ("fullbrain", "full-brain", "full_brain", "default"):
        return "primary"
    return raw


def list_local_brain_models(home: str | Path | None = None) -> list[str]:
    """Read enabled chat/vision/ocr models directly from AIEcosystem config + manifest."""
    resolved = resolve_aieco_home(home)
    brain = _get_brain(resolved)
    models = brain.models.list(include_disabled=False)
    chat_ids: list[str] = []
    primary_id: str | None = None
    for info in models:
        caps = set(info.capabilities or [])
        if caps & {"chat", "vision", "ocr"}:
            if info.is_primary:
                primary_id = info.id
            else:
                chat_ids.append(info.id)
    if primary_id:
        return [primary_id, *chat_ids]
    return chat_ids or ["qwen3_vl_4b_primary"]


def _sanitize_messages(messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        item = {k: v for k, v in msg.items() if k not in _STRIP_MESSAGE_KEYS}
        if item.get("tool_calls") is None:
            item.pop("tool_calls", None)
        cleaned.append(item)
    return cleaned


def _to_tool_call_ns(tc: dict[str, Any], idx: int) -> SimpleNamespace:
    fn = tc.get("function") or {}
    return SimpleNamespace(
        id=tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
        type=tc.get("type") or "function",
        index=int(tc.get("index", idx)),
        function=SimpleNamespace(
            name=str(fn.get("name") or ""),
            arguments=str(fn.get("arguments") or "{}"),
        ),
    )


def _to_usage_ns(raw_usage: dict[str, Any] | None) -> SimpleNamespace:
    u = raw_usage or {}
    prompt_tokens = int(u.get("prompt_tokens") or 0)
    completion_tokens = int(u.get("completion_tokens") or 0)
    total_tokens = int(u.get("total_tokens") or (prompt_tokens + completion_tokens))
    details = u.get("completion_tokens_details") or {}
    reasoning_tokens = int(details.get("reasoning_tokens") or 0)
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )


def _openai_dict_to_completion(data: dict[str, Any], requested_model: str) -> SimpleNamespace:
    choices = data.get("choices") or [{}]
    first = choices[0] if choices else {}
    msg_dict = first.get("message") or {}
    raw_tool_calls = msg_dict.get("tool_calls") or []
    tool_calls = [_to_tool_call_ns(tc, i) for i, tc in enumerate(raw_tool_calls)] or None
    content = msg_dict.get("content")
    reasoning = msg_dict.get("reasoning") or msg_dict.get("reasoning_content")
    finish_reason = first.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
    message = SimpleNamespace(
        role=msg_dict.get("role") or "assistant",
        content=content,
        tool_calls=tool_calls,
        reasoning=reasoning,
        reasoning_content=msg_dict.get("reasoning_content"),
        reasoning_details=msg_dict.get("reasoning_details"),
        refusal=msg_dict.get("refusal"),
    )
    return SimpleNamespace(
        id=str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}"),
        object="chat.completion",
        created=int(data.get("created") or time.time()),
        model=str(data.get("model") or requested_model),
        choices=[SimpleNamespace(index=0, message=message, finish_reason=finish_reason)],
        usage=_to_usage_ns(data.get("usage")),
    )


class FullBrainStream:
    """OpenAI-compatible stream wrapper over a non-streaming FullBrain Unix IPC reply."""

    def __init__(self, completion: SimpleNamespace) -> None:
        self._chunks = self._build_chunks(completion)
        self._idx = 0
        self.closed = False

    @staticmethod
    def _build_chunks(completion: SimpleNamespace) -> list[SimpleNamespace]:
        choice = completion.choices[0]
        msg = choice.message
        chunks: list[SimpleNamespace] = []
        if msg.reasoning_content or msg.content or msg.tool_calls:
            delta_tools = None
            if msg.tool_calls:
                delta_tools = [
                    SimpleNamespace(
                        id=tc.id,
                        type=tc.type,
                        index=tc.index,
                        function=SimpleNamespace(
                            name=tc.function.name,
                            arguments=tc.function.arguments,
                        ),
                    )
                    for tc in msg.tool_calls
                ]
            chunks.append(
                SimpleNamespace(
                    id=completion.id,
                    object="chat.completion.chunk",
                    created=completion.created,
                    model=completion.model,
                    choices=[
                        SimpleNamespace(
                            index=0,
                            delta=SimpleNamespace(
                                role="assistant",
                                content=msg.content,
                                tool_calls=delta_tools,
                                reasoning=msg.reasoning,
                                reasoning_content=msg.reasoning_content,
                            ),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                )
            )
        chunks.append(
            SimpleNamespace(
                id=completion.id,
                object="chat.completion.chunk",
                created=completion.created,
                model=completion.model,
                choices=[
                    SimpleNamespace(
                        index=0,
                        delta=SimpleNamespace(
                            role="assistant",
                            content=None,
                            tool_calls=None,
                            reasoning=None,
                            reasoning_content=None,
                        ),
                        finish_reason=choice.finish_reason,
                    )
                ],
                usage=completion.usage,
            )
        )
        return chunks

    def __iter__(self) -> Iterator[SimpleNamespace]:
        return self

    def __next__(self) -> SimpleNamespace:
        if self.closed or self._idx >= len(self._chunks):
            raise StopIteration
        chunk = self._chunks[self._idx]
        self._idx += 1
        return chunk

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> FullBrainStream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class FullBrainClient:
    """OpenAI-compatible Hermes client backed exclusively by AIEcosystem ``Brain`` Unix IPC."""

    HERMES_SKIP_TRANSPORT_WRAP = True

    def __init__(
        self,
        *,
        api_key: str = "fullbrain",
        base_url: str = "unix://aieco-brain",
        command: str | None = None,
        args: Any = None,
        timeout: Any = None,
        home: str | Path | None = None,
        **_: Any,
    ) -> None:
        self.api_key = api_key or "fullbrain"
        self.base_url = base_url or "unix://aieco-brain"
        self.command = command
        self.args = list(args or [])
        self.is_closed = False
        self._home = resolve_aieco_home(home)
        self._timeout = self._coerce_timeout(timeout)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))

    @staticmethod
    def _coerce_timeout(raw: Any) -> float:
        if isinstance(raw, (int, float)) and raw > 0:
            return float(raw)
        read_val = getattr(raw, "read", None)
        if isinstance(read_val, (int, float)) and read_val > 0:
            return float(read_val)
        return 600.0

    def close(self) -> None:
        # Leave the shared aieco-brain daemon warm across Hermes turns/subagents.
        self.is_closed = True

    def __enter__(self) -> FullBrainClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _create_chat_completion(
        self,
        *,
        model: str = "primary",
        messages: list[dict[str, Any]] | None = None,
        stream: bool = False,
        tools: Any = None,
        tool_choice: Any = None,
        parallel_tool_calls: bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: Any = None,
        response_format: Any = None,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: Any = None,
        **kwargs: Any,
    ) -> Any:
        target_model = normalize_fullbrain_model(model)
        eff_timeout = self._coerce_timeout(timeout) if timeout is not None else self._timeout
        brain = _get_brain(self._home, timeout=eff_timeout)
        brain.transport.ensure_running()

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": _sanitize_messages(messages),
            "stream": False,
        }
        if max_tokens is None and kwargs.get("max_completion_tokens") is not None:
            max_tokens = int(kwargs["max_completion_tokens"])
        for key, val in (
            ("tools", tools),
            ("tool_choice", tool_choice),
            ("parallel_tool_calls", parallel_tool_calls),
            ("temperature", temperature),
            ("max_tokens", max_tokens),
            ("top_p", top_p),
            ("stop", stop),
            ("response_format", response_format),
            ("seed", seed),
        ):
            if val is not None:
                payload[key] = val

        extra = dict(extra_body or {})
        for ctrl in (
            "internal_brain",
            "soul",
            "allowed_models",
            "max_hops",
            "concise",
            "disable_thinking",
            "reasoning_effort",
            "chat_template_kwargs",
        ):
            if ctrl in extra and extra[ctrl] is not None:
                payload[ctrl] = extra[ctrl]
            elif ctrl in kwargs and kwargs[ctrl] is not None:
                payload[ctrl] = kwargs[ctrl]

        req: dict[str, Any] = {"payload": payload}
        if target_model != "primary":
            req["model"] = target_model
        resp = brain.transport.request("chat", req)
        completion = _openai_dict_to_completion(resp["response"], target_model)
        return FullBrainStream(completion) if stream else completion
