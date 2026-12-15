# AIEcosystem Python SDK Reference

The `aiecosystem` Python SDK provides first-class, zero-external-dependency programmatic control over the local AIEcosystem runtime, registered models, configuration toggles, and optional HTTP endpoints.

It is split into two distinct planes:

| Entry Point | Transport | HTTP Server Required? | Primary Use Case |
| :--- | :--- | :--- | :--- |
| `Brain` | Local Unix domain socket (`data/brain.sock`) | **No** (`api.enabled = false` works) | Direct in-process-style control, local scripts, agent loops, embedded workflows, config & `.xz` management |
| `APIClient` | HTTP (`http://127.0.0.1:18100` by default) + Bearer token | **Yes** (`aieco-api` / `api.enabled = true`) | Remote clients, SSE token streaming, Ollama-compatible endpoints (`/api/chat`, `/api/generate`) |

---

## 1. Installation & Quickstart

### Install System-Wide

From the repository root:

```bash
make install          # Installs binaries and editable/system Python package
# or install only the Python SDK:
make python-install   # Installs into the system Python via pip/site-packages
```

For local source runs without installation, add the `python/` directory to `PYTHONPATH`:

```bash
PYTHONPATH=python python3 examples/brain_direct_example.py
```

### Quickstart (Direct Local `Brain`, No HTTP Server)

```python
from aiecosystem import Brain

with Brain(auto_start=True) as brain:
    # 1. Inspect runtime state and active hardware slots
    print(brain.ps())

    # 2. Direct single-model call with pin-point parameter control
    resp = brain.chat(
        "Explain Raft consensus in 3 bullet points.",
        model="fast_chat",
        temperature=0.2,
        max_tokens=256,
        disable_thinking=True,
    )
    print(resp.text)

    # 3. Hard-coupled multi-model reasoning (Model A may delegate internally)
    coupled = brain.chat(
        "Write and verify a SQLite schema for time-series metrics.",
        internal_brain=True,
        allowed_models=["fast_chat", "reasoning_model"],
        max_hops=4,
    )
    print(coupled.text)
```

---

## 2. Core Entry Points

### `Brain`

Direct local controller communicating over the runtime's Unix domain socket (`data/brain.sock`), local `config.toml`, and local `models/` directory. Never uses HTTP unless you explicitly instantiate `APIClient`.

```python
Brain(
    home: str | Path | None = None,
    config_path: str | Path | None = None,
    sock_path: str | Path | None = None,
    auto_start: bool = False,
    timeout: float = 600.0,
)
```

- **Context manager:** Supports `with Brain(...) as brain:`. Entering resolves paths (and calls `start()` if `auto_start=True` and not already running); exiting stops the daemon only if this `Brain` instance spawned it.
- **Public Attributes:**
  - `brain.transport: UnixBrainTransport` — Low-level Unix socket client.
  - `brain.config: BrainConfigManager` — TOML configuration reader/writer and live-reload helper.
  - `brain.models: ModelRegistry` — Model discovery, scanning, registration, parameter updates, and `.xz` packaging.

#### Lifecycle & Telemetry Methods

| Method | Signature | Returns | Description |
| :--- | :--- | :--- | :--- |
| `start` | `start(startup_timeout: float = 15.0)` | `Brain` | Spawns the local runtime daemon if the Unix socket is not reachable and waits until healthy. |
| `stop` | `stop()` | `None` | Stops the daemon if this instance spawned it. |
| `is_running` | `is_running() -> bool` | `bool` | Checks whether the Unix socket accepts a health probe. |
| `ps` | `ps() -> dict` | `dict` | Returns active loaded models, hardware slots (GPU/RAM/CPU), and runtime status. |
| `topology` | `topology() -> dict` | `dict` | Returns the coupled model topology, registered models, and capability routing map. |
| `reload_config` | `reload_config() -> dict` | `dict` | Instructs the running brain daemon to hot-reload `config.toml`. |
| `debug_stream` | `debug_stream() -> Iterator[DebugEvent]` | `Iterator[DebugEvent]` | Streams live internal brain events (hops, hardware placement, delegation traces). |

#### Handle Factory Methods

| Method | Signature | Returns | Description |
| :--- | :--- | :--- | :--- |
| `model` | `model(model_id: str, **default_params)` | `ModelHandle` (or specialized subclass) | Returns a bound handle for a specific model ID with persistent default parameters. |
| `use` | `use(model_ids: Iterable[str] | None = None)` | `ModelSet` | Returns a multi-model coordinator bound to the selected models (or all enabled models if `None`). |

#### Inference Methods

| Method | Signature & Defaults | Returns | Notes |
| :--- | :--- | :--- | :--- |
| `chat` | `chat(prompt_or_messages, *, model=None, system=None, images=None, temperature=None, max_tokens=None, top_p=None, top_k=None, min_p=None, repeat_penalty=None, repeat_last_n=None, presence_penalty=None, frequency_penalty=None, stop=None, seed=None, response_format=None, disable_thinking=None, concise=None, internal_brain=None, allowed_models=None, max_hops=None, **extra_params)` | `ChatResult` | Accepts either a raw prompt `str` or an OpenAI-style `list[dict]` message array. |
| `ocr` | `ocr(image, prompt="Extract all text accurately as markdown.", *, model="unlimited_ocr_2", **params)` | `ChatResult` | Runs vision/OCR extraction on a file path, bytes, or image reference. |
| `embed` | `embed(inputs: str | list[str], *, model=None)` | `EmbeddingResult` | Computes dense vector embeddings for one or multiple strings. |
| `generate_image` | `generate_image(prompt: str, *, width=512, height=512, enhance_prompt=True, model=None)` | `ImageResult` | Generates an image via the configured diffusion backend. |
| `upscale` | `upscale(image, *, target_8k=False, repeats=1, tile_size=256, model=None)` | `UpscaleResult` | Upscales an image via the super-resolution backend. |
| `segment` | `segment(image, *, point=None, model=None)` | `dict` | Runs ONNX segmentation (optional `(x, y)` prompt point). |
| `features` | `features(image, *, model=None)` | `dict` | Extracts ONNX visual feature tensors/metadata. |

---

### `APIClient`

Explicit HTTP client for environments where `aieco-api` (`api.enabled = true`) is running locally or remotely.

```python
APIClient(
    base_url: str | None = None,
    token: str | None = None,
    home: str | Path | None = None,
    config_path: str | Path | None = None,
    timeout: float = 600.0,
)
```

`APIClient` implements the **same model, telemetry, and inference interface** as `Brain` (`ps()`, `topology()`, `reload_config()`, `model()`, `use()`, `chat()`, `ocr()`, `embed()`, `generate_image()`, `upscale()`, `segment()`, `features()`, `debug_stream()`), plus HTTP-specific helpers:

| Method | Signature | Returns | Description |
| :--- | :--- | :--- | :--- |
| `get_json` | `get_json(path: str)` | `dict` | Issues an authenticated HTTP `GET` request. |
| `post_json` | `post_json(path: str, payload: dict)` | `dict` | Issues an authenticated HTTP `POST` request with a JSON body. |
| `list_remote_models` | `list_remote_models()` | `list[dict]` | Fetches the `/v1/models` catalog exposed by the API server. |
| `stream` | `stream(prompt_or_messages, *, model=None, **params)` | `Iterator[str]` | Streams incremental text tokens over HTTP SSE. |
| `ollama_chat` | `ollama_chat(payload: dict)` | `dict` | Sends a request to the Ollama-compatible `/api/chat` endpoint. |
| `ollama_generate` | `ollama_generate(payload: dict)` | `dict` | Sends a request to the Ollama-compatible `/api/generate` endpoint. |

---

## 3. Model Handles & Multi-Model Orchestration

### `ModelHandle` & Capability Subclasses

Calling `brain.model(model_id, **default_params)` (or `client.model(...)`) returns a typed handle pre-configured with your default generation parameters. Every parameter can be overridden per call or forked cleanly via `.with_params(...)`.

Specialized subclasses provided by `aiecosystem`:
- `ChatModel` — adds `.ask(...)` and `.chat(...)`
- `OcrModel` — adds `.read(image, ...)`
- `EmbeddingModel` — adds `.embed(inputs, ...)`
- `ImageGenModel` — adds `.generate(prompt, ...)`
- `UpscaleModel` — adds `.upscale(image, ...)`
- `OnnxModel` — adds `.segment(...)` and `.features(...)`

#### Common `ModelHandle` Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `with_params` | `with_params(**params)` | Returns a new handle copy merging additional default inference parameters. |
| `info` | `info()` | Returns `ModelInfo` metadata for this model ID. |
| `enable` | `enable(reload_live: bool = True)` | Marks `enabled = true` in `config.toml` (and optionally live-reloads the daemon). |
| `disable` | `disable(reload_live: bool = True)` | Marks `enabled = false` in `config.toml` (and optionally live-reloads the daemon). |
| `configure` | `configure(*, enabled=None, ctx=None, gpu_layers=None, kv_in_ram=None, kv_cache_type=None, capabilities=None, purpose=None, reload_live=False)` | Updates runtime/hardware parameters for this model in `config.toml`. |
| `export_xz` | `export_xz(output=None, *, set_primary: bool = False)` | Exports the model weights and metadata into a portable `.xz` bundle. |
| `run` | `run(input_data, **params)` | Executes the handle's primary capability on `input_data`. |

### `ModelSet`

Created via `brain.use(model_ids=None)` to treat multiple models as a composable pool:

| Method / Protocol | Signature | Description |
| :--- | :--- | :--- |
| Indexing & iteration | `__getitem__`, `__iter__`, `__len__`, `get(model_id)` | Access or iterate over member handles in the set. |
| `by_capability` | `by_capability(capability: str)` | Filters handles matching a capability tag (e.g. `"chat"`, `"ocr"`, `"embed"`). |
| `ask_all` | `ask_all(prompt, **params)` | Broadcasts the same prompt to every model in the set and collects responses. |
| `chat_coupled` | `chat_coupled(prompt, *, primary=None, max_hops=4, **params)` | Runs hard-coupled brain execution where the `primary` model may internally delegate to sibling models in this set (capped at `max_hops`). |
| `pipeline` | `pipeline(steps, initial_input=None)` | Executes a sequential multi-stage pipeline passing outputs from one model step to the next. |

---

## 4. Configuration & Model Registry

### `BrainConfigManager` (`brain.config`)

Programmatic interface to `config.toml` (mirrors `aieco enable` / `aieco disable`):

| Method | Signature | Description |
| :--- | :--- | :--- |
| `read` | `read() -> dict` | Parses `config.toml` into a Python `dict`. |
| `write` | `write(data: dict)` | Writes a validated configuration dictionary back to `config.toml`. |
| `get_flag` | `get_flag(key: str)` | Reads a dotted configuration key (e.g. `"api.enabled"`). |
| `set_flag` | `set_flag(key: str, value, reload_live: bool = False)` | Updates a dotted key and optionally calls `reload()`. |
| `enable` | `enable(key: str, reload_live: bool = False)` | Sets a boolean flag to `True`. |
| `disable` | `disable(key: str, reload_live: bool = False)` | Sets a boolean flag to `False`. |
| `reload` | `reload()` | Triggers a hot reload on the running brain socket. |

### `ModelRegistry` (`brain.models`)

Programmatic equivalent of `aieco --register`, `aieco --export`, and `aieco --import`:

| Method | Signature | Description |
| :--- | :--- | :--- |
| `list` | `list(include_disabled: bool = False)` | Returns available `ModelInfo` entries. |
| `get` | `get(model_id: str)` | Returns the `ModelInfo` entry for `model_id`. |
| `by_capability` | `by_capability(capability: str)` | Filters registry entries by capability. |
| `set_primary` | `set_primary(model_id: str)` | Promotes `model_id` as the default primary brain model. |
| `set_params` | `set_params(model_id, *, enabled=None, ctx=None, gpu_layers=None, kv_in_ram=None, kv_cache_type=None, capabilities=None, purpose=None, backend=None, reload_live=False)` | Updates full config and hardware offloading settings for any registered model. |
| `scan` | `scan(path)` | Inspects a file or directory to detect weights format (GGUF, ONNX, Safetensors, Diffusers) without registering it yet. |
| `register_model` | `register_model(path, *, model_id=None, purpose=None, backend=None, capabilities=None, ctx=None, gpu_layers=None, kv_in_ram=None, kv_cache_type=None, set_primary=False)` | Scans and registers a local model into `config.json` and the coupled topology. |
| `external_presets` | `external_presets() -> dict` | Returns built-in external provider presets (`nvidia`, `openrouter`, `anthropic`, `google`, `openai`, `groq`, `together`, `deepseek`, `mistral`, `custom_openai`). |
| `register_external` | `register_external(provider, remote_model, *, model_id=None, api_key=None, api_key_env=None, base_url=None, purpose=None, capabilities=None, recommended_ctx=None, set_primary=False, reload_live=False)` | Registers an external provider model as a Brain component, saving any pasted `api_key` cleanly into `0600` `config/secrets.json`. |
| `list_external` | `list_external(include_disabled=False)` | Lists registered `backend="external"` `ModelInfo` entries. |
| `remove_external` | `remove_external(model_id, reload_live=False)` | Removes an external model registration from `config.json`. |
| `export_xz` | `export_xz(...)` | Packages a registered model and its metadata into a compressed `.xz` archive (strips `secret_ref`). |
| `import_xz` | `import_xz(bundle_xz, *, model_id=None, primary: bool = False)` | Imports a `.xz` bundle into the local ecosystem. |

---

## 5. Typed Results & Exceptions (`types.py`)

All high-level SDK methods return structured dataclasses and raise `AIEcosystemError` on transport, configuration, or runtime errors:

| Type | Key Attributes / Helpers |
| :--- | :--- |
| `ModelInfo` | Normalized registry & capability metadata returned by `brain.models.list()` / `.get()` and `handle.info()`. |
| `ChatResult` | Generated assistant `text`, finish/usage metadata, and delegation trace information. |
| `EmbeddingResult` | Embedding vectors plus `.cosine(i: int = 0, j: int = 1)` similarity helper. |
| `ImageResult` | Generated image payload plus `.save(dest)` helper to write output files directly. |
| `UpscaleResult` | Super-resolution image payload plus `.save(dest)` helper. |
| `DebugEvent` | Structured telemetry record emitted by `debug_stream()`. |
| `AIEcosystemError` | Exception raised for daemon startup failures, IPC errors, missing models, or invalid `.xz` archives. |

---

## 6. End-to-End Recipes

### Recipe A: Headless Embedded Automation (API Server Disabled)

```python
from aiecosystem import Brain

with Brain(auto_start=True) as brain:
    # Disable HTTP API permanently; use Unix socket only
    brain.config.disable("api.enabled", reload_live=True)

    # Fine-tune context window and GPU layer offload for a registered model
    coder = brain.model("coder_qwen", temperature=0.1, max_tokens=1024, disable_thinking=True)
    coder.configure(ctx=8192, gpu_layers=32, kv_in_ram=True, reload_live=True)

    result = coder.run("Write a non-blocking Unix domain socket echo server in Rust.")
    print(result.text)
```

### Recipe B: Multi-Model Coupled Brain & Pipeline

```python
from aiecosystem import Brain

with Brain(auto_start=True) as brain:
    pool = brain.use(["fast_chat", "unlimited_ocr_2", "embed_minilm"])

    # Let the primary model invoke siblings up to 4 internal hops
    answer = pool.chat_coupled(
        "Compare the architecture tradeoffs between edge-quantized ONNX and GGUF models.",
        primary="fast_chat",
        max_hops=4,
    )
    print(answer.text)

    # Compute embedding similarity locally
    emb = brain.embed(["Unix domain socket IPC", "Named pipe transport"])
    print("Cosine similarity:", emb.cosine(0, 1))
```

### Recipe C: Register Local Weights & Export a `.xz` Bundle

```python
from aiecosystem import Brain

with Brain() as brain:
    scan_report = brain.models.scan("/models/my-custom-model.gguf")
    print("Detected:", scan_report)

    brain.models.register_model(
        "/models/my-custom-model.gguf",
        model_id="custom_local",
        purpose="Domain-specific reasoning assistant",
        capabilities=["chat"],
        ctx=4096,
        gpu_layers=-1,
        set_primary=False,
    )

    archive_path = brain.model("custom_local").export_xz("/tmp/custom_local.xz")
    print("Exported bundle:", archive_path)
```

### Recipe D: Explicit `APIClient` with Streaming

```python
from aiecosystem import APIClient

client = APIClient(base_url="http://127.0.0.1:18100")

for chunk in client.stream("Summarize zero-copy IPC in 2 sentences.", temperature=0.3):
    print(chunk, end="", flush=True)
print()
```

### Recipe E: External Model Providers as Brain Components

Register **NVIDIA NIM**, **OpenRouter**, **Anthropic**, **Google Gemini**, or any custom OpenAI-compatible API so local Brain models can call them via internal delegation (or call them directly with `brain.model(...)`):

```python
import os
from aiecosystem import Brain

with Brain(auto_start=True) as brain:
    brain.models.register_external(
        "nvidia",
        "nvidia/llama-3.1-nemotron-70b-instruct",
        model_id="nvidia_nemotron",
        api_key=os.environ.get("NVIDIA_API_KEY"),
        capabilities=["chat"],
        reload_live=True,
    )
    brain.models.register_external(
        "anthropic",
        "claude-3-7-sonnet-latest",
        model_id="claude_sonnet",
        api_key=os.environ.get("ANTHROPIC_API_KEY"),
        capabilities=["chat", "vision"],
        recommended_ctx=200000,
        reload_live=True,
    )

    # Local model can delegate to registered external Brain components seamlessly
    pool = brain.use(["fast_chat", "nvidia_nemotron", "claude_sonnet"])
    out = pool.chat_coupled(
        "Draft an architecture memo and refine edge-case failure modes.",
        primary="fast_chat",
    )
    print(out.text)

    # Instant offline / air-gap kill switch
    brain.config.disable("brain.external", reload_live=True)
```

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `AIEcosystemError` connecting to `data/brain.sock` | Runtime daemon is not running and `auto_start=False`. | Pass `Brain(auto_start=True)` or start `aieco-brain` / `aieco`. |
| `ModuleNotFoundError: No module named 'aiecosystem'` | Package not yet installed into active Python environment. | Run `make python-install` or set `PYTHONPATH=python`. |
| `APIClient` connection refused on `:18100` | `api.enabled` is `false` or `aieco-api` is not started. | Enable with `brain.config.enable("api.enabled")` and start `aieco-api`, or use `Brain` directly over the Unix socket. |
| Model uses too much VRAM alongside siblings | Multiple heavy models pinning full layers on GPU. | Lower `gpu_layers` or set `kv_in_ram=True` via `brain.model(id).configure(...)` and inspect placement with `brain.ps()`. |
