# AIEcosystem Python SDK (`aiecosystem`)

Pure-stdlib Python 3.10+ SDK for controlling the local AIEcosystem Brain, individual models, multi-model pipelines, hardware/config switches, and `.xz` model bundles—with **zero external pip dependencies**.

## 1. Installation

`make install` automatically registers the package offline into your user Python environment. You can also register it directly or use `PYTHONPATH`:

```bash
# Register offline into user site-packages
make python-install

# Or run without installing
PYTHONPATH=python python3 your_script.py
```

Verify global import from anywhere:

```bash
python3 -c "import aiecosystem; print(aiecosystem.__file__)"
```

---

## 2. Two Strict Modes: Non-API `Brain` vs Explicit `APIClient`

| Mode | Import | Transport | When to Use |
| :--- | :--- | :--- | :--- |
| **Direct Brain (Default)** | `from aiecosystem import Brain, ChatModel, ...` | `AF_UNIX` `data/brain.sock` (`aieco-brain`) | Local Python code with **zero HTTP/API** (works even when `api.enabled = false`). |
| **HTTP API Client (Opt-In)** | `from aiecosystem import APIClient` | `http://127.0.0.1:7878` + Bearer token (`aieco-api`) | Remote/loopback REST calls or SSE streaming against `aieco-api`. |

`APIClient` is lazy-loaded in [__init__.py](file:///home/nic/AIEcosystem/python/aiecosystem/__init__.py) and is never imported unless you explicitly import `APIClient`.

---

## 3. Connecting & Auto-Starting the Brain

```python
from aiecosystem import Brain

# Connect to an already-running aieco-brain (data/brain.sock)
brain = Brain()

# Or auto-start aieco-brain for the lifetime of a `with` block
with Brain(auto_start=True) as brain:
    print(brain.ps())
    print(brain.topology())
```

Optional constructor arguments:
- `home`: Path to the AIEcosystem root (auto-detected via `AIECO_HOME`, cwd, package path, or `/opt/aiecosystem`).
- `config_path`: Custom `config.json` path.
- `sock_path`: Custom Unix socket path (defaults to `<data_dir>/brain.sock`).
- `auto_start=True`: Spawns `aieco-brain` if `brain.sock` is not listening and terminates it on `brain.stop()` / `__exit__()`.
- `timeout`: Socket timeout in seconds (default `600.0`).

---

## 4. Using One Model (Built-In, `--register`ed, or `.xz`-Imported)

Any model in `models/manifest.toml` or registered into `config/config.json` (`aieco --register`, `aieco import-model`, or `brain.models.register_model`) is immediately available by ID:

```python
from aiecosystem import (
    Brain,
    ChatModel,
    OcrModel,
    EmbeddingModel,
    ImageGenModel,
    UpscaleModel,
    OnnxModel,
)

brain = Brain(auto_start=True)

# 1. Generic auto-typed handle for ANY registered/imported model
custom = brain.model("my_custom_model", temperature=0.2, max_tokens=1024)
res = custom.run("Explain this architecture.")

# 2. Dedicated component classes
thinker = ChatModel(brain, "qwen3_vl_8b_thinking", disable_thinking=False)
ans = thinker.ask("Design a thread-safe ring buffer.", temperature=0.3)
print(ans.text)
print("Thinking:", ans.thinking)

ocr_res = OcrModel(brain).read("receipt.png", prompt="Extract totals as JSON.")
emb = EmbeddingModel(brain).embed(["apple", "orange"])
print("Cosine:", emb.cosine(0, 1))

img = ImageGenModel(brain).generate("A neon cyberpunk lab", width=512, height=512, enhance_prompt=True)
img.save("out/lab.png")

up = UpscaleModel(brain).upscale("out/lab.png", target_8k=False, repeats=1, tile_size=256)
up.save("out/lab_4x.png")

seg = OnnxModel(brain, "cpsam_segmentation").segment("out/lab.png", point=(128, 128))
feats = OnnxModel(brain, "dinov2_features").features("out/lab.png")
```

---

## 5. Using Many Models Together (`ModelSet`) & Scoped Brain Calling

Use `brain.use(...)` (or `ModelSet(brain, [...])`) to group multiple models—or pass `None` to include all currently enabled models:

```python
group = brain.use(["qwen3_vl_4b_primary", "qwen3_vl_8b_thinking", "unlimited_ocr_2", "nomic_embed"])

# A) Autonomous model-to-model calling scoped strictly to this ModelSet
coupled = group.chat_coupled(
    "Read the attached diagram and summarize the reasoning.",
    primary="qwen3_vl_4b_primary",
    images=["diagram.png"],
    max_hops=3,
)
print(coupled.text)
print("Models used:", coupled.delegation_chain)

# B) Explicit deterministic multi-model pipeline ({prev} forwards previous output)
outputs = group.pipeline([
    {"model": "unlimited_ocr_2", "input": "diagram.png", "prompt": "Extract all labels."},
    {"model": "qwen3_vl_8b_thinking", "prompt": "Analyze these extracted labels:\n{prev}", "temperature": 0.2},
])

# C) Fan-out across every chat-capable model in the set
comparison = group.ask_all("Give a 1-line summary of Rust ownership.", concise=True)
for model_id, result in comparison.items():
    print(model_id, "->", result.text)
```

---

## 6. Pin-Point Parameter Control

### A. Per-Call Inference Parameters
Pass any parameter directly to `brain.chat(...)`, `handle.ask(...)`, or bind reusable presets with `.with_params(...)`:

```python
coder = ChatModel(brain, "qwen3_14b_heavy").with_params(
    temperature=0.1,
    top_p=0.9,
    top_k=40,
    min_p=0.05,
    repeat_penalty=1.1,
    repeat_last_n=128,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    max_tokens=2048,
    seed=42,
    stop=["```end"],
    response_format={"type": "json_object"},
    disable_thinking=True,
    concise=True,
    internal_brain=True,
    allowed_models=["qwen3_vl_8b_thinking", "nomic_embed"],
    max_hops=2,
)
reply = coder.ask("Return a JSON object with keys status and items.")
```

### B. Persistent Hardware / Load Parameters (`config.json`)
Tune a model's context size, GPU layer offload, KV cache placement, or capabilities persistently:

```python
brain.models.set_params(
    "qwen3_14b_heavy",
    ctx=32768,
    gpu_layers=14,
    kv_in_ram=True,
    kv_cache_type="q8_0",
    capabilities=["chat", "heavy_reasoning", "coding"],
    enabled=True,
    reload_live=True,
)

# Or directly on a handle:
coder.configure(ctx=16384, gpu_layers=20, reload_live=True)
```

---

## 7. Registering Models, `.xz` Bundles & Config Toggles

```python
# Discover all enabled models (built-in + --register + .xz imported)
for m in brain.models.list():
    print(m.id, m.backend, m.capabilities, m.recommended_ctx, m.gpu_layers)

# Scan and register a local GGUF / ONNX / Safetensors / Diffusers directory from Python
info = brain.models.register_model(
    "/path/to/MyModel.gguf",
    model_id="my_local_llm",
    capabilities=["chat", "coding"],
    ctx=16384,
    gpu_layers=-1,
    set_primary=False,
)

# Export / Import portable .xz bundles (weights + metadata)
bundle = brain.models.export_xz("my_local_llm", "my_local_llm.aieco.tar.xz")
brain.models.import_xz(bundle, model_id="my_local_llm_copy", primary=False)

# Enable / disable Brain modules, API switches, or individual models
brain.config.disable("brain.image_generation", reload_live=True)
brain.config.enable("brain.ocr", reload_live=True)
brain.config.disable("model:flux_3_klein", reload_live=True)
```

---

## 8. Live Telemetry & Debug Stream

```python
ps = brain.ps()          # Active GPU1, GPU2, RAM slots + VRAM/RAM/CPU%
topo = brain.topology()  # Coupled brain graph + hardware envelope + peer params

for ev in brain.debug_stream():
    print(f"[{ev.ts}] {ev.kind} ({ev.model}) {ev.detail}")
```

---

## 9. Explicit HTTP `APIClient`

Use `APIClient` only when you want HTTP REST (`127.0.0.1:7878` + Bearer token) against `aieco-api`:

```python
from aiecosystem import APIClient

client = APIClient()  # Reads base_url from config.json & token from data/api-token or AIECO_API_TOKEN

# Standard chat + pin-point params
res = client.chat("Hello!", model="qwen3_vl_4b_primary", temperature=0.2, concise=True)
print(res.text)

# Token-by-token SSE streaming
for token in client.stream("Count 1 to 5.", model="qwen3_vl_4b_primary"):
    print(token, end="", flush=True)

# Works with ModelSet and ModelHandle too!
group = client.use(["qwen3_vl_4b_primary", "qwen3_vl_8b_thinking"])
coupled = group.chat_coupled("Compare Rust and Python memory models.")
```

---

## 10. Error Handling

All SDK failures (missing socket, disabled module, HTTP error, invalid model path, unknown config key) raise `aiecosystem.AIEcosystemError`:

```python
from aiecosystem import AIEcosystemError, Brain

try:
    brain = Brain()
    print(brain.chat("hi").text)
except AIEcosystemError as err:
    print("Brain error:", err)
```
