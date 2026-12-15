# AIEcosystem Developer Guide

Welcome to the **AIEcosystem** Developer Guide. This document covers the system architecture, multi-binary runtime, hardware placement engine, internal brain delegation protocol, configuration schema, packaging specification, and extension workflows.

Related references:
- [README](../README.md) — Quickstart and project overview
- [Python SDK Reference](PYTHON_SDK.md) — Pure-stdlib Python SDK (`Brain`, `ModelSet`, `APIClient`)
- [Runtime Architecture](ARCHITECTURE.md) — Component summary and network boundaries
- [Brain Structure Graph](BRAIN_STRUCTURE.md) — Visual architecture diagram and module map
- [Operator Guide](GUIDE.md) & [Agent Backend Setup](AGENT_BACKEND.md)

---

## 1. System Architecture

AIEcosystem is designed as a **hardware-adaptive, multi-binary local inference engine** with a hard-coupled internal brain and strict isolation between local runtime control and network APIs.

```mermaid
flowchart TB
    subgraph Clients["Client Surfaces"]
        PyDirect["Python SDK (Brain / ModelSet)"]
        PyHttp["Python SDK (APIClient)"]
        Rest["External OpenAI / Ollama Clients"]
        Cli["aieco CLI & Config TUI"]
    end

    subgraph Binaries["Multi-Binary Execution Layer"]
        Launcher["aieco (CLI / Launcher / TUI)"]
        ApiBin["aieco-api (HTTP :7878 + Brain)"]
        BrainBin["aieco-brain (Standalone Brain + Unix IPC)"]
        SetupBin["aieco-setup (Runtimes & Service Unit)"]
    end

    subgraph Core["ModelSupervisor Core (src/runtime/)"]
        Gate["Module & Capability Gates (brain.*)"]
        IntBrain["Internal Brain Loop (allowed_models, max_hops, zero-copy)"]
        Planner["3-Slot Hardware Placement Planner"]
    end

    subgraph Slots["Execution Backends"]
        GPU1["PrimaryGpu :18081 (operation_gate)"]
        GPU2["SecondaryGpu :18083 (VRAM partition, scaled -ngl)"]
        RAM["FastRamSlot :18082 (cpu_gate, -dev none -ngl 0)"]
        SD["stable-diffusion.cpp (sd-cli)"]
        ONNX["ONNX Runtime (src/onnx.rs, in-process)"]
    end

    PyDirect -->|"AF_UNIX data/brain.sock (0600)"| BrainBin
    PyHttp -->|"HTTP :7878 + Bearer Token"| ApiBin
    Rest -->|"HTTP :7878 + Bearer Token"| ApiBin
    Cli --> Launcher
    Launcher -->|"api.enabled = false"| BrainBin
    Launcher -->|"api.enabled = true"| ApiBin
    Launcher -->|"setup commands"| SetupBin

    ApiBin --> Core
    BrainBin --> Core
    Core --> Gate --> IntBrain --> Planner
    Planner --> GPU1
    Planner --> GPU2
    Planner --> RAM
    IntBrain --> SD
    IntBrain --> ONNX
```

---

## 2. Multi-Binary Design

Each responsibility is compiled into a focused binary sharing the core `aiecosystem` library ([src/lib.rs](file:///home/nic/AIEcosystem/src/lib.rs)):

| Binary | Source | Purpose | Loaded Subsystems |
| :--- | :--- | :--- | :--- |
| `aieco` | [src/main.rs](file:///home/nic/AIEcosystem/src/main.rs) | CLI, config TUI, `enable`/`disable`, `--register`, `.xz` export/import, `ls`/`ps`/`debug`, completions, and `serve` launcher | Thin CLI + launcher (`exec`s `aieco-brain`, `aieco-api`, or `aieco-setup`) |
| `aieco-brain` | [src/bin/aieco_brain.rs](file:///home/nic/AIEcosystem/src/bin/aieco_brain.rs) | Standalone Brain daemon + `data/brain.sock` (`0600`) Unix IPC | `config`, `hardware`, `runtime`, `onnx`, `security` (no HTTP/Axum) |
| `aieco-api` | [src/bin/aieco_api.rs](file:///home/nic/AIEcosystem/src/bin/aieco_api.rs) | HTTP REST server (`ApiServer`) + Brain core | `communicator`, `config`, `hardware`, `runtime`, `onnx`, `security` |
| `aieco-setup` | [src/bin/aieco_setup.rs](file:///home/nic/AIEcosystem/src/bin/aieco_setup.rs) | Runtime builder and systemd unit installer | `setup`, `config`, `security` (no ONNX/Axum/runtime) |

### Launcher Dispatch (`aieco serve`)
When `aieco serve` starts, it reads `config/config.json`:
1. `brain.enabled = false` and `api.enabled = false`: exits cleanly with status `0`.
2. `brain.enabled = true` and `api.enabled = false`: `exec`s `aieco-brain` (zero HTTP code loaded).
3. `api.enabled = true`: `exec`s `aieco-api` (serves HTTP; if `brain.enabled = false`, returns `503 brain_disabled` on inference routes).

---

## 3. Codebase Organization (Single-Class-Per-File)

- **`src/config/`**
  - `engine/`: `EngineConfig`, `ApiConfig`, `BrainModulesConfig`
  - `models/`: `ModelConfigOverride`, `ModelProfile`
- **`src/hardware/`**
  - `enums/`: `GpuVendor`, `AllocationMode`
  - `models/`: `GpuDevice`, `ModelFitAssessment`
  - `telemetry/`: `LiveGpuTelemetry`, `GamingStatus`
- **`src/runtime/`**
  - `enums/`: `PlacementTarget`, `OpenAiChatResponse`
  - `brain/`: `InternalDelegationRequest`, prompt builder & zero-copy slicing helpers
  - `manifest/`: `ManifestFile`, `ManifestModel`
  - `lifecycle/`: `ManagedChild`, `EphemeralServerHandle`, `OwnedInferenceGuard`, `OwnedChatLease`
  - `media/`: `ImageGenerationResult`, `ImageUpscaleResult`
  - `telemetry/`: `EngineRuntimeStatus`, `LiveDebugEvent`, `LiveProcessEntry`, `LivePsSnapshot`
  - `mod.rs`: `ModelSupervisor` orchestrator
- **`src/communicator/`**
  - `server/`: `ApiServer`, `ApiState`
  - `mod.rs`: OpenAI (`/v1/*`) and Ollama (`/api/*`) route handlers
- **`python/aiecosystem/`**
  - `brain.py`, `unix_transport.py`, `models.py`, `components.py`, `types.py`, `api_client.py`, `__init__.py`

---

## 4. Hardware Placement & 3-Slot Engine

`ModelSupervisor::plan_model_placement_with_vram` ([src/runtime/mod.rs](file:///home/nic/AIEcosystem/src/runtime/mod.rs)) routes each inference call without evicting active models unnecessarily:

| Slot | Port | Gate | When Selected |
| :--- | :--- | :--- | :--- |
| `PrimaryGpu` | `18081` | `operation_gate` | Configured/active primary model, or when `gpu_proc` is empty |
| `SecondaryGpu` | `18083` | `operation_gate` | Non-primary GPU model when `live_free_vram - 512 MiB >= 1024 MiB` (scales `-ngl` to remaining budget) |
| `FastRamSlot` | `18082` | `cpu_gate` | `device = "cpu"`, `gpu_layers = 0`, `embeddings`, Gaming Mode, or automatic fallback when remaining VRAM `< 1024 MiB` |
| `ExternalRemote` | HTTPS (`rustls`) | *(none — concurrent)* | External provider models (`backend = "external"`): `0 MiB` local VRAM/RAM; never evicts loaded GPU/RAM models |

### Lifecycle & Gaming Safety
- **Idle unload:** `poll_lifecycle_tick` (every `3s`) checks `should_idle_unload_now()`, acquires both `operation_gate.try_lock()` and `cpu_gate.try_lock()`, and unloads idle processes after `idle_unload_secs` (`180s` default).
- **Gaming Mode:** When non-engine GPU workloads or known game processes exceed `gaming_vram_trigger_mib`, `unload_gpu_slots()` evicts `PrimaryGpu` and `SecondaryGpu` (`0 MiB` VRAM load) while leaving `FastRamSlot` (`cpu_proc`) untouched.
- **Dead-child fast-fail:** `wait_server_ready` monitors `try_wait()` across all 3 slots (`18081`, `18082`, `18083`) so crashed startups fail immediately instead of waiting for timeout.

---

## 5. Hard-Coupled Internal Brain Protocol

Inside `ModelSupervisor::openai_chat_completions`:
1. **Zero-copy context management:** `messages` is moved out of `payload` via `std::mem::take`, and multimodal `data:image/...;base64,...` URLs are passed as zero-copy `Cow<'a, str>` slices.
2. **Self- & Peer-Awareness (`[AIECO_INTERNAL_BRAIN]`):** Injects the host hardware envelope and every enabled peer model's ID, capabilities, VRAM/RAM footprint, context limit, and parameter schema.
3. **Pin-Point Scoping (`allowed_models` & `max_hops`):**
   - Requests may pass `"allowed_models": ["id1", ...]` and `"max_hops": 1..=8` (default `4`).
   - Both the system catalog and runtime delegation enforcement restrict peer calls strictly to `allowed_models`.
4. **Delegation Syntax:**
   - Single call: `<aieco_delegate>{"model":"<id_or_capability>","prompt":"..."}</aieco_delegate>`
   - Multi-peer batch: `<aieco_delegate>[{"model":"..."},{"model":"..."}]</aieco_delegate>`
5. **In-Process Dispatch:** `execute_internal_delegation` calls `run_single_chat_completion`, `embed_texts`, `generate_image`, `upscale_image`, or `run_onnx_task` directly in Rust, recording `aieco_delegation_chain` on the response.

---

## 6. Configuration Schema (`config/config.json`)

```json
{
  "brain": {
    "enabled": true,
    "internal_brain": true,
    "external": true,
    "chat": true,
    "vision": true,
    "ocr": true,
    "embeddings": true,
    "image_generation": true,
    "upscale": true,
    "segmentation": true,
    "visual_features": true
  },
  "api": {
    "enabled": true,
    "openai_enabled": true,
    "ollama_enabled": true,
    "http_bind": "127.0.0.1:7878",
    "token_file": "data/api-token"
  },
  "data_dir": "data",
  "manifest_path": "models/manifest.toml",
  "hardware_profile_path": "config/hardware_profile.toml",
  "single_model_mode": false
}
```

### Live Management Tools
- **Interactive TUI:** `aieco config` (scrolls across all boolean switches and `model:<id>` entries).
- **Direct CLI toggles:** `aieco enable <key>` / `aieco disable <key>` (supports `all`, `brain.all`, `api.all`, `model:<id>`).
- **Live reload without restart (module flags):** `POST /v1/config/reload` (HTTP) or `{"action":"reload"}` (`data/brain.sock`).
- **Double-Tab autocompletion:** `aieco completions install` installs `~/.local/share/bash-completion/completions/aieco`.

---

## 7. Model Registration & `.xz` Bundles

### Auto-Scanning Registration (`aieco --register <path>`)
`scan_model_path` ([src/model_package.rs](file:///home/nic/AIEcosystem/src/model_package.rs)) inspects files or directories:
- **`.gguf`:** Auto-pairs sibling `mmproj*.gguf` (`vision`), infers `llama_ocr2` (`ocr`), `embeddings` (`nomic`/`embed`/`bge`), `thinking`, or `chat`.
- **`.onnx`:** Infers `onnx` backend (`segmentation` for `sam`/`seg`, `visual_features` otherwise).
- **`.safetensors` / `.ckpt` / `.pth` / Diffusers dirs (`model_index.json`):** Infers `stable_diffusion` (`upscale` or `image_generation`).

### Portable `.xz` Bundles (`export-model` / `import-model`)
- `aieco export-model <id> [--output <file.xz>] [--set-primary]` stages weights + `profile.json` under `data/.tmp/` and compresses with multi-threaded `tar -cJf` (`XZ_OPT=-T0`).
- `aieco import-model <bundle.xz> [--id <id>] [--primary]` accepts **only `.xz` archives**, validates all bundle paths against absolute/parent-directory traversal (`safe_bundle_join`), extracts weights into `models/imported/<id>/`, and registers `models.<id>` in `config/config.json`.

### External Model Providers (`aieco external` / `--register <provider>`)
- Supported presets ([src/config/enums/external_provider_kind.rs](file:///home/nic/AIEcosystem/src/config/enums/external_provider_kind.rs)): `nvidia` (NIM), `openrouter`, `anthropic` (Messages API), `google` (Gemini `v1beta`), `openai`, `groq`, `together`, `deepseek`, `mistral`, and `custom_openai`.
- Protocol adapters ([src/runtime/external/](file:///home/nic/AIEcosystem/src/runtime/external/)) normalize Anthropic and Gemini requests/responses (including SSE streaming) back into standard OpenAI JSON/SSE so Brain delegation works identically across local and remote models.
- Credentials resolve with precedence: custom `api_key_env` -> provider env var (`NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`) -> `config/secrets.json` (`0600`, managed by `SecretStore` and stripped from `.xz` exports).
- Management commands: `aieco --register external` (or `aieco external add <provider>`), `aieco external list`, `aieco external models <provider>`, `aieco external test <id>`, and `aieco external remove <id>`. Toggle globally via `aieco disable brain.external`.

---

## 8. Unix Socket IPC Protocol (`data/brain.sock`)

When `api.enabled = false` (`aieco-brain`), clients connect over `AF_UNIX` (`0600`) using newline-delimited JSON:

| Action | Request Example | Response |
| :--- | :--- | :--- |
| `ps` | `{"action":"ps"}` | `{"ok":true,"ps":{...}}` |
| `topology` | `{"action":"topology"}` | `{"ok":true,"topology":{...}}` |
| `reload` | `{"action":"reload"}` | `{"ok":true,"brain":{...}}` |
| `chat` | `{"action":"chat","model":"...","payload":{"messages":[...]}}` | `{"ok":true,"response":{...}}` |
| `embed` | `{"action":"embed","inputs":["a","b"]}` | `{"ok":true,"response":{"embeddings":...}}` |
| `generate_image` | `{"action":"generate_image","prompt":"...","width":512,"height":512}` | `{"ok":true,"output_path":"...","bytes":...}` |
| `upscale` | `{"action":"upscale","image":"<b64>","target_8k":false}` | `{"ok":true,"output_path":"...","output_size":[...]}` |
| `segment` / `features` | `{"action":"segment","image":"<b64>","point":[10,20]}` | `{"ok":true,"response":{...}}` |
| `debug_stream` | `{"action":"debug_stream"}` | Continuous stream of `{"event":"tick"\|"trace","data":{...}}` lines |

---

## 9. Security Model & Build Verification

### Identity & Sandbox Boundaries
- [src/security.rs](file:///home/nic/AIEcosystem/src/security.rs) requires real, effective, and saved UID/GID to be `1000:1000` and enables Linux `PR_SET_NO_NEW_PRIVS`.
- `data/api-token`, `data/brain.sock`, and `config/secrets.json` are created with mode `0600`.
- All supervised `llama-server` child processes bind strictly to `127.0.0.1`.

### Build & Test Commands
```bash
# Check all 4 binaries + library
cargo check --all-targets

# Run Rust test suite
cargo test

# Run Python SDK test suite
make python-test

# Full release build & installation (+ Python package registration)
make build
make install
```
