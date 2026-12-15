# AIEcosystem Brain Runtime

## Multi-Binary & Modular Components

| Component | Role |
| --- | --- |
| `src/main.rs` (`aieco`) | CLI & config-driven launcher (`serve` dispatches to `aieco-brain` or `aieco-api`, setup dispatches to `aieco-setup`), plus `config` TUI, `enable`/`disable`, `--register`, `.xz` `export-model`/`import-model`, `ls`, `ps`, `debug`, and `completions`. |
| `src/bin/aieco_brain.rs` (`aieco-brain`) | Standalone Brain core & lifecycle watchdog with local `data/brain.sock` (`0600`) Unix IPC when HTTP API is disabled (`api.enabled = false`). |
| `src/bin/aieco_api.rs` (`aieco-api`) | HTTP API server (`ApiServer`) + Brain core (`api.enabled = true`). |
| `src/bin/aieco_setup.rs` (`aieco-setup`) | Runtime builder and systemd/install tool (`build-ocr-runtime`, `prepare-onnx-runtime`, `prepare-install`, `write-service-unit`). |
| `src/config/` | Modular `EngineConfig`, `ApiConfig`, `BrainModulesConfig`, `ModelConfigOverride`, `ModelProfile`, and `data/api-token` management. |
| `src/communicator/` | `ApiServer` & `ApiState` serving OpenAI-compatible (`/v1/*`, `/v1/brain/topology`, `/v1/config/reload`) and Ollama-compatible (`/api/*`) REST/SSE APIs. |
| `src/runtime/` | `ModelSupervisor` with hard-coupled zero-copy internal brain delegation, 3-slot placement (`PrimaryGpu :18081`, `SecondaryGpu :18083`, `FastRamSlot :18082`), and module gating. |
| `src/hardware/` | Probes CPU, memory, and GPU capabilities used by model placement and VRAM-aware operation. |
| `src/onnx.rs` | Runs CPSAM and DINOv2 through the Rust `ort` binding and the bundled ONNX Runtime shared library. |
| `src/model_package.rs` | Auto-scans local model weights/diffusers (`--register`) and packages/imports `.xz` model bundles (weights + metadata). |
| `src/security.rs` | Requires UID/GID `1000:1000` and enables `no_new_privs`. |

## Request Flow

1. Clients connect to `http://127.0.0.1:7878/v1/...` (OpenAI) or `http://127.0.0.1:7878/api/...` (Ollama) with `Authorization: Bearer …` (or `data/brain.sock` when `api.enabled = false`).
2. Requests target a specific capability endpoint or model ID (`llama.cpp` for chat/vision/OCR/embeddings, `stable-diffusion.cpp` for FLUX generation & 4x/8K ESRGAN upscaling, ONNX Runtime for CPSAM & DINOv2).
3. **Hard-Bound Internal Brain (`ModelSupervisor`):** Any chat model can autonomously invoke any other enabled local model in-process (via `<aieco_delegate>{...}</aieco_delegate>`) using zero-copy memory handoff across `llama.cpp`, `stable-diffusion.cpp`, and ONNX Runtime.
4. The hardware planner keeps CPU/embedding/mini models in `FastRamSlot` (`18082`, `cpu_gate`), uses `SecondaryGpu` (`18083`) when free VRAM permits, and preserves GPU slots cleanly.
5. AIEcosystem retains no conversation history across requests and executes no external tool calls.

## Network and Identity Boundaries

- The API server binds to `127.0.0.1:7878` by default (can be disabled with `api.enabled = false`).
- A generated bearer token is stored in `data/api-token` with mode `0600`; `AIECO_API_TOKEN` can provide an externally managed token instead.
- All HTTP endpoints require Bearer auth; supervised `llama-server` children listen only on loopback.
- The engine refuses to run unless its real, effective, and saved UID/GID are `1000:1000`; Linux `no_new_privs` is inherited by model processes.
