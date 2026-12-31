# AIEcosystem Brain Runtime

## Multi-Binary & Modular Components

| Component | Role |
| --- | --- |
| `src/main.rs` (`aieco`) | CLI & config-driven launcher (`serve` dispatches to `aieco-brain`, setup dispatches to `aieco-setup`), plus `config` TUI, `enable`/`disable`, `--register`, `.xz` `export-model`/`import-model`, `ls`, `ps`, `debug`, and `completions`. |
| `src/bin/aieco_brain.rs` (`aieco-brain`) | Standalone Brain core & lifecycle watchdog with local `data/brain.sock` (`0600`) Unix IPC. |
| `src/bin/aieco_setup.rs` (`aieco-setup`) | Runtime builder and systemd/install tool (`build-ocr-runtime`, `prepare-onnx-runtime`, `prepare-install`, `write-service-unit`). |
| `src/config/` | Modular `EngineConfig`, `BrainModulesConfig`, `ModelConfigOverride`, and `ModelProfile` management. |
| `src/runtime/` | `ModelSupervisor` with hard-coupled zero-copy internal brain delegation, 3-slot placement (`PrimaryGpu :18081`, `SecondaryGpu :18083`, `FastRamSlot :18082`), and module gating. |
| `src/hardware/` | Probes CPU, memory, and GPU capabilities used by model placement and VRAM-aware operation. |
| `src/live_ui.rs` & `src/markdown_term.rs` | Live-only `aieco debug` terminal inspector with Markdown rendering and model-load/request flow log (`ps`, `ls`, `debug`). |
| `src/onnx.rs` | Runs CPSAM and DINOv2 through the Rust `ort` binding and the bundled ONNX Runtime shared library. |
| `src/model_package.rs` | Auto-scans local model weights/diffusers (`--register`) and packages/imports `.xz` model bundles (weights + metadata). |
| `src/security.rs` | Requires UID/GID `1000:1000` and enables `no_new_privs`. |

## Request Flow

1. Clients connect to `data/brain.sock` (`0600` Unix domain socket) via `aieco` CLI or the Python SDK (`Brain`).
2. Requests target a specific capability endpoint or model ID (`llama.cpp` for chat/vision/OCR/embeddings, `stable-diffusion.cpp` for FLUX generation & 4x/8K ESRGAN upscaling, ONNX Runtime for CPSAM & DINOv2).
3. **Hard-Bound Internal Brain (`ModelSupervisor`):** Any chat model can autonomously invoke peer models in-process (sequentially or in parallel via `<aieco_delegate>[...]</aieco_delegate>`) and query KNN episodic memory / peer LoRAs / hardware state on demand via `<aieco_recall>{"query":"..."}</aieco_recall>`.
4. The hardware planner keeps CPU/embedding/mini models in `FastRamSlot` (`18082`, `cpu_gate`), uses `SecondaryGpu` (`18083`) when free VRAM permits, and preserves GPU slots cleanly.
5. AIEcosystem retains no conversation history across requests and executes no external tool calls.

## IPC and Identity Boundaries

- `aieco-brain` listens only on the local Unix domain socket `data/brain.sock` (`0600` permissions); no HTTP port is bound.
- All HTTP endpoints require Bearer auth; supervised `llama-server` children listen only on loopback.
- The engine refuses to run unless its real, effective, and saved UID/GID are `1000:1000`; Linux `no_new_privs` is inherited by model processes.
