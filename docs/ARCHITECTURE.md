# AIEcosystem Brain Runtime

## Components

| Component | Role |
| --- | --- |
| `src/main.rs` | Starts the model supervisor and MCP listener, and exposes service, status, and native runtime setup commands. |
| `src/config.rs` | Loads the small engine config and creates a 256-bit, owner-only MCP bearer token. |
| `src/communicator/mod.rs` | Serves one Streamable HTTP MCP endpoint and one tool, `brain_chat`. |
| `src/runtime/mod.rs` | Routes chat, embeddings, image generation, and ONNX inference; manages one serialized model operation and GPU/RAM usage. |
| `src/onnx.rs` | Runs CPSAM and DINOv2 through the Rust `ort` binding and the bundled ONNX Runtime shared library. |
| `src/setup.rs` | Downloads native runtime assets, builds the patched C++ OCR runtime, and prepares installation and user-service files. |
| `src/hardware.rs` | Probes CPU, memory, and GPU capabilities used by model placement and VRAM-aware operation. |
| `src/security.rs` | Requires the master user identity and enables `no_new_privs`. |

## Request Flow

1. OpenClaw connects to `http://127.0.0.1:7878/mcp` with `Authorization: Bearer …`.
2. MCP initialization advertises one inference tool, `brain_chat`.
3. OpenClaw sends its selected context, operation, and any image/text payload.
4. The single MCP entry point routes the task to its registered local model: llama.cpp for chat, vision, OCR, and embeddings; stable-diffusion.cpp for image generation; ONNX Runtime for CPSAM and DINOv2.
5. The model supervisor serializes heavy operations and avoids overlapping accelerator loads. The result returns as text, JSON text, or MCP image content.
6. AIEcosystem retains no conversation history and does not execute any tool call from the model.

OpenClaw owns the agent loop, memory, tools, plugins, channels, user interaction, and action approval. MCP is the integration protocol here; AIEcosystem supplies the local inference tool.

## Model Runtime

The manifest registers eight models: three chat/reasoning models, Unlimited OCR 2, Nomic embeddings, FLUX 3 Klein, CPSAM segmentation, and DINOv2 visual features. FLUX reuses the primary Qwen3-VL 4B weights as its text encoder and the configured VAE. Chat and embeddings run through llama.cpp; OCR uses its model-specific patch because the current upstream runtime does not support that architecture. Image generation runs through stable-diffusion.cpp; ONNX tasks use CPUExecutionProvider. The primary chat model is loaded when the background service starts. GPU fit, available VRAM, and CPU/RAM fallback determine model placement. Image generation temporarily releases the managed llama model and reloads the primary model afterward. Automatic Gaming Mode monitoring unloads an idle model when VRAM needs to be reclaimed.

The installer copies all manifest models and native model runtimes, downloads the pinned CPU ONNX Runtime shared library, and builds the pinned OCR-specific llama.cpp runtime. Application setup and ONNX inference run in Rust. The first install therefore needs Git, CMake, `tar`, a C++ compiler, and network access; it does not install Python packages or create a virtual environment.

## Network and Identity Boundaries

- MCP binds to `127.0.0.1:7878` by default. Configure another bind only when remote access is intentional and protected by an appropriate network boundary.
- A generated bearer token is stored in `data/mcp-token` with mode `0600`; `AIECO_MCP_TOKEN` can provide an externally managed token instead.
- The AIEcosystem communicator exposes `/mcp`, `/v1/models`, `/v1/chat/completions`, and `/v1/embeddings` behind Bearer auth; it has no web UI, WebSocket, or admin routes. The supervised llama.cpp child has its own loopback-only inference port for internal model requests.
- The engine refuses to run unless its real, effective, and saved UID/GID are `1000:1000`; Linux `no_new_privs` is inherited by model processes.
