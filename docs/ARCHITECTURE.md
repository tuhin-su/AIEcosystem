# AIEcosystem Brain Runtime

## Components

| Component | Role |
| --- | --- |
| `src/main.rs` | Starts the model supervisor and HTTP API server, and exposes service, status, and runtime setup commands. |
| `src/config.rs` | Loads engine config (`config.json`) and creates a 256-bit, owner-only API bearer token (`data/api-token`). |
| `src/communicator/mod.rs` | Serves OpenAI-compatible (`/v1/*`) and Ollama-compatible (`/api/*`) HTTP REST APIs. |
| `src/runtime/mod.rs` | Routes chat, embeddings, image generation, 4x/8K upscaling, and ONNX inference; manages one serialized accelerator gate and GPU/RAM placement. |
| `src/onnx.rs` | Runs CPSAM and DINOv2 through the Rust `ort` binding and the bundled ONNX Runtime shared library. |
| `src/setup.rs` | Downloads native runtime assets, builds the patched C++ OCR runtime, and prepares installation and user-service files. |
| `src/hardware.rs` | Probes CPU, memory, and GPU capabilities used by model placement and VRAM-aware operation. |
| `src/security.rs` | Requires the master user identity and enables `no_new_privs`. |

## Request Flow

1. Clients connect to `http://127.0.0.1:7878/v1/...` (OpenAI) or `http://127.0.0.1:7878/api/...` (Ollama) with `Authorization: Bearer …`.
2. Requests target a specific capability endpoint or model ID (`llama.cpp` for chat/vision/OCR/embeddings, `stable-diffusion.cpp` for FLUX generation & 4x/8K ESRGAN upscaling, ONNX Runtime for CPSAM & DINOv2).
3. **Hard-Bound Internal Brain (`ModelSupervisor`):** Any chat model can autonomously invoke any other available local model in-process (via `<aieco_delegate>{...}</aieco_delegate>`) without external HTTP/API round-trips, passing prompts, images, or embeddings directly in-process across `llama.cpp`, `stable-diffusion.cpp`, and ONNX Runtime.
4. The model supervisor serializes heavy operations and avoids overlapping accelerator loads.
5. AIEcosystem retains no conversation history across requests and executes no external tool calls.

## Network and Identity Boundaries

- The API server binds to `127.0.0.1:7878` by default.
- A generated bearer token is stored in `data/api-token` with mode `0600`; `AIECO_API_TOKEN` can provide an externally managed token instead.
- All endpoints require Bearer auth; supervised `llama-server` children listen only on loopback.
- The engine refuses to run unless its real, effective, and saved UID/GID are `1000:1000`; Linux `no_new_privs` is inherited by model processes.
