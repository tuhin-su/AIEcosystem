# AIEcosystem Brain

AIEcosystem is a local multi-model inference engine with **OpenAI-compatible (`/v1/*`)** and **Ollama-compatible (`/api/*`)** REST APIs. It exposes local chat, vision, OCR, embeddings, FLUX image generation, 4x/8K ESRGAN upscaling, ONNX segmentation, and DINOv2 visual feature extraction through clean HTTP endpoints.

AIEcosystem does not run an assistant loop or provide chat UI, built-in tools, plugins, skills, schedules, persistent conversation memory, web access, or desktop control. Calling agents or scripts remain responsible for history and orchestration.

## Runtime

- Chat, vision, OCR, and embeddings run through the bundled `llama-server` runtime.
- Image generation (FLUX 3 Klein) and image upscaling (4x-UltraSharp up to 8K) use bundled `stable-diffusion.cpp`; CPSAM segmentation and DINOv2 feature extraction use ONNX Runtime.
- The manifest registers local models and their capabilities. A 3-slot hardware planner runs primary GPU inference (`18081`), a 2nd GPU VRAM partition (`18083`) when free VRAM permits, and a Fast RAM Slot (`18082`, `-dev none -ngl 0`) for CPU/embedding/offloaded models without evicting the primary GPU model.
- Any chat model can autonomously delegate subtasks (including parallel multi-peer batches) to enabled peer models in-process via `<aieco_delegate>`, and recall episodic memories, peer specs/LoRAs, or hardware state on demand via KNN `<aieco_recall>`.
- `aieco debug` provides a live-only (zero disk history) terminal inspector showing model loads/changes and Markdown-rendered `INPUT`, `THINKING`, and `OUTPUT` with compact `Context: input[N] system[M] brain[K]` sizing.
- Multi-binary architecture: `aieco` (CLI/TUI/launcher), `aieco-brain` (standalone Brain + `data/brain.sock` Unix IPC when `api.enabled = false`), `aieco-api` (HTTP API server), and `aieco-setup` (build/install tool).
- Engine-owned inference and setup logic is Rust. Model runtimes are native C++/C binaries and shared libraries.
- The HTTP service listens on `127.0.0.1:7878` by default (`api.enabled = true`) and exposes:
  - **OpenAI REST API (`/v1/*`):** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/embeddings`, `POST /v1/images/generations`, `POST /v1/images/upscale`, `POST /v1/images/segment`, `POST /v1/images/features`, `GET /v1/ps`, `GET /v1/brain/topology`, `POST /v1/config/reload`, `GET /v1/debug/stream`
  - **Ollama REST API (`/api/*`):** `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`, `POST /api/embed`, `POST /api/embeddings`, `POST /api/images/generate`, `POST /api/upscale`, `POST /api/images/segment`, `POST /api/images/features`
- The first launch creates a 256-bit bearer token at `data/api-token` (`0600`), overridable via `AIECO_API_TOKEN`.
- The process requires `master` (UID:GID `1000:1000`) and sets Linux `no_new_privs`.

Model weights are downloaded manually and excluded from Git. See [`models/README.md`](models/README.md) for exact model filenames, folder layout, and which features require each model.

## Build and Run

```bash
make build
make run
```

Install the engine and its active model/runtime assets under `/opt/aiecosystem`, then run it as a user service:

```bash
make install
make install-service
systemctl --user status aiecosystem.service
journalctl --user -u aiecosystem.service -f
```

## Connect via OpenAI or Ollama API

Keep the bearer token from `data/api-token` (`aieco status`) in `AIECO_API_TOKEN`:

```bash
TOKEN="$(cat /home/master/Projects/AIEcosystem/data/api-token)"

# OpenAI-compatible chat
curl -sS -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  http://127.0.0.1:7878/v1/chat/completions \
  -d '{"model":"qwen3_vl_4b_primary","messages":[{"role":"user","content":"Hello"}]}'

# Ollama-compatible chat
curl -sS -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  http://127.0.0.1:7878/api/chat \
  -d '{"model":"qwen3_vl_4b_primary","messages":[{"role":"user","content":"Hello"}]}'

# 4x / 8K Image Upscale
curl -sS -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  http://127.0.0.1:7878/api/upscale \
  -d '{"image":"<base64>","target_8k":true}'
```

## Configuration & Model Management

`config/config.json` configures modular Brain switches (`brain.enabled`, `brain.internal_brain`, `brain.chat`, `brain.vision`, `brain.ocr`, `brain.embeddings`, `brain.image_generation`, `brain.upscale`, `brain.segmentation`, `brain.visual_features`), API switches (`api.enabled`, `api.openai_enabled`, `api.ollama_enabled`, `api.http_bind`, `api.token_file`), and runtime options (`single_model_mode`, `primary_model`, `disabled_models`, `enabled_models`, `models`).

Useful CLI commands:
- `aieco config` — Interactive TUI to toggle Brain/API flags and individual models (`enable`/`disable <key>` also supported).
- `aieco --register <path>` — Auto-scan a model file/directory (GGUF, ONNX, Safetensors, Diffusers) and register it interactively.
- `aieco export-model <id>` / `aieco import-model <bundle.xz>` — Portable `.xz` archive export/import holding both weights and metadata.
- `aieco completions install` — Install double-Tab bash completion.

See [the developer guide](docs/DEVELOPER_GUIDE.md), [the Python SDK guide](docs/PYTHON_SDK.md), [the operator guide](docs/GUIDE.md), [agent backend setup](docs/AGENT_BACKEND.md), and [runtime architecture](docs/ARCHITECTURE.md).
