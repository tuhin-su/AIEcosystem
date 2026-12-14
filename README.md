# AIEcosystem Brain

AIEcosystem is a local multi-model inference engine with **OpenAI-compatible (`/v1/*`)** and **Ollama-compatible (`/api/*`)** REST APIs. It exposes local chat, vision, OCR, embeddings, FLUX image generation, 4x/8K ESRGAN upscaling, ONNX segmentation, and DINOv2 visual feature extraction through clean HTTP endpoints.

AIEcosystem does not run an assistant loop or provide chat UI, built-in tools, plugins, skills, schedules, persistent conversation memory, web access, or desktop control. Calling agents or scripts remain responsible for history and orchestration.

## Runtime

- Chat, vision, OCR, and embeddings run through the bundled `llama-server` runtime.
- Image generation (FLUX 3 Klein) and image upscaling (4x-UltraSharp up to 8K) use bundled `stable-diffusion.cpp`; CPSAM segmentation and DINOv2 feature extraction use ONNX Runtime.
- The manifest registers nine models and their capabilities. Heavyweight inference is serialized so one task at a time uses the GPU accelerator.
- Engine-owned inference and setup logic is Rust. Model runtimes are native C++/C binaries and shared libraries.
- The HTTP service listens on `127.0.0.1:7878` by default and exposes:
  - **OpenAI REST API (`/v1/*`):** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/embeddings`, `POST /v1/images/generations`, `POST /v1/images/upscale`, `POST /v1/images/segment`, `POST /v1/images/features`, `GET /v1/ps`, `GET /v1/debug/stream`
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

## Configuration

`config/config.json` configures the HTTP API listener (`api.enabled`, `api.http_bind`, `api.token_file`), state directory, model manifest, hardware profile, and optional model overrides (`single_model_mode`, `primary_model`, `disabled_models`, `enabled_models`, and `models`). `AIECO_API_TOKEN`, when set, overrides the token file.

See [the operator guide](docs/GUIDE.md), [agent backend setup](docs/AGENT_BACKEND.md), and [runtime architecture](docs/ARCHITECTURE.md).
