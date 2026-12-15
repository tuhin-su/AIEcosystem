# AIEcosystem Brain Operator Guide

AIEcosystem is a background local inference engine exposing OpenAI (`/v1/*`) and Ollama (`/api/*`) HTTP REST APIs. Calling clients keep conversation state, memory, permissions, tools, and user-facing interaction.

## Install as a User Service

The application runs as UID:GID `1000:1000`. `make install` installs the 4 binaries (`aieco`, `aieco-brain`, `aieco-api`, `aieco-setup`) and all models into `/opt/aiecosystem`, builds the pinned OCR-specific llama.cpp runtime if needed, and prepares the native ONNX Runtime library.

```bash
make build
make install
make install-service
systemctl --user status aiecosystem.service
journalctl --user -u aiecosystem.service -f
```

To run in a foreground terminal instead:

```bash
make run
```

`make status` reports every registered model, its runtime backend, asset presence, active model, API URLs, and token path. `make stop` and `make start` control the user service.

## API Endpoints

The engine listens at `http://127.0.0.1:7878` and creates a 256-bit bearer token at `data/api-token` on first launch (override via `AIECO_API_TOKEN`):

- **OpenAI-compatible:** `/v1/models`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/images/generations`, `/v1/images/upscale`, `/v1/images/segment`, `/v1/images/features`, `/v1/ps`, `/v1/brain/topology`, `/v1/config/reload`, `/v1/debug/stream`
- **Ollama-compatible:** `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/images/generate`, `/api/upscale`, `/api/images/segment`, `/api/images/features`
- **Standalone Brain Unix IPC (`api.enabled = false`):** `data/brain.sock` (`0600`) for `ps`, `topology`, `reload`, `chat`, and `debug_stream`.

## Configuration and Model Registration

`config/config.json` contains:

- `brain.*` (`enabled`, `internal_brain`, `chat`, `vision`, `ocr`, `embeddings`, `image_generation`, `upscale`, `segmentation`, `visual_features`)
- `api.*` (`enabled`, `openai_enabled`, `ollama_enabled`, `http_bind`, `token_file`)
- `data_dir`, `manifest_path`, `hardware_profile_path`
- `single_model_mode` (set `true` to run only the primary model)
- optional `primary_model`, `disabled_models`, `enabled_models`, and `models` overrides

Manage settings and models via CLI:
- `aieco config` (or `aieco enable <key>` / `aieco disable <key>`)
- `aieco --register <path>` (auto-scans GGUF, ONNX, Safetensors, Diffusers)
- `aieco export-model <id>` / `aieco import-model <bundle.xz>` (`.xz` weights + metadata bundles)
- `aieco completions install` (double-Tab shell completion)

The engine writes a hardware profile and API token (`data/api-token`). It does not create assistant memories, user registries, schedules, plugin state, or conversation logs.
