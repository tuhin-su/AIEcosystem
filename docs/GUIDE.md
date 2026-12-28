# AIEcosystem Brain Operator Guide

AIEcosystem is a background local inference engine communicating over a local Unix domain socket (`data/brain.sock`). Calling clients keep conversation state, memory, permissions, tools, and user-facing interaction.

## Install as a User Service

The application runs as UID:GID `1000:1000`. `make install` installs the 3 binaries (`aieco`, `aieco-brain`, `aieco-setup`) and all models into `/opt/aiecosystem`, builds the pinned OCR-specific llama.cpp runtime if needed, and prepares the native ONNX Runtime library.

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

`make status` reports every registered model, its runtime backend, asset presence, active model, and IPC socket path (`data/brain.sock`). `make stop` and `make start` control the user service.

## Unix IPC Socket

The `aieco-brain` daemon listens on `data/brain.sock` (`0600` permissions) for JSON-line requests (`ps`, `topology`, `loras`, `chat`, `ocr`, `embed`, `generate_image`, `upscale`, `segment`, `features`, `soul_*`, `logs_*`, `pull`, `minmap`, `reload`, `debug_stream`).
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
