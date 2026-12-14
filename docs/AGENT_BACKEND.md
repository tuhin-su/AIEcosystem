# Setting Up AIEcosystem as an API Backend

This guide covers running AIEcosystem as a local OpenAI-compatible (`/v1/*`) and Ollama-compatible (`/api/*`) inference server.

## 1. File Map

| File | Purpose |
| --- | --- |
| [config/config.json](file:///home/master/Projects/AIEcosystem/config/config.json) | API listener (`api.http_bind`), paths, and model overrides. |
| [models/manifest.toml](file:///home/master/Projects/AIEcosystem/models/manifest.toml) | Model registry, runtime binary paths, context size, GPU/RAM placement, and capabilities. |
| [config/hardware_profile.toml](file:///home/master/Projects/AIEcosystem/config/hardware_profile.toml) | Auto-probed CPU, RAM, and GPU profile. |
| `data/api-token` | Auto-generated 256-bit bearer token (`0600`) used for all `/v1/*` and `/api/*` endpoints. |

## 2. Endpoints (`Authorization: Bearer <token>`)

### OpenAI-Compatible (`/v1/*`)
- `GET /v1/models`
- `POST /v1/chat/completions` (chat, vision, OCR via `unlimited_ocr_2`, SSE streaming)
- `POST /v1/embeddings` (`nomic_embed`)
- `POST /v1/images/generations` (`flux_3_klein`)
- `POST /v1/images/upscale` (`ultrasharp_upscale`, up to 8K)
- `POST /v1/images/segment` (`cpsam_segmentation`)
- `POST /v1/images/features` (`dinov2_features`)
- `GET /v1/ps`, `GET /v1/debug/stream`

### Ollama-Compatible (`/api/*`)
- `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`
- `POST /api/chat` (supports `images: [...]`, `think`, `stream`, `options`)
- `POST /api/generate` (supports `prompt`, `system`, `images`, `think`, `stream`, `options`)
- `POST /api/embed`, `POST /api/embeddings`
- `POST /api/images/generate`, `POST /api/upscale`, `POST /api/images/segment`, `POST /api/images/features`
