# AIEcosystem Brain Operator Guide

AIEcosystem is a background model engine for OpenClaw. It does inference and exposes one MCP tool. OpenClaw keeps the conversation, memory, permissions, tools, plugins, and all user-facing interaction.

## Install as a User Service

The application runs as `master` (UID:GID `1000:1000`). `make install` uses `sudo` to copy the application and all models into `/opt/aiecosystem`, build the pinned OCR-specific llama.cpp runtime, and prepare the native ONNX Runtime library; the installed tree is then owned by `master`. First install needs Git, CMake, `tar`, a C++ compiler, and network access. The systemd unit is a user unit and runs without root.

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

`make status` reports every registered model, its runtime backend, asset presence, the active model, MCP address, and token path. `make stop` and `make start` control the user service.

## Connect OpenClaw

The engine listens at `http://127.0.0.1:7878/mcp` (MCP) and `http://127.0.0.1:7878/v1` (OpenAI-compatible `/v1/models`, `/v1/chat/completions`, `/v1/embeddings`). It creates a bearer token at `data/mcp-token` on first launch. The installed configuration keeps that token under the project checkout's `data` directory so it survives reinstalling the executable.

Add both the primary provider (`models.providers.aieco`) and the MCP server (`mcp.servers.aiecoBrain`) to OpenClaw's gateway configuration:

```js
agents: {
  defaults: {
    model: {
      primary: "aieco/qwen3_vl_4b_primary",
    },
  },
},
models: {
  providers: {
    aieco: {
      baseUrl: "http://127.0.0.1:7878/v1",
      api: "openai-completions",
      apiKey: "${AIECO_MCP_TOKEN}",
      models: [
        {
          id: "qwen3_vl_4b_primary",
          name: "Qwen3-VL 4B Primary",
          reasoning: false,
          input: ["text", "image"],
          contextWindow: 65536,
          maxTokens: 8192,
        },
      ],
    },
  },
},
mcp: {
  servers: {
    aiecoBrain: {
      url: "http://127.0.0.1:7878/mcp",
      transport: "streamable-http",
      headers: {
        Authorization: "Bearer ${AIECO_MCP_TOKEN}",
      },
      requestTimeoutMs: 600000,
    },
  },
}
```

Set `AIECO_MCP_TOKEN` in the environment inherited by the OpenClaw gateway to the value in the token file. Then discover the endpoint and its tool:

```bash
openclaw mcp doctor aiecoBrain --probe
```

The server publishes only `brain_chat`. The `operation` field routes to chat, vision, OCR, embeddings, image generation, segmentation, or feature extraction. Use `auto` for normal OpenClaw routing. The tool is stateless; OpenClaw should include relevant prior messages in each call.

## Configuration and State

`config/config.json` contains:

- `mcp.enabled`, `mcp.http_bind`, and `mcp.token_file`
- `data_dir`
- `manifest_path`
- `hardware_profile_path`
- `single_model_mode` (set `true` to run only the primary model)
- optional `primary_model`, `disabled_models`, `enabled_models`, and `models` overrides to disable or change models without editing `models/manifest.toml`

You can also disable any non-primary model in `models/manifest.toml` with `enabled = false`, remove non-primary entries, or change `lifecycle.primary_model` and model paths. Minimal setups require only the primary chat model and `llama.cpp`; `make run` and `make install` skip optional OCR/ONNX runtime builds when no enabled model uses those backends.

The engine writes a hardware profile and MCP token. It does not create assistant memories, user registries, schedules, plugin state, or conversation logs.

The source checkout keeps the model manifest and local assets:

```text
config/config.json
config/hardware_profile.toml
data/mcp-token
models/manifest.toml
models/brain/
runtimes/llama.cpp/
```

The `/opt` install includes the model assets in `models/`, `runtimes/llama.cpp`, `runtimes/stable-diffusion.cpp`, the patched OCR runtime, and the native ONNX Runtime shared library. The Rust engine calls ONNX Runtime directly for CPSAM and DINOv2, with no virtual environment or external inference worker. For a source checkout, `make run` builds the OCR runtime and prepares the ONNX Runtime library. Those setup commands are implemented in the Rust CLI; C++ compiler, CMake, Git, and `tar` are used only to build or unpack native dependencies.

## MCP Tool

`brain_chat` accepts:

```json
{
  "operation": "chat",
  "messages": [
    {"role": "system", "content": "Answer with concise technical detail."},
    {"role": "user", "content": "Explain this design: ..."}
  ],
  "model": "qwen3_vl_4b_primary",
  "temperature": 0.7,
  "max_tokens": 2048
}
```

Only `system`, `user`, and `assistant` message roles are accepted. Each message is limited to 100,000 bytes; one request can contain at most 64 messages and request up to 8,192 output tokens. Model ids are drawn from the active manifest.

For image inputs, pass `image: {"mime_type":"image/png", "data":"<base64>"}`. Use `operation: "vision"` to understand the image, `ocr` to read text, `segment` to receive a mask, and `visual_features` to receive a normalized feature vector. For text embeddings, use `operation: "embed"` and `input` as a string or list. Set `input_type` to `query` or `document` for retrieval; the brain adds Nomic's task prefix. For image generation, use `operation: "image_generate"` and a `prompt`; the generated PNG is both returned as MCP image content and saved in `data/generated/`.

The MCP server exposes no shell, file, web, browser, desktop, memory, scheduler, plugin, or subagent operations. OpenClaw provides those features and decides when to call the local model.
