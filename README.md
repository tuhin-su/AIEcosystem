# AIEcosystem Brain

AIEcosystem is a local multi-model runtime for OpenClaw. It exposes one authenticated MCP tool, `brain_chat`, over Streamable HTTP. That single entry point routes chat, image understanding, OCR, embeddings, image generation, segmentation, and visual feature extraction to the matching local model. OpenClaw owns conversation history, memory, tools, plugins, browser and computer actions, and user interaction.

AIEcosystem does not run an assistant loop or provide chat UI, built-in tools, plugins, skills, schedules, persistent conversation memory, web access, or desktop control. The MCP tool runs local model inference and returns results; OpenClaw remains the agent and action layer.

## Runtime

- Chat, vision, OCR, and embeddings run through the bundled `llama-server` runtime.
- Image generation uses bundled `stable-diffusion.cpp`; CPSAM segmentation and DINOv2 feature extraction use ONNX Runtime.
- The manifest registers eight models and their capabilities. One inference task at a time uses the accelerator to avoid model VRAM collisions.
- The default chat model is `qwen3_vl_4b_primary`; larger reasoning and specialist models are selected only when needed.
- Engine-owned inference and setup logic is Rust. Model runtimes are native C++/C binaries and shared libraries; the project has no interpreter-based model worker or setup script.
- The HTTP service listens on `127.0.0.1:7878` by default and exposes `POST /mcp` (MCP `brain_chat`) plus OpenAI-compatible `GET /v1/models`, `POST /v1/chat/completions`, and `POST /v1/embeddings`.
- The first launch creates a 256-bit bearer token at `data/mcp-token`, with owner-only file permissions.
- The process requires `master` (UID:GID `1000:1000`) and sets Linux `no_new_privs`.
- The engine is stateless. OpenClaw must pass relevant context in every `brain_chat` call.

Model weights are downloaded manually and excluded from Git. See [`models/README.md`](models/README.md) for exact model filenames, folder layout, and which features require each model.

## Build and Run

Build and run the background engine in the foreground:

```bash
make build
make run
```

The first `make run` downloads the native ONNX Runtime library and builds the patched OCR runtime. This requires network access, Git, CMake, `tar`, and a C++ compiler.

Install the engine and its active model/runtime assets under `/opt/aiecosystem`, then run it as a user service:

```bash
make install
make install-service
systemctl --user status aiecosystem.service
journalctl --user -u aiecosystem.service -f
```

`make install` copies every model in `models/`, llama.cpp, stable-diffusion.cpp, the patched llama.cpp runtime required by Unlimited OCR 2, and the native ONNX Runtime shared library under `/opt/aiecosystem`. Runtime setup and inference are implemented in Rust; C++ is used by the native model runtimes. First install needs network access, Git, CMake, `tar`, and a C++ compiler. The OCR build uses CUDA when the toolkit is present and falls back to CPU otherwise. The project checkout retains existing model files and user data.

## Connect OpenClaw

AIEcosystem can serve as both OpenClaw's **primary model provider** (OpenAI-compatible `/v1`) and its **local multi-model MCP tool** (`POST /mcp`). Keep the bearer token from `data/mcp-token` (`aieco status`) in `AIECO_MCP_TOKEN` for the OpenClaw gateway:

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

Verify the MCP server with:

```bash
openclaw mcp doctor aiecoBrain --probe
```

OpenClaw will discover one tool, `brain_chat`. Use `operation: "auto"` for ordinary requests, image understanding, OCR, embeddings, or image generation; specialized operations are also selectable. The engine cannot call OpenClaw tools; OpenClaw remains the only agent and action layer.

## Configuration

`config/config.json` configures the MCP listener, state directory, model manifest, hardware profile, and optional model selection overrides (`single_model_mode`, `primary_model`, `disabled_models`, `enabled_models`, and `models` overrides). Minimal installations require only one enabled primary chat model and its `llama.cpp` runtime; optional specialist models and runtimes can be disabled in config or omitted from `models/manifest.toml`. Set `mcp.enabled` to `false` to disable the listener. `mcp.http_bind` defaults to `127.0.0.1:7878`. `AIECO_MCP_TOKEN`, when set, overrides the token file.

See [the operator guide](docs/GUIDE.md), [agent backend setup](docs/AGENT_BACKEND.md), [MCP reference](docs/MCP.md), and [runtime architecture](docs/ARCHITECTURE.md).
