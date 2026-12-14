# OpenClaw MCP Integration

AIEcosystem does not include an agent tool hub. It is an inference backend that OpenClaw can call through MCP.

## Endpoints

- **MCP (Streamable HTTP):** `POST http://127.0.0.1:7878/mcp` (`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`; advertises `brain_chat`)
- **OpenAI-compatible Provider:** `GET /v1/models`, `POST /v1/chat/completions` (JSON and SSE `stream: true`, OpenAI tools & multimodal `image_url`), and `POST /v1/embeddings`
- **Authentication:** `Authorization: Bearer <token>` using `data/mcp-token` (mode `0600`) or `AIECO_MCP_TOKEN`

The server does not publish MCP resources, prompts, or computer/action tools.

## `brain_chat` — one model brain

Input example:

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

There is still only one MCP tool. When `operation` is `auto`, the primary model reads the latest request and recent conversation context, then either answers directly or returns a route to a registered specialist model. It can route deep-reasoning requests to the 8B model, heavy codebase work to the 14B model, attached images to vision/OCR/segmentation/features, text arrays to embeddings, and image-creation requests through the image chain. Routes are validated against the manifest; invalid plans fall back to the rule router. Set `operation` or `model` to bypass primary-model routing. The router uses the current prompt and supplied history; it does not retain routing corrections between requests. The available explicit operations are `chat`, `vision`, `ocr`, `embed`, `image_generate`, `segment`, and `visual_features`.

Example image input:

```json
{
  "operation": "vision",
  "messages": [{"role":"user", "content":"Describe the important details."}],
  "image": {"mime_type":"image/png", "data":"<base64 image bytes>"}
}
```

Use `operation: "ocr"` to read text, `operation: "embed"` with `input` as one string or a list of strings, `operation: "image_generate"` with `prompt`, or `operation: "segment"` / `"visual_features"` with an image. By default image generation chains `qwen3_vl_8b_thinking` (turns the request into a visual prompt) into `flux_3_klein` (generates the image). Set `enhance_prompt: false` to skip the thinking stage. The response includes the model-chain trace and the generated PNG bytes; generated files are also saved under `data/generated/`. Embeddings accept `input_type: "query" | "document" | "clustering" | "classification"`; the default `document` mode adds Nomic's `search_document:` prefix. Segmentation masks are returned as MCP image content.

The brain tool is stateless: OpenClaw must pass the conversation context the model needs. Heavy inference is serialized; specialist models replace the active llama model as needed. Unlimited OCR 2 uses a patched llama.cpp build; `make install` builds it from pinned upstream and patch revisions. DINOv2 and CPSAM use the isolated CPU ONNX Runtime. The tool does not retain chat history or call external tools.

Limits: up to 64 messages of 100,000 bytes each; images up to 8 MiB; embeddings accept 1–32 texts up to 100,000 bytes; chat output is limited to 1–8,192 tokens. Model selection defaults to the model configured for the requested operation.

## OpenClaw Configuration

OpenClaw's gateway accepts remote MCP definitions using Streamable HTTP and custom authorization headers. Example:

```js
mcp: {
  servers: {
    aiecoBrain: {
      url: "http://127.0.0.1:7878/mcp",
      transport: "streamable-http",
      headers: { Authorization: "Bearer ${AIECO_MCP_TOKEN}" },
      requestTimeoutMs: 600000,
    },
  },
}
```

Set `AIECO_MCP_TOKEN` in the OpenClaw gateway environment to the contents of the configured token file. Probe the configured server with:

```bash
openclaw mcp doctor aiecoBrain --probe
```

OpenClaw's current remote MCP configuration and transport options are documented in its [MCP configuration reference](https://docs.openclaw.ai/gateway/config-extensions) and [MCP connection guide](https://docs.openclaw.ai/tools/mcp).
