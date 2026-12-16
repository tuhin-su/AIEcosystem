# Model Profiles & Capabilities (`PROFILE.md`)

Guide and schema for exporting, importing, and switching local model profiles (`.profile.md`, `.profile.json`, `.toml`) in AIEcosystem (`models/manifest.toml` + `config/config.json`).

---

## Installed Models & Capabilities

| Model ID | Capabilities | Backend | Context | Model File(s) |
| :--- | :--- | :--- | :--- | :--- |
| `qwen3_vl_4b_primary` | `chat`, `vision` | `llama` | `65536` | `models/brain/primary/Qwen3-VL-4B-Instruct-AD-Q4_K.gguf` + `mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` |
| `qwen3_vl_8b_thinking` | `chat`, `vision`, `thinking`, `deep_reasoning` | `llama` | `65536` | `models/brain/thinking/Qwen3-VL-8B-Thinking-abliterated-v1.Q4_K_M.gguf` + `Qwen3-VL-8B-Thinking-abliterated-v1.mmproj-Q8_0.gguf` |
| `qwen3_14b_heavy` | `chat`, `heavy_reasoning`, `coding`, `long_synthesis` | `llama` | `32768` | `models/brain/heavy/huihui-ai_Qwen3-14B-abliterated-Q4_K_M.gguf` |
| `unlimited_ocr_2` | `ocr`, `vision` | `llama_ocr2` | `8192` | `models/utils/ocr/Unlimited-OCR-2-BF16.gguf` + `mmproj-Unlimited-OCR-2-F16.gguf` |
| `nomic_embed` | `embeddings` | `llama` | `4096` | `models/utils/embedding/nomic-embed-text-v1.5.Q8_0.gguf` |
| `qwen25_vl_7b_encoder` | `text_encoder` | `stable_diffusion` | `—` | `models/utils/image_gen/text_encoder/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` + `Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf` |
| `qwen_image_edit` | `image_generation`, `image_editing`, `nsfw` | `stable_diffusion` | `—` | `models/utils/image_gen/diffusion/qwen-image-edit-2511-Q4_K_M.gguf` + `qwen_image_vae.safetensors` + `loras/` (21 on-demand LoRAs) |
| `cpsam_segmentation` | `segmentation` | `onnx` | `—` | `models/utils/segmentation/cpsam_fp16.onnx` |
| `dinov2_features` | `visual_features` | `onnx` | `—` | `models/utils/vision_features/DINOv2.onnx` |

---

## 1. Export a Model Profile (`profile.md` or `.profile.json`)

Export an existing registered model to Markdown (`profile.md`) or JSON (`.profile.json`):

```bash
# Export as Markdown (human-readable + fenced ModelProfile block)
aieco --home /opt/aiecosystem export-model qwen3_vl_4b_primary --output my_model.profile.md

# Export as JSON and mark it as preferred primary on import
aieco --home /opt/aiecosystem export-model qwen3_vl_8b_thinking --output qwen3_8b.profile.json --set-primary
```

Example `my_model.profile.md` format (supported directly by `aieco import-model`):

````markdown
# Model Profile: custom_qwen_ctf

```json
{
  "schema_version": 1,
  "id": "custom_qwen_ctf",
  "backend": "llama",
  "path": "/path/to/model.Q4_K_M.gguf",
  "mmproj_path": null,
  "purpose": "Custom local reasoning model",
  "tier": "on_demand",
  "capabilities": ["chat", "thinking"],
  "recommended_ctx": 32768,
  "gpu_layers": -1,
  "kv_in_ram": false,
  "kv_cache_type": "q4_0",
  "set_as_primary": true
}
```
````

*(You can also use a ```` ```toml ```` fenced block inside a `.md` profile instead of ```` ```json ````.)*

---

## 2. Import an Extra Model or Profile

### Option A: Import from a `profile.md` or `.profile.json`
```bash
# Import and set as the primary model for the system
aieco --home /opt/aiecosystem import-model my_model.profile.md --primary

# Copy weights into /opt/aiecosystem/models/imported/<id>/ instead of referencing external path
aieco --home /opt/aiecosystem import-model my_model.profile.md --copy --primary
```

### Option B: Import a Standalone `.gguf` (or `.onnx`) File Directly
```bash
aieco --home /opt/aiecosystem import-model ~/Downloads/my-model.Q4_K_M.gguf \
  --id my_custom_model \
  --capabilities chat,coding \
  --ctx 32768 \
  --kv-cache-type q4_0 \
  --copy \
  --primary
```

After importing into `/opt/aiecosystem/config/config.json`, restart the user service so the running endpoint picks up the new config:

```bash
systemctl --user restart aiecosystem.service
```

---

## 3. Switch the Configured Primary Model Anytime

```bash
aieco --home /opt/aiecosystem set-primary qwen3_vl_8b_thinking
systemctl --user restart aiecosystem.service
```

---

## 4. Dynamic Request-Level Primary Switching (No Restart Needed)

Whenever a `/v1/chat/completions` or MCP `brain_chat` request specifies an explicit `"model": "<id>"` (for example `"model": "qwen3_vl_8b_thinking"` or an imported `"model": "my_custom_model"`):
- AIEcosystem loads that requested model on demand onto the primary slot and **temporarily promotes it to act as the active primary model** (`"primary": true` in `/v1/models` and default routing for follow-up `"model": "primary"` / `brain_chat` calls).
- When idle exceeds `idle_unload_secs` (`180s` by default), the model unloads back to `0` VRAM/RAM and resets back to the configured primary.
