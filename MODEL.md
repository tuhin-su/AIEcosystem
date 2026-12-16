# Active Brain Models

The authoritative model list is [`models/manifest.toml`](models/manifest.toml). Every model is routed through the same `brain_chat` MCP tool; `backend` and `capabilities` select the local inference runtime. Model binaries are downloaded manually and excluded from Git. See [`models/README.md`](models/README.md) for exact filenames, folder paths, and which features require each model.

| ID | Role | Model path | Default |
| --- | --- | --- | --- |
| `qwen3_vl_4b_primary` | General local inference | `models/brain/primary/Qwen3-VL-4B-Instruct-AD-Q4_K.gguf` plus its `mmproj` file | Yes |
| `qwen3_vl_8b_thinking` | Optional deeper reasoning | `models/brain/thinking/Qwen3-VL-8B-Thinking-abliterated-v1.Q4_K_M.gguf` plus its `mmproj` file | No |
| `qwen3_14b_heavy` | Optional larger text reasoning model | `models/brain/heavy/huihui-ai_Qwen3-14B-abliterated-Q4_K_M.gguf` | No |
| `unlimited_ocr_2` | OCR and document reading | `models/utils/ocr/Unlimited-OCR-2-BF16.gguf` plus its `mmproj` file | No |
| `nomic_embed` | Text embeddings | `models/utils/embedding/nomic-embed-text-v1.5.Q8_0.gguf` | No |
| `t5xxl_encoder` | Text encoder | `models/utils/image_gen/text_encoder/t5xxl_fp16.safetensors` | No |
| `flux1_kontext` | Image generation & reference editing | `models/utils/image_gen/diffusion/flux1-kontext-dev-Q4_K_M.gguf` with `clip_l.safetensors`, `t5xxl_encoder`, and `ae.safetensors` VAE | No |
| `ultrasharp_upscale` | Image upscaling (4x / 8K) | `models/utils/upscale/4x-UltraSharp.pth` | No |
| `cpsam_segmentation` | Image segmentation | `models/utils/segmentation/cpsam_fp16.onnx` | No |
| `dinov2_features` | Visual feature vectors | `models/utils/vision_features/DINOv2.onnx` | No |

llama.cpp runs language, vision, OCR, and embedding models. stable-diffusion.cpp runs FLUX.1-Kontext-dev (12B FLUX reference-editing and image generation using CLIP-L + T5-XXL) and 4x-UltraSharp ESRGAN upscaling. ONNX Runtime runs CPSAM and DINOv2 on CPU. `make install` copies all listed assets and the runtimes needed by the registry.
