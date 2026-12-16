# AIEcosystem Python Examples

Zero-dependency Python 3 test suite covering every local inference capability and every model defined in [models/manifest.toml](../models/manifest.toml) over the OpenAI (`/v1/*`) and Ollama (`/api/*`) HTTP REST APIs.

## Models & Filenames

| Example | Capability | Model ID | Model File(s) |
| :--- | :--- | :--- | :--- |
| [01_models_status.py](01_models_status.py) | Model discovery (`/v1/models` & `/api/tags`) | All enabled models | `models/manifest.toml` + `config/config.json` |
| [02_primary_chat.py](02_primary_chat.py) | Primary chat + SSE streaming | `qwen3_vl_4b_primary` | `Qwen3-VL-4B-Instruct-AD-Q4_K.gguf` |
| [03_vision_chat.py](03_vision_chat.py) | Multimodal vision (OpenAI + Ollama) | `qwen3_vl_4b_primary` | `Qwen3-VL-4B-Instruct-AD-Q4_K.gguf` + `mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` |
| [04_deep_thinking.py](04_deep_thinking.py) | Deep thinking + request-named primary | `qwen3_vl_8b_thinking` | `Qwen3-VL-8B-Thinking-abliterated-v1.Q4_K_M.gguf` + `Qwen3-VL-8B-Thinking-abliterated-v1.mmproj-Q8_0.gguf` |
| [05_heavy_coding.py](05_heavy_coding.py) | Heavy coding via `/api/generate` | `qwen3_14b_heavy` | `huihui-ai_Qwen3-14B-abliterated-Q4_K_M.gguf` |
| [06_embeddings.py](06_embeddings.py) | Embeddings (`/api/embed` & `/v1/embeddings`) | `nomic_embed` | `nomic-embed-text-v1.5.Q8_0.gguf` |
| [07_ocr.py](07_ocr.py) | Document OCR (`/v1/chat/completions`) | `unlimited_ocr_2` | `Unlimited-OCR-2-BF16.gguf` + `mmproj-Unlimited-OCR-2-F16.gguf` |
| [08_image_generate.py](08_image_generate.py) | FLUX.1-Kontext-dev image generation (`/v1/images/generations`) | `flux1_kontext` | `flux1-kontext-dev-Q4_K_M.gguf` + `clip_l.safetensors` + `t5xxl_fp16.safetensors` + `ae.safetensors` |
| [09_segment_and_features.py](09_segment_and_features.py) | ONNX segmentation & DINOv2 features | `cpsam_segmentation`, `dinov2_features` | `cpsam_fp16.onnx`, `DINOv2.onnx` |
| [10_profile_import_export.py](10_profile_import_export.py) | Portable `.xz` bundle export/import/primary | Any model | `*.aieco.tar.xz` + `config.json` |
| [11_upscale_8k.py](11_upscale_8k.py) | 4x-UltraSharp image upscaling (up to 8K) | `ultrasharp_upscale` | `4x-UltraSharp.pth` |
| [12_python_sdk_brain.py](12_python_sdk_brain.py) | Non-API Python SDK (`Brain`, `ChatModel`, `ModelSet`) via `data/brain.sock` | Single or many | Direct Unix IPC (zero HTTP) |
| [13_python_sdk_api_client.py](13_python_sdk_api_client.py) | Explicit HTTP `APIClient` SDK usage (`127.0.0.1:7878`) | Any model | HTTP REST + Bearer token |

## Running

```bash
# Quick check (models, primary chat, vision, embeddings, ONNX segment/features, profile CLI, upscale)
python3 examples/run_all.py --quick

# Full end-to-end check (adds 8B thinking, 14B heavy, OCR, and FLUX.1-Kontext-dev image generation)
python3 examples/run_all.py --all

# Run a single capability directly
python3 examples/02_primary_chat.py
python3 examples/11_upscale_8k.py
```
