# Model assets

Model weights are **not stored in Git**. Download them manually from their upstream publishers and place each file at the exact path below. Keep the filenames or update the corresponding paths in [`manifest.toml`](manifest.toml). Review each model's license and access terms before downloading.

## Model registry and required files

| Model ID | Purpose | Files to download | Required when |
| --- | --- | --- | --- |
| `qwen3_vl_4b_primary` | Primary chat and vision model | `brain/primary/Qwen3-VL-4B-Instruct-AD-Q4_K.gguf`; `brain/primary/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` | Required for the default brain |
| `qwen3_vl_8b_thinking` | Deeper reasoning and image prompt enhancement | `brain/thinking/Qwen3-VL-8B-Thinking-abliterated-v1.Q4_K_M.gguf`; `brain/thinking/Qwen3-VL-8B-Thinking-abliterated-v1.mmproj-Q8_0.gguf` | Optional; needed for this specialist route and default image prompt enhancement |
| `qwen3_14b_heavy` | Larger reasoning and coding model | `brain/heavy/huihui-ai_Qwen3-14B-abliterated-Q4_K_M.gguf` | Optional; needed for this specialist route |
| `unlimited_ocr_2` | OCR and document reading | `utils/ocr/Unlimited-OCR-2-BF16.gguf`; `utils/ocr/mmproj-Unlimited-OCR-2-F16.gguf` | Needed for OCR and its image-reading route |
| `nomic_embed` | Text embeddings | `utils/embedding/nomic-embed-text-v1.5.Q8_0.gguf` | Needed for the `embed` operation |
| `t5xxl_encoder` | T5-XXL text encoder | `utils/image_gen/text_encoder/t5xxl_fp16.safetensors` | Needed as the T5-XXL encoder for `flux1_kontext` |
| `flux1_kontext` | 12B FLUX.1-Kontext-dev image generation & editing | `utils/image_gen/diffusion/flux1-kontext-dev-Q4_K_M.gguf`; `utils/image_gen/text_encoder/clip_l.safetensors`; `utils/image_gen/vae/ae.safetensors`; `t5xxl_encoder` above | Needed for image generation and reference editing |
| `ultrasharp_upscale` | Image upscaling (up to 8K) | `utils/upscale/4x-UltraSharp.pth` | Needed for the `upscale` operation |
| `cpsam_segmentation` | Image segmentation | `utils/segmentation/cpsam_fp16.onnx` | Needed for the `segment` operation |
| `dinov2_features` | Visual feature extraction | `utils/vision_features/DINOv2.onnx` | Needed for the `visual_features` operation |

The manifest includes every model entry, and only the primary chat model is required for a minimal setup. Specialist models can be disabled with `enabled = false` in [`manifest.toml`](manifest.toml) or via `config/config.json` (`single_model_mode`, `disabled_models`, `enabled_models`, `primary_model`, or `models` overrides), or removed from the manifest entirely. Missing files leave optional models unavailable until you download them.

## Folder layout

```text
models/
├── manifest.toml
├── README.md
├── brain/
│   ├── heavy/
│   ├── primary/
│   └── thinking/
└── utils/
    ├── embedding/
    ├── image_gen/
    │   ├── diffusion/
    │   ├── text_encoder/
    │   └── vae/
    ├── ocr/
    ├── segmentation/
    ├── upscale/
    └── vision_features/
```

`.gitkeep` files retain the empty folders in a fresh checkout. Git ignores downloaded files under `models/` while keeping this README and `manifest.toml` tracked.
