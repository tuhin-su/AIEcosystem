#!/usr/bin/env bash
set -euo pipefail

# Download FLUX.1-Kontext-dev (12B GGUF native reference-editing diffusion model),
# CLIP-L text encoder (clip_l.safetensors), verify existing T5-XXL FP16 and FLUX.1
# 16-channel VAE (ae.safetensors), and remove obsolete Chroma1-HD weights.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP_HOME="${AIECO_HOME:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
KONTEXT_QUANT="${KONTEXT_QUANT:-Q4_K_M}"
REMOVE_OLD="${REMOVE_OLD:-1}"

for arg in "$@"; do
  case "$arg" in
    --home=*) APP_HOME="${arg#*=}" ;;
    --quant=*) KONTEXT_QUANT="${arg#*=}" ;;
    --keep-old) REMOVE_OLD=0 ;;
    -h|--help)
      echo "Usage: $0 [--home=PATH] [--quant=Q4_K_M] [--keep-old]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

DIFF_DIR="${APP_HOME}/models/utils/image_gen/diffusion"
TE_DIR="${APP_HOME}/models/utils/image_gen/text_encoder"
VAE_DIR="${APP_HOME}/models/utils/image_gen/vae"
mkdir -p "${DIFF_DIR}" "${TE_DIR}" "${VAE_DIR}"

KONTEXT_FILE="flux1-kontext-dev-${KONTEXT_QUANT}.gguf"
KONTEXT_URL="https://huggingface.co/bullerwins/FLUX.1-Kontext-dev-GGUF/resolve/main/${KONTEXT_FILE}"
CLIP_FILE="clip_l.safetensors"
CLIP_URL="https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/${CLIP_FILE}"
T5_FILE="t5xxl_fp16.safetensors"
T5_URL="https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/${T5_FILE}"
VAE_FILE="ae.safetensors"
VAE_URL="https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors"

if [[ "${REMOVE_OLD}" == "1" ]]; then
  echo "[cleanup] Removing obsolete Chroma1-HD and legacy FLUX-3 weights..."
  rm -f "${DIFF_DIR}"/Chroma1-HD-*.gguf "${DIFF_DIR}"/FLUX-3-Image-Klein*.gguf "${TE_DIR}"/t5-v1_1-xxl-encoder-*.gguf 2>/dev/null || true
fi

download_checked() {
  local url="$1"
  local dest="$2"
  local kind="$3"
  local tmp="${dest}.part"

  echo "[download] ${dest##*/}"
  if [[ -f "${dest}" ]] && python3 - "${dest}" "${kind}" <<'PY' 2>/dev/null
import json, struct, sys
p, kind = sys.argv[1], sys.argv[2]
with open(p, "rb") as f:
    if kind == "gguf":
        assert f.read(4) == b"GGUF"
    elif kind == "t5_safetensors":
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        assert "encoder.final_layer_norm.weight" in hdr
    elif kind == "clip_l_safetensors":
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        assert any(k.startswith("text_model.") for k in hdr)
    else:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        assert hdr.get("decoder.conv_in.weight", {}).get("shape") == [512, 16, 3, 3]
PY
  then
    echo "[skip] Valid ${kind} already present: ${dest}"
    return 0
  fi

  curl -fL --retry 10 --retry-delay 3 --retry-all-errors --speed-time 25 --speed-limit 25000 -C - --progress-bar "${url}" -o "${tmp}"

  python3 - "${tmp}" "${kind}" <<'PY'
import json, struct, sys
p, kind = sys.argv[1], sys.argv[2]
with open(p, "rb") as f:
    if kind == "gguf":
        magic = f.read(4)
        if magic != b"GGUF":
            raise SystemExit(f"Invalid GGUF magic in {p}: {magic!r}")
    elif kind == "t5_safetensors":
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        if "encoder.final_layer_norm.weight" not in hdr:
            raise SystemExit(f"Invalid T5-XXL safetensors header in {p}")
    elif kind == "clip_l_safetensors":
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        if not any(k.startswith("text_model.") for k in hdr):
            raise SystemExit(f"Invalid CLIP-L safetensors header in {p}")
    else:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        shape = hdr.get("decoder.conv_in.weight", {}).get("shape")
        if shape != [512, 16, 3, 3]:
            raise SystemExit(f"Expected 16-ch FLUX.1 VAE [512, 16, 3, 3], got {shape}")
PY

  chmod 644 "${tmp}"
  mv -f "${tmp}" "${dest}"
  echo "[ok] Verified ${dest}"
}

download_checked "${KONTEXT_URL}" "${DIFF_DIR}/${KONTEXT_FILE}" gguf
download_checked "${CLIP_URL}" "${TE_DIR}/${CLIP_FILE}" clip_l_safetensors
download_checked "${T5_URL}" "${TE_DIR}/${T5_FILE}" t5_safetensors
download_checked "${VAE_URL}" "${VAE_DIR}/${VAE_FILE}" flux1_vae

echo "[done] FLUX.1-Kontext-dev assets ready under ${APP_HOME}/models/utils/image_gen"
ls -lh "${DIFF_DIR}" "${TE_DIR}" "${VAE_DIR}"
