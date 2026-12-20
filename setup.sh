#!/usr/bin/env bash
# Bootstrap a fresh GPU box. UNTESTED so far: the first pod run will show what breaks.
set -euo pipefail
cd "$(dirname "$0")"

# Pod images (Ubuntu 24.04) mark the system Python externally managed (PEP 668).
export PIP_BREAK_SYSTEM_PACKAGES=1

# Optional local secrets (e.g. HF_TOKEN for higher download rate limits); git-ignored.
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# VideoX-Fun commit that the runner code was written against.
VFX_SHA="${VFX_SHA:-ad03d884958b70cb53c0cbb8b5aa227955930db8}"

# MODELS_DIR can point at a mounted global volume (see config.yaml); default is repo-local.
MODELS_DIR="${MODELS_DIR:-models}"
mkdir -p third_party "$MODELS_DIR" data
if [ ! -d third_party/VideoX-Fun/.git ]; then
  git clone https://github.com/aigc-apps/VideoX-Fun third_party/VideoX-Fun
fi
git -C third_party/VideoX-Fun checkout "$VFX_SHA"

pip install -r third_party/VideoX-Fun/requirements.txt
pip install -r requirements.txt

# VideoX-Fun pulls opencv-python and controlnet-aux pulls opencv-python-headless; both ship
# cv2 and overwrite each other's files. Keep only the headless build (a pod has no display).
pip uninstall -y opencv-python opencv-python-headless
pip install opencv-python-headless

hf download Qwen/Qwen-Image-2.1 --local-dir "$MODELS_DIR/Qwen-Image-2.1"
hf download alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union --local-dir "$MODELS_DIR/Qwen-Image-2.1-Fun-Controlnet-Union"
