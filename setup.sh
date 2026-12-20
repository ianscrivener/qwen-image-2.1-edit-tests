#!/usr/bin/env bash
# Bootstrap a fresh GPU box. UNTESTED so far: the first pod run will show what breaks.
set -euo pipefail
cd "$(dirname "$0")"

# VideoX-Fun commit that the runner code was written against.
VFX_SHA="${VFX_SHA:-ad03d884958b70cb53c0cbb8b5aa227955930db8}"

mkdir -p third_party models data
if [ ! -d third_party/VideoX-Fun/.git ]; then
  git clone https://github.com/aigc-apps/VideoX-Fun third_party/VideoX-Fun
fi
git -C third_party/VideoX-Fun checkout "$VFX_SHA"

pip install -r third_party/VideoX-Fun/requirements.txt
pip install -r requirements.txt

hf download Qwen/Qwen-Image-2.1 --local-dir models/Qwen-Image-2.1
hf download alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union --local-dir models/Qwen-Image-2.1-Fun-Controlnet-Union
