"""Shared paths, settings and model loading for the Ref-vs-Ctrl tests."""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

# torch 2.9 removed torch.jit.script; VideoX-Fun's MOVA audio VAE and controlnet_aux's
# TEED still apply it at import time. No-op shim, installed before either package loads.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda obj: obj

ROOT = Path(__file__).resolve().parent
VFX_DIR = Path(os.environ.get("VIDEOX_FUN_DIR", ROOT / "third_party" / "VideoX-Fun"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
BASE_DIR = MODELS_DIR / "Qwen-Image-2.1"
CTRL_DIR = MODELS_DIR / "Qwen-Image-2.1-Fun-Controlnet-Union"

# Mirrors VideoX-Fun's examples/qwenimage21_fun/predict_t2i_control.py.
HEIGHT, WIDTH = 1728, 992
STEPS = 40
GUIDANCE = 1.0  # true_cfg_scale 1.0 = no CFG
NEGATIVE = " "
DEFAULT_SEED = 43
REF_RESOLUTION = 1024  # base pipeline resizes reference images to roughly this size (its default)

# Extra instruction for the 'ref_instr' arm. The 'ref' arm gets the bare prompt.
REF_INSTRUCTIONS = {
    "pose": (
        "Follow the body pose in the reference skeleton image exactly. "
        "Do not draw the skeleton or any stick figure in the result. "
    ),
}

# arm -> which pipeline it needs
ARM_KIND = {"ref": "base", "ref_instr": "base", "ctrl": "control"}


def load_cases(pathway):
    with open(ROOT / "cases" / f"{pathway}.json", encoding="utf-8") as f:
        return json.load(f)["cases"]


def input_dir(case_id):
    return DATA_DIR / "inputs" / case_id


def output_path(arm, case_id, seed):
    return DATA_DIR / "outputs" / arm / f"{case_id}_s{seed}.png"


def git_sha(path):
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def build_pipeline(kind, memory_mode="model_group_offload"):
    """kind: 'base' (t2i + reference images) or 'control' (Fun-Controlnet-Union).

    Follows VideoX-Fun's examples/qwenimage21/predict_t2i.py and
    examples/qwenimage21_fun/predict_t2i_control.py.
    """
    if str(VFX_DIR) not in sys.path:
        sys.path.insert(0, str(VFX_DIR))

    from diffusers import FlowMatchEulerDiscreteScheduler
    from omegaconf import OmegaConf
    from videox_fun.dist import set_multi_gpus_devices
    from videox_fun.models import (AutoencoderKLQwenImage21,
                                   Qwen3VLForConditionalGeneration,
                                   Qwen3VLProcessor,
                                   QwenImage21ControlTransformer2DModel,
                                   QwenImage21Transformer2DModel)
    from videox_fun.pipeline import QwenImage21ControlPipeline, QwenImage21Pipeline
    from videox_fun.utils import apply_gpu_memory_mode

    dtype = torch.bfloat16
    device = set_multi_gpus_devices(1, 1)

    if kind == "control":
        config = OmegaConf.load(VFX_DIR / "config" / "qwenimage21" / "qwenimage21_control.yaml")
        transformer = QwenImage21ControlTransformer2DModel.from_pretrained(
            str(BASE_DIR),
            subfolder="transformer",
            low_cpu_mem_usage=True,
            torch_dtype=dtype,
            transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        ).to(dtype)

        ckpts = sorted(CTRL_DIR.glob("*.safetensors"))
        if len(ckpts) != 1:
            raise SystemExit(f"expected exactly one .safetensors in {CTRL_DIR}, found {[c.name for c in ckpts]}")
        from safetensors.torch import load_file

        state = load_file(str(ckpts[0]))
        state = state["state_dict"] if "state_dict" in state else state
        missing, unexpected = transformer.load_state_dict(state, strict=False)
        missing_control = [k for k in missing if k.startswith("control")]
        # The model card warns that a mismatched config silently drops or misplaces weights.
        if unexpected or missing_control:
            raise SystemExit(
                f"control weights did not load cleanly: {len(unexpected)} unexpected keys "
                f"(e.g. {unexpected[:3]}), {len(missing_control)} control keys missing (e.g. {missing_control[:3]})"
            )
        print(f"control weights OK: {len(state)} tensors from {ckpts[0].name}")
    else:
        transformer = QwenImage21Transformer2DModel.from_pretrained(
            str(BASE_DIR), subfolder="transformer", low_cpu_mem_usage=True, torch_dtype=dtype
        ).to(dtype)

    vae = AutoencoderKLQwenImage21.from_pretrained(str(BASE_DIR), subfolder="vae").to(dtype)
    processor = Qwen3VLProcessor.from_pretrained(str(BASE_DIR), subfolder="processor")
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        str(BASE_DIR), subfolder="text_encoder", torch_dtype=dtype
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(BASE_DIR), subfolder="scheduler")

    pipeline_cls = QwenImage21ControlPipeline if kind == "control" else QwenImage21Pipeline
    pipeline = pipeline_cls(
        vae=vae, text_encoder=text_encoder, processor=processor, transformer=transformer, scheduler=scheduler
    )
    apply_gpu_memory_mode(
        pipeline, memory_mode, device, dtype,
        exclude_module_name=["img_in", "txt_in", "time_text_embed", "modulation"],
    )
    return pipeline, device


def release_gpu():
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()
