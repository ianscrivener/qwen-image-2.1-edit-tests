"""Run one or more arms over a pathway's cases.

    python run.py --pathway pose --arms ref,ref_instr,ctrl

Arms (same map image and scene prompt go to all of them):
  ref        base Qwen-Image 2.1, map given as the reference image, bare prompt
  ref_instr  same, with a short "follow the reference pose" instruction prepended
  ctrl       Fun-Controlnet-Union, map given as control_image, no reference image
Existing outputs are skipped unless --force.
"""
import argparse
import json
import time

from PIL import Image

import common as C


def run_one(pipeline, device, arm, pathway, case, seed, a):
    import torch

    map_path = C.input_dir(case["id"]) / "map.png"
    prompt = case["prompt"]
    kwargs = dict(
        negative_prompt=C.NEGATIVE,
        height=C.HEIGHT,
        width=C.WIDTH,
        true_cfg_scale=C.GUIDANCE,
        num_inference_steps=a.steps,
        use_kv_cache=True,
    )
    extra = {}
    if arm == "ctrl":
        from videox_fun.utils import get_image_latent

        kwargs["control_image"] = get_image_latent(str(map_path), sample_size=[C.HEIGHT, C.WIDTH])[:, :, 0]
        kwargs["control_context_scale"] = a.control_scale
        extra["control_context_scale"] = a.control_scale
    else:
        if arm == "ref_instr":
            prompt = C.REF_INSTRUCTIONS[pathway] + prompt
        kwargs["image"] = [Image.open(map_path).convert("RGB")]
        kwargs["output_resolution"] = a.ref_resolution
        extra["ref_resolution"] = a.ref_resolution

    generator = torch.Generator(device=device).manual_seed(seed)
    t0 = time.time()
    with torch.no_grad():
        image = pipeline(prompt, generator=generator, **kwargs).images[0]
    seconds = time.time() - t0

    out = C.output_path(arm, case["id"], seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    meta = {
        "arm": arm, "pathway": pathway, "case": case["id"], "seed": seed, "prompt_sent": prompt,
        "steps": a.steps, "guidance": C.GUIDANCE, "height": C.HEIGHT, "width": C.WIDTH,
        "seconds": round(seconds, 1), "videox_fun_sha": C.git_sha(C.VFX_DIR),
        "repo_sha": C.git_sha(C.ROOT), "torch": torch.__version__, **extra,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{arm}] {case['id']} seed {seed}: {seconds:.0f}s -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway", default="pose")
    ap.add_argument("--arms", default="ref,ref_instr,ctrl")
    ap.add_argument("--seeds", default=str(C.DEFAULT_SEED))
    ap.add_argument("--only", default="", help="comma-separated case ids")
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--control-scale", type=float, default=1.0)
    ap.add_argument("--ref-resolution", type=int, default=C.REF_RESOLUTION)
    ap.add_argument("--memory-mode", default="model_group_offload")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for arm in arms:
        if arm not in C.ARM_KIND:
            raise SystemExit(f"unknown arm '{arm}', choose from {list(C.ARM_KIND)}")
    arms.sort(key=lambda x: C.ARM_KIND[x] == "control")  # base arms first, control pipeline loaded once, last

    seeds = [int(s) for s in a.seeds.split(",")]
    cases = C.load_cases(a.pathway)
    if a.only:
        wanted = set(a.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    pipeline, device, loaded = None, None, None
    for arm in arms:
        todo = [(c, s) for c in cases for s in seeds if a.force or not C.output_path(arm, c["id"], s).exists()]
        if not todo:
            print(f"[{arm}] nothing to do")
            continue
        need = C.ARM_KIND[arm]
        if need != loaded:
            pipeline = None
            C.release_gpu()
            pipeline, device = C.build_pipeline(need, a.memory_mode)
            loaded = need
        for case, seed in todo:
            run_one(pipeline, device, arm, a.pathway, case, seed, a)


if __name__ == "__main__":
    main()
