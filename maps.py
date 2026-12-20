"""Control-map extractors, shared by input creation and scoring.

Only 'pose' exists so far. Note: the Fun-Controlnet-Union card lists DWPose; this uses
controlnet_aux's OpenposeDetector (same skeleton drawing style, different keypoint detector).
Swap in DWposeDetector later if the detector turns out to matter.
"""
from PIL import Image

_cache = {}


def _openpose():
    if "openpose" not in _cache:
        from controlnet_aux import OpenposeDetector

        _cache["openpose"] = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
    return _cache["openpose"]


def pose(img, size):
    w, h = size
    out = _openpose()(
        img.convert("RGB"),
        detect_resolution=1024,
        image_resolution=min(w, h),
        include_body=True,
        include_hand=True,
        include_face=True,
        output_type="pil",
    )
    return out.resize((w, h), Image.NEAREST)


EXTRACTORS = {"pose": pose}


def extract(pathway, img, size):
    if pathway not in EXTRACTORS:
        raise SystemExit(f"no map extractor written yet for pathway '{pathway}'")
    return EXTRACTORS[pathway](img, size)
