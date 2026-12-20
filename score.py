"""Structure-adherence score for pose.

Re-extract the skeleton from each output and compare it with the input map using a
tolerance F-score: precision = share of output-skeleton pixels within TOL px of the input
skeleton, recall = share of input-skeleton pixels within TOL px of the output skeleton.
A skeleton painted INTO the output (leakage) will score well here, so look at the images too.

    python score.py --pathway pose
"""
import argparse
import json

import cv2
import numpy as np
from PIL import Image

import common as C
import maps

TOL = 6  # pixels on the 992x1728 canvas, about 0.6% of the width


def lit(img):
    return np.asarray(img.convert("RGB")).max(axis=2) > 20


def tolerance_f(a, b, tol=TOL):
    if a.sum() == 0 or b.sum() == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "detected": bool(b.sum())}
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    da = cv2.dilate(a.astype(np.uint8), k) > 0
    db = cv2.dilate(b.astype(np.uint8), k) > 0
    recall = float((a & db).sum() / a.sum())
    precision = float((b & da).sum() / b.sum())
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "detected": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway", default="pose")
    args = ap.parse_args()

    case_ids = {c["id"] for c in C.load_cases(args.pathway)}
    rows = []
    for png in sorted((C.DATA_DIR / "outputs").glob("*/*.png")):
        arm = png.parent.name
        case, _, seed = png.stem.rpartition("_s")
        if case not in case_ids:
            continue
        target = lit(Image.open(C.input_dir(case) / "map.png"))
        out_img = Image.open(png).convert("RGB").resize((C.WIDTH, C.HEIGHT))
        found = lit(maps.extract(args.pathway, out_img, (C.WIDTH, C.HEIGHT)))
        rows.append({"arm": arm, "case": case, "seed": int(seed), **tolerance_f(target, found)})

    out = C.DATA_DIR / "scores"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.pathway}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"{'arm':<10} {'case':<32} {'seed':>4}  {'prec':>6} {'rec':>6} {'f1':>6}")
    for r in rows:
        print(f"{r['arm']:<10} {r['case']:<32} {r['seed']:>4}  {r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f}")
    for arm in sorted({r["arm"] for r in rows}):
        f1s = [r["f1"] for r in rows if r["arm"] == arm]
        print(f"mean f1 {arm:<10} {sum(f1s) / len(f1s):.3f}  (n={len(f1s)})")


if __name__ == "__main__":
    main()
