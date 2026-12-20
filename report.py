"""Build a simple side-by-side HTML report: data/report/<pathway>.html

    python report.py --pathway pose
Serve it with:  cd data && python -m http.server 8000
"""
import argparse
import html
import json

import common as C

ARMS = ["ref", "ref_instr", "ctrl"]
LABELS = {"ref": "Ref (bare prompt)", "ref_instr": "Ref + instruction", "ctrl": "ControlNet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway", default="pose")
    args = ap.parse_args()

    score_file = C.DATA_DIR / "scores" / f"{args.pathway}.json"
    scores = {}
    if score_file.exists():
        for s in json.loads(score_file.read_text(encoding="utf-8")):
            scores[(s["arm"], s["case"], s["seed"])] = s

    seeds = sorted({int(p.stem.rpartition("_s")[2]) for p in (C.DATA_DIR / "outputs").glob("*/*.png")})
    parts = [
        "<!doctype html><meta charset='utf-8'><title>Qwen-Image 2.1: Ref vs ControlNet</title>",
        "<style>body{font:14px system-ui;margin:24px;background:#111;color:#ddd}"
        "table{border-collapse:collapse}td,th{padding:8px;vertical-align:top;border-bottom:1px solid #333}"
        "img{width:220px;display:block}.p{max-width:260px;font-size:12px;color:#999}.s{font-size:12px;color:#8c8}"
        "a{color:#8cf}</style>",
        f"<h1>{html.escape(args.pathway)}: Ref vs ControlNet</h1>",
        "<table><tr><th>case</th><th>map</th><th>source</th>"
        + "".join(f"<th>{html.escape(LABELS[a])}</th>" for a in ARMS) + "</tr>",
    ]
    for case in C.load_cases(args.pathway):
        for seed in seeds:
            cid = case["id"]
            cells = [
                f"<td><b>{html.escape(cid)}</b><br>seed {seed}<div class='p'>{html.escape(case['prompt'])}</div></td>",
                f"<td><a href='../inputs/{cid}/map.png'><img src='../inputs/{cid}/map.png'></a></td>",
                f"<td><a href='../inputs/{cid}/source.png'><img src='../inputs/{cid}/source.png'></a></td>",
            ]
            for arm in ARMS:
                rel = f"../outputs/{arm}/{cid}_s{seed}.png"
                if not C.output_path(arm, cid, seed).exists():
                    cells.append("<td>-</td>")
                    continue
                s = scores.get((arm, cid, seed))
                cap = f"<div class='s'>F1 {s['f1']:.2f} (P {s['precision']:.2f} / R {s['recall']:.2f})</div>" if s else ""
                cells.append(f"<td><a href='{rel}'><img src='{rel}'></a>{cap}</td>")
            parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</table>")

    out = C.DATA_DIR / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.pathway}.html").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out / (args.pathway + '.html')}")


if __name__ == "__main__":
    main()
