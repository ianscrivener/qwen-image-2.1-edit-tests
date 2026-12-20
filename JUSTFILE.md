# justfile reference

`just` with no arguments lists the recipes, grouped by workflow stage: **0-dev** (Mac) → **1-remote** (pod) → **2-report** (results) → **3-util**. The prefix tells you the stage; `gpu` work lives in `1-remote`. Arguments are positional (`just remote-run ctrl`) or named (`just remote-run arms=ctrl seeds=43,44`). Defaults: `pathway=pose`, `seeds=43`, `arms=ref,ref_instr,ctrl`.

| recipe | stage | what it does |
|---|---|---|
| `dev-check` | 0-dev | No-GPU sanity check: compile all scripts, `bash -n setup.sh`, parse `cases/*.json` and `config.yaml`, remove `__pycache__`. |
| `remote-setup` | 1-remote | Bootstrap the pod: clone VideoX-Fun at the pinned commit, install deps, download ~41 GB of weights. Honors `MODELS_DIR` — point it at a global-volume mount (see `config.yaml`). |
| `remote-inputs [pathway]` | 1-remote | Make each case's source image (Qwen-Image 2.1 generation, or a URL fetch) and extract its control map → `data/inputs/<case>/`. Keeps existing files. GPU for generated sources. |
| `remote-run [arms] [pathway] [seeds]` | 1-remote | Run arms over cases → `data/outputs/<arm>/<case>_s<seed>.png` + a JSON sidecar (prompt sent, settings, timing, SHAs). Base arms first, control pipeline loaded once. Skips existing outputs. GPU. |
| `remote-all [pathway] [seeds]` | 1-remote | The whole pipeline in order: inputs → run (all arms) → score → report. |
| `report-score [pathway]` | 2-report | Re-extract the map from every output and score it against the input map (tolerance F-score, 6 px) → `data/scores/<pathway>.json` + per-arm means. CPU; downloads annotator weights on first use. |
| `report-build [pathway]` | 2-report | Build the side-by-side HTML report (map, source, all arms, F1 captions) → `data/report/<pathway>.html`. |
| `report-serve [port]` | 2-report | Serve `data/` over HTTP (default 8000); open `:8000/report/pose.html`. Expose the port on the pod. |
| `util-clean-results` | 3-util | Delete `data/outputs`, `data/scores`, `data/report` after a confirmation prompt. Keeps inputs and models. |

The `2-report` recipes also run on the pod (they are the tail of `remote-all`); the stage marks their purpose, not an exclusive location. They work on a Mac once `data/` is copied home.

Argument order is positional: `just remote-run <arms> <pathway> <seeds>`, `just remote-all <pathway> <seeds>`, `just report-serve <port>`.

## Examples

```bash
just remote-setup                # once per box; or: MODELS_DIR=/models just remote-setup
just remote-all                  # pose, seed 43, all three arms
just remote-run ctrl             # control arm only
just remote-all seeds=43,44      # two seeds
just report-score && just report-build   # re-score and rebuild without regenerating
just report-serve 8080
```

## Notes

- `remote-run` skips outputs that already exist. To regenerate, call `python run.py --force ...` directly — the recipe does not expose `--force`.
- Extra `run.py` flags (`--steps`, `--control-scale`, `--ref-resolution`, `--memory-mode`, `--only`) also go through `python run.py` directly.
- `remote-all` runs its four steps as ordered dependencies, so a failed step stops the chain.