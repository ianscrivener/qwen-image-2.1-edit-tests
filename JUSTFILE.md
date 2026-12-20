# justfile reference

`just` with no arguments lists the recipes. Arguments are positional (`just run ctrl`) or named (`just run arms=ctrl seeds=43,44`). Defaults: `pathway=pose`, `seeds=43`, `arms=ref,ref_instr,ctrl`.

| recipe | what it does |
|---|---|
| `setup` | Bootstrap a GPU box: clone VideoX-Fun at the pinned commit, install deps, download ~41 GB of weights. Honors `MODELS_DIR` — point it at a global-volume mount (see `config.yaml`). |
| `inputs [pathway]` | Make each case's source image (Qwen-Image 2.1 generation, or a URL fetch) and extract its control map → `data/inputs/<case>/`. Keeps existing files. GPU for generated sources. |
| `run [arms] [pathway] [seeds]` | Run arms over cases → `data/outputs/<arm>/<case>_s<seed>.png` + a JSON sidecar (prompt sent, settings, timing, SHAs). Base arms first, control pipeline loaded once. Skips existing outputs. GPU. |
| `score [pathway]` | Re-extract the map from every output and score it against the input map (tolerance F-score, 6 px) → `data/scores/<pathway>.json` + per-arm means. CPU; downloads annotator weights on first use. |
| `report [pathway]` | Build the side-by-side HTML report (map, source, all arms, F1 captions) → `data/report/<pathway>.html`. |
| `all [pathway] [seeds]` | The whole pipeline in order: inputs → run (all arms) → score → report. |
| `serve [port]` | Serve `data/` over HTTP (default 8000); open `:8000/report/pose.html`. Expose the port on the pod. |
| `check` | No-GPU sanity check: compile all scripts, `bash -n setup.sh`, parse `cases/*.json` and `config.yaml`, remove `__pycache__`. |
| `clean-results` | Delete `data/outputs`, `data/scores`, `data/report` after a confirmation prompt. Keeps inputs and models. |

Argument order is positional: `just run <arms> <pathway> <seeds>`, `just all <pathway> <seeds>`, `just serve <port>`.

## Examples

```bash
just setup                     # once per box; or: MODELS_DIR=/models just setup
just all                       # pose, seed 43, all three arms
just run ctrl                  # control arm only
just all seeds=43,44           # two seeds
just score && just report      # re-score and rebuild without regenerating
just serve 8080
```

## Notes

- `run` skips outputs that already exist. To regenerate, call `python run.py --force ...` directly — the recipe does not expose `--force`.
- Extra `run.py` flags (`--steps`, `--control-scale`, `--ref-resolution`, `--memory-mode`, `--only`) also go through `python run.py` directly.
- `all` runs its four steps as ordered dependencies, so a failed step stops the chain.