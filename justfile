# `just` with no arguments lists these recipes, grouped by workflow stage:
# 0-dev (Mac) -> 1-remote (pod) -> 2-report (results) -> 3-util.
set shell := ["bash", "-euo", "pipefail", "-c"]

default_pathway := "pose"
default_seeds := "43"
default_arms := "ref,ref_instr,ctrl"

[private]
default:
    @just --list

# --- 0-dev: development on your Mac ---

# Syntax-check the scripts and case manifests (no GPU needed)
[group('0-dev')]
dev-check:
    python -m py_compile common.py maps.py make_inputs.py run.py score.py report.py
    bash -n setup.sh
    python -c "import glob, json; [json.load(open(f)) for f in glob.glob('cases/*.json')]; print('cases OK')"
    python -c "import yaml; c = yaml.safe_load(open('config.yaml')); assert c['default_size'] in c['sizes']; print('config OK')"
    find . -name __pycache__ -prune -exec rm -rf {} +

# --- 1-remote: GPU tests on the pod ---

# Bootstrap the pod: VideoX-Fun at a pinned commit, deps, model weights (large downloads)
[group('1-remote')]
remote-setup:
    bash setup.sh

# Make each case's source image and control map for a pathway
[group('1-remote')]
remote-inputs pathway=default_pathway:
    python make_inputs.py --pathway {{pathway}}

# Run arms over a pathway
[group('1-remote')]
remote-run arms=default_arms pathway=default_pathway seeds=default_seeds:
    python run.py --pathway {{pathway}} --arms {{arms}} --seeds {{seeds}}

# The whole pipeline for one pathway: inputs -> run -> score -> report
[group('1-remote')]
remote-all pathway=default_pathway seeds=default_seeds: (remote-inputs pathway) (remote-run default_arms pathway seeds) (report-score pathway) (report-build pathway)

# --- 2-report: score, build and view results (CPU; needs data/) ---

# Score structure adherence of every output
[group('2-report')]
report-score pathway=default_pathway:
    python score.py --pathway {{pathway}}

# Build the side-by-side HTML report at data/report/<pathway>.html
[group('2-report')]
report-build pathway=default_pathway:
    python report.py --pathway {{pathway}}

# Serve data/ so the report can be opened in a browser (expose the port on the pod)
[group('2-report')]
report-serve port="8000":
    cd data && python -m http.server {{port}}

# --- 3-util: housekeeping ---

# Delete generated outputs, scores and reports (keeps inputs and models)
[group('3-util')]
[confirm("Delete data/outputs, data/scores and data/report?")]
util-clean-results:
    rm -rf data/outputs data/scores data/report