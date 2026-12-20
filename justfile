# `just` with no arguments lists these recipes.
set shell := ["bash", "-euo", "pipefail", "-c"]

default_pathway := "pose"
default_seeds := "43"
default_arms := "ref,ref_instr,ctrl"

[private]
default:
    @just --list

# Bootstrap a GPU box: VideoX-Fun at a pinned commit, deps, model weights (large downloads)
setup:
    bash setup.sh

# Make each case's source image and control map for a pathway
inputs pathway=default_pathway:
    python make_inputs.py --pathway {{pathway}}

# Run arms over a pathway 
run arms=default_arms pathway=default_pathway seeds=default_seeds:
    python run.py --pathway {{pathway}} --arms {{arms}} --seeds {{seeds}}

# Score structure adherence of every output
score pathway=default_pathway:
    python score.py --pathway {{pathway}}

# Build the side-by-side HTML report at data/report/<pathway>.html
report pathway=default_pathway:
    python report.py --pathway {{pathway}}

# The whole pipeline for one pathway: inputs -> run -> score -> report
all pathway=default_pathway seeds=default_seeds: (inputs pathway) (run default_arms pathway seeds) (score pathway) (report pathway)

# Serve data/ so the report can be opened in a browser (expose the port on the pod)
serve port="8000":
    cd data && python -m http.server {{port}}

# Syntax-check the scripts and case manifests (no GPU needed)
check:
    python -m py_compile common.py maps.py make_inputs.py run.py score.py report.py
    bash -n setup.sh
    python -c "import glob, json; [json.load(open(f)) for f in glob.glob('cases/*.json')]; print('cases OK')"
    python -c "import yaml; c = yaml.safe_load(open('config.yaml')); assert c['default_size'] in c['sizes']; print('config OK')"
    find . -name __pycache__ -prune -exec rm -rf {} +

# Delete generated outputs, scores and reports (keeps inputs and models)
[confirm("Delete data/outputs, data/scores and data/report?")]
clean-results:
    rm -rf data/outputs data/scores data/report
