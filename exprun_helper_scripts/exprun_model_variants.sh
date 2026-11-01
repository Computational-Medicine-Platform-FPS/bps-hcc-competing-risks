#!/usr/bin/env bash
# Run the model variants of the paper's comparison
# (scripts/Analysis/Compare_models.py) as dvc experiments, each up to the
# evaluate stage, one after another in the workspace; then bring the workspace
# back to the design of params.yaml (the run-cache restores its outputs):
#
#   bash exprun_helper_scripts/exprun_model_variants.sh
#
# Not queued: a queued experiment runs in a copy under .dvc/tmp/exps without
# the untracked .env, and src/utils/files.py (find_dotenv) would then find the
# workspace's and read its data and params. `dvc exp show` lists the results.
#
# The reference is the workspace's design; the variants share its patients
# and folds and change the task (binary: HCC against the rest), the pair
# interactions or the feature set. Shorter training horizons are left out on
# purpose: near the diagnosis the features hold its work-up, so they measure
# detection, and each horizon draws another cohort; the landmark comparison
# already scores the 12-month model at 6, 12, 24 and 36 months.
set -euo pipefail
# Ensure we're running from the root of the git repo
cd "$(git rev-parse --show-toplevel)" || { echo "Not inside a git repository"; exit 1; }
# pixi on the PATH for this script and the stage commands it runs (pixi run
# python ...), also from a shell that did not read the profile; those calls
# leave the installed environment as it is (as pixi run --as-is): the remote
# has no PyPI, and a git reset by dvc exp run can make pixi rebuild the
# editable package, which needs it
export PATH="$HOME/.pixi/bin:$PATH" PIXI_FROZEN=true PIXI_NO_INSTALL=true

# dvc exp run -S edits params.yaml in place: restore it after every run. The
# copy lives outside the repo, so no experiment commit picks it up.
bak=$(mktemp)
cp params.yaml "$bak"
trap 'cp "$bak" params.yaml; rm -f "$bak"' EXIT
x() {
  # an experiment already saved (by an earlier, interrupted launch) is kept
  if git for-each-ref refs/exps | grep -q "/$2\$"; then
    cp "$bak" params.yaml
    return
  fi
  # dvc exp run applies the experiment onto the workspace with git stash,
  # which fails ("uncommitted changes exist in the index") while dvc.lock
  # differs from the commit, as an interrupted run leaves it: start from the
  # committed one (the stages it no longer records rerun)
  git checkout -- dvc.lock
  pixi run dvc exp run evaluate "$@"
  cp "$bak" params.yaml
}

# Edit params.yaml for the next run only, the rest (the design) kept:
#   pairs      the EBM with interpret's default pair interactions
#   full       the full EHR feature set of the paper's earlier experiments:
#              the feature blocks of exprun_helper_scripts/params_full.yaml
#   repeats=N  N repeats of the cross-validation: the reference's first N,
#              the same folds
variant() {
  pixi run python - "$@" <<'EOF'
import sys

import yaml

with open("params.yaml") as f:
    p = yaml.safe_load(f)
for arg in sys.argv[1:]:
    if arg == "pairs":
        p["train_params"]["model"]["params"].pop("interactions")
    elif arg == "full":
        with open("exprun_helper_scripts/params_full.yaml") as f:
            full = yaml.safe_load(f)
        p["featurize_params"] = full["featurize_params"]
        for key in ("features_to_use", "feature_selection"):
            p["train_params"][key] = full["train_params"][key]
    elif arg.startswith("repeats="):
        p["train_params"]["n_repeats"] = int(arg.removeprefix("repeats="))
    else:
        sys.exit(f"unknown variant {arg}")
with open("params.yaml", "w") as f:
    yaml.safe_dump(p, f, sort_keys=False, allow_unicode=True)
EOF
}

# The reference (params.yaml: no pairs) and the binary model
x -n ternary_365-365_main-features-nopairs
x -n binary_365-365_main-features-nopairs -S train_params.binary_outcome=true
variant pairs
x -n ternary_365-365_main-features
# The full feature set, without pairs (with the default pairs, 3 per feature
# from millions of candidates, 100 folds of it held 1.5 TB and had not ended
# after a day)
variant full
x -n ternary_365-365_full-features-nopairs

# The workspace back to params.yaml's design.
pixi run dvc repro plot_score_comparison train_final
