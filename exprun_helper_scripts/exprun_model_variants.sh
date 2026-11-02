#!/usr/bin/env bash
# The model variants of the paper (scripts/Analysis/Compare_models.py), each a
# dvc experiment up to the evaluate stage, run one after another in the
# workspace; then the workspace goes back to params.yaml's design:
#
#   bash exprun_helper_scripts/exprun_model_variants.sh
#
# Every variant shares the reference's patients and folds and changes one thing:
# the task (binary), the pair interactions or the feature set. Not `dvc queue`:
# a queued run works in a copy under .dvc/tmp/exps, which has no data or .env.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# The remote is offline: pixi must use the installed environment as it is, also
# when dvc exp run's git reset would make it rebuild the editable package
export PATH="$HOME/.pixi/bin:$PATH" PIXI_FROZEN=true PIXI_NO_INSTALL=true

# dvc exp run -S edits params.yaml in place: restore it after every run, from a
# copy outside the repo so no experiment commit picks it up
bak=$(mktemp)
cp params.yaml "$bak"
trap 'cp "$bak" params.yaml; rm -f "$bak"' EXIT
x() {
  # Skip an experiment an earlier, interrupted launch already saved
  if git for-each-ref refs/exps | grep -q "/$2\$"; then
    cp "$bak" params.yaml
    return
  fi
  # dvc exp run stashes the workspace and fails while dvc.lock differs from
  # the commit, as an interrupted run leaves it
  git checkout -- dvc.lock
  pixi run dvc exp run evaluate "$@"
  cp "$bak" params.yaml
}

# Edit params.yaml for the next run only:
#   pairs      interpret's default pair interactions
#   full       the feature blocks of exprun_helper_scripts/params_full.yaml
#   repeats=N  the reference's first N repeats (the same folds)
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
# Without pairs: with interpret's default pairs, the full feature set held
# 1.5 TB and had not finished a day later
variant full
x -n ternary_365-365_full-features-nopairs

# Back to params.yaml's design (the run-cache restores its outputs)
pixi run dvc repro
