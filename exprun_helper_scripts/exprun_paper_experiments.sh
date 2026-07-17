#!/bin/bash

# Ensure we're running from the root of the git repo
cd "$(git rev-parse --show-toplevel)" || { echo "Not inside a git repository"; exit 1; }

# --> Predict outcome with 1, 30, 180 and 365 day horizon, with history locked at 1095 days
cp exprun_helper_scripts/params_main.yaml params.yaml
dvc exp run --name "ternary_1-1095_main-features" -S "set_history_params.horizon=1" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "ternary_30-1095_main-features" -S "set_history_params.horizon=30" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "ternary_180-1095_main-features" -S "set_history_params.horizon=180" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "ternary_365-1095_main-features" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"

# Repeat for 180 and 365 days with binary case
dvc exp run --name "binary_1-1095_main-features" -S "set_history_params.horizon=180" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=False"
dvc exp run --name "binary_30-1095_main-features" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=False"
dvc exp run --name "binary_180-1095_main-features" -S "set_history_params.horizon=180" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=False"
dvc exp run --name "binary_365-1095_main-features" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=False"

# Launch
cp exprun_helper_scripts/params_full.yaml params.yaml
dvc exp run --name "ternary_1-1095_full-features" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "ternary_30-1095_full-features" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "ternary_180-1095_full-features" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "ternary_365-1095_full-features" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
