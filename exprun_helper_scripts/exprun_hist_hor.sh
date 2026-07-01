#!/bin/bash

# --> Predict outcome with 1, 30, 180 and 365 day horizon, with history locked at 1095 days
dvc exp run --name "main_1-1095" -S "set_history_params.horizon=1" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "main_30-1095" -S "set_history_params.horizon=30" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "main_180-1095" -S "set_history_params.horizon=180" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"
dvc exp run --name "main_365-1095" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=True"

# Repeat for 180 and 365 days with binary case
dvc exp run --name "binary_180-1095" -S "set_history_params.horizon=180" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=False"
dvc exp run --name "binary_365-1095" -S "set_history_params.horizon=365" -S "set_history_params.history=1095" -S "outcome_generation_params.compete_with_death=False"

