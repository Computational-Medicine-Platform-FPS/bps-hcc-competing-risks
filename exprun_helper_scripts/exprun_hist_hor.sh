#!/bin/bash

# --> Predict outcome within 30 days (1 month)
dvc exp run -S "set_history_params.horizon=1" -S "set_history_params.history=365"
dvc exp run -S "set_history_params.horizon=30" -S "set_history_params.history=365"
dvc exp run -S "set_history_params.horizon=180" -S "set_history_params.history=365"
dvc exp run -S "set_history_params.horizon=365" -S "set_history_params.history=365"

