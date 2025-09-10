#!/bin/bash

# --> Predict outcome within 30 days (1 month) and every 2 month history
dvc exp run  -S "set_history_params.horizon=30" -S "set_history_params.history=60"
dvc exp run  -S "set_history_params.horizon=30" -S "set_history_params.history=120"
dvc exp run  -S "set_history_params.horizon=30" -S "set_history_params.history=180"
dvc exp run  -S "set_history_params.horizon=30" -S "set_history_params.history=210"
dvc exp run  -S "set_history_params.horizon=30" -S "set_history_params.history=290"
dvc exp run  -S "set_history_params.horizon=30" -S "set_history_params.history=360"

# --> Predict outcome within 60 days (2 months) and every 2 month history
dvc exp run  -S "set_history_params.horizon=60" -S "set_history_params.history=60"
dvc exp run  -S "set_history_params.horizon=60" -S "set_history_params.history=120"
dvc exp run  -S "set_history_params.horizon=60" -S "set_history_params.history=180"
dvc exp run  -S "set_history_params.horizon=60" -S "set_history_params.history=210"
dvc exp run  -S "set_history_params.horizon=60" -S "set_history_params.history=290"
dvc exp run  -S "set_history_params.horizon=60" -S "set_history_params.history=360"

# --> Predict outcome within 90 days (3 months) and every 2 month history
dvc exp run  -S "set_history_params.horizon=90" -S "set_history_params.history=60"
dvc exp run  -S "set_history_params.horizon=90" -S "set_history_params.history=120"
dvc exp run  -S "set_history_params.horizon=90" -S "set_history_params.history=180"
dvc exp run  -S "set_history_params.horizon=90" -S "set_history_params.history=210"
dvc exp run  -S "set_history_params.horizon=90" -S "set_history_params.history=290"
dvc exp run  -S "set_history_params.horizon=90" -S "set_history_params.history=360"

# --> Predict outcome within 180 days (6 months) and every 2 month history
dvc exp run  -S "set_history_params.horizon=180" -S "set_history_params.history=60"
dvc exp run  -S "set_history_params.horizon=180" -S "set_history_params.history=120"
dvc exp run  -S "set_history_params.horizon=180" -S "set_history_params.history=180"
dvc exp run  -S "set_history_params.horizon=180" -S "set_history_params.history=210"
dvc exp run  -S "set_history_params.horizon=180" -S "set_history_params.history=290"
dvc exp run  -S "set_history_params.horizon=180" -S "set_history_params.history=360"

# --> Predict outcome within 270 days (9 months) and every 2 month history
dvc exp run  -S "set_history_params.horizon=270" -S "set_history_params.history=60"
dvc exp run  -S "set_history_params.horizon=270" -S "set_history_params.history=120"
dvc exp run  -S "set_history_params.horizon=270" -S "set_history_params.history=180"
dvc exp run  -S "set_history_params.horizon=270" -S "set_history_params.history=210"
dvc exp run  -S "set_history_params.horizon=270" -S "set_history_params.history=290"
dvc exp run  -S "set_history_params.horizon=270" -S "set_history_params.history=360"

# --> Predict outcome within 365 days (1 year months) and every 2 month history
dvc exp run  -S "set_history_params.horizon=365" -S "set_history_params.history=60"
dvc exp run  -S "set_history_params.horizon=365" -S "set_history_params.history=120"
dvc exp run  -S "set_history_params.horizon=365" -S "set_history_params.history=180"
dvc exp run  -S "set_history_params.horizon=365" -S "set_history_params.history=210"
dvc exp run  -S "set_history_params.horizon=365" -S "set_history_params.history=290"
dvc exp run  -S "set_history_params.horizon=365" -S "set_history_params.history=360"
