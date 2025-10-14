#!/bin/bash

# --> Predict outcome within 30 days (1 month) and every 2 month history
dvc exp run  -S "set_history_params.horizon=30" -S "set_history_params.history=360"
dvc exp run  -S "set_history_params.horizon=180" -S "set_history_params.history=360"
dvc exp run  -S "set_history_params.horizon=360" -S "set_history_params.history=360"

