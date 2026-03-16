#!/bin/bash

# --> Predict outcome with 1 day horizon, sensitivity for 6, 12 and 36 months
# dvc exp run -S "set_history_params.horizon=1" -S "set_history_params.history=180"
# dvc exp run -S "set_history_params.horizon=1" -S "set_history_params.history=365"
# dvc exp run -S "set_history_params.horizon=1" -S "set_history_params.history=1095"

# --> Predict outcome with 30 day horizon, sensitivity for 6, 12 and 36 months
# dvc exp run -S "set_history_params.horizon=30" -S "set_history_params.history=180"
dvc exp run -S "set_history_params.horizon=30" -S "set_history_params.history=365"
dvc exp run -S "set_history_params.horizon=30" -S "set_history_params.history=1095"

# --> Predict outcome with 180 day horizon, sensitivity for 6, 12 and 36 months
dvc exp run -S "set_history_params.horizon=180" -S "set_history_params.history=180"
dvc exp run -S "set_history_params.horizon=180" -S "set_history_params.history=365"
dvc exp run -S "set_history_params.horizon=180" -S "set_history_params.history=1095"

# --> Predict outcome with 365 day horizon, sensitivity for 6, 12 and 36 months
dvc exp run -S "set_history_params.horizon=365" -S "set_history_params.history=180"
dvc exp run -S "set_history_params.horizon=365" -S "set_history_params.history=365"
dvc exp run -S "set_history_params.horizon=365" -S "set_history_params.history=1095"

