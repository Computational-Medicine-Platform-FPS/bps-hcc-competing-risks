#!/bin/bash

# --> Predict outcome within 30 days (1 month) and every 2 month history
dvc exp run -S "set_history_params.history=180"
dvc exp run -S "set_history_params.history=365"
dvc exp run -S "set_history_params.history=545"

