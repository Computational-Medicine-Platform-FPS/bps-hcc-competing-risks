#!/bin/bash

# Normal range we've been using
dvc exp run -S "set_population_params.start_date=2019-01-01" -S "set_population_params.end_date=2023-12-31"

# --> Use less starting years
dvc exp run -S "set_population_params.start_date=2019-01-01" -S "set_population_params.end_date=2024-12-31"
dvc exp run -S "set_population_params.start_date=2020-01-01" -S "set_population_params.end_date=2024-12-31"
dvc exp run -S "set_population_params.start_date=2021-01-01" -S "set_population_params.end_date=2024-12-31"
dvc exp run -S "set_population_params.start_date=2022-01-01" -S "set_population_params.end_date=2024-12-31"
dvc exp run -S "set_population_params.start_date=2023-01-01" -S "set_population_params.end_date=2024-12-31"

# --> Use less ending years
dvc exp run -S "set_population_params.start_date=2019-01-01" -S "set_population_params.end_date=2024-12-31"
dvc exp run -S "set_population_params.start_date=2019-01-01" -S "set_population_params.end_date=2023-12-31"
dvc exp run -S "set_population_params.start_date=2019-01-01" -S "set_population_params.end_date=2022-12-31"
dvc exp run -S "set_population_params.start_date=2019-01-01" -S "set_population_params.end_date=2021-12-31"
dvc exp run -S "set_population_params.start_date=2019-01-01" -S "set_population_params.end_date=2020-12-31"

