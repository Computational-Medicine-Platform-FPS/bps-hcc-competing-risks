[2019,2020][2019,2020,2021]#!/bin/bash

# - Entrenamiento upto_from_:
# Use all years, first train with one year, test with the rest.
# Increase to training with two years, test with all but the two training years.
# Continue the pattern until training with every year but the test year.
# Use the same folds for train-test as in the normal pipeline train (20-fold)
dvc exp run -S "yearly_predictions_params.train_years=[2019]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2019,2020]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2019,2020,2021]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2019,2020,2021,2022]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2019,2020,2021,2022,2023]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2019,2020,2021,2022,2023,2024]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"

# - Entrenamiento from_:
# Use one year to train, test from the same year onwards.
dvc exp run -S "yearly_predictions_params.train_years=[2020,2021,2022,2023,2024]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2021,2022,2023,2024]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2022,2023,2024]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2023,2024]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"
dvc exp run -S "yearly_predictions_params.train_years=[2024]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023], [2024]]"

# Without 2024
dvc exp run -S "yearly_predictions_params.train_years=[2019,2020,2021,2022,2023]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023]]"
dvc exp run -S "yearly_predictions_params.train_years=[2020,2021,2022,2023,]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023]]"
dvc exp run -S "yearly_predictions_params.train_years=[2021,2022,2023,]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023]]"
dvc exp run -S "yearly_predictions_params.train_years=[2022,2023,]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023]]"
dvc exp run -S "yearly_predictions_params.train_years=[2023,]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023]]"
dvc exp run -S "yearly_predictions_params.train_years=[]" -S "yearly_predictions_params.test_years=[[2019], [2020], [2021], [2022], [2023]]"

