"""
Standalone script to analyze how the model behaves when train and predict are
done on different years.

More clearly, the goal is to evaluate what happens with a model if:
- trains with year_1 (eg 2019)
    - predicts for year_2, year_3 and so on (eg 2020, 2021, ..)
- trains with year_1 and year_2 (eg 2019-2020)
    - predicts for year_3 and so on (eg 2021, ...)


To do this, we need to first create the population with as many years as
possible. This will fill the clean_population stage with all necessary data.

With that, we can now:
1. Train stage:
    1. Select the index_dates of the training years.
    2. Restrict to train history window.
    3. Generate the features for the training years.
    4. Train using only the training years.
2. Test stage:
    1. Select the index_dates of the test years.
    2. Restrict to test history window.
    3. Generate new features for the test years.
    3. Predict for each subsequent test year.
3. Evaluate results
"""

# %%
import os
import pathlib
import warnings

import dvc.api
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import yaml
from dotenv import find_dotenv
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

from src.featurize import generate_features
from src.utils.files import read_params
from src.utils.metrics import calculate_confusion_matrix_metrics
from src.utils.tables import get_date_columns, getfilter_type_concept

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# -- Load Data --
rev = "livid-vine"

with dvc.api.open("params.yaml", rev=rev, mode="rb") as f:
    params = yaml.safe_load(f)
    gen_params = params["general_params"]
    feat_params = params["featurize_params"]

with dvc.api.open("data/train/cv_results.pkl", rev=rev, mode="rb") as f:
    cv_results = joblib.load(f)

# Load the model trained on all data
with dvc.api.open("data/train/best_model.pkl", rev=rev, mode="rb") as f:
    best_model = joblib.load(f)

with dvc.api.open("data/train/y.parquet", rev=rev, mode="rb") as f:
    y = pl.read_parquet(f)
with dvc.api.open("data/train/X.parquet", rev=rev, mode="rb") as f:
    X = pl.read_parquet(f)
with dvc.api.open("data/history/outcome.parquet", rev=rev, mode="rb") as f:
    outcome = pl.read_parquet(f)
    outcome = outcome.rename({"outcome": "y_true"})

# %%
# -- Train stage ------------------------------------------------------
train_years = [2019]

repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
input_dir = repo_data_folder / "population_clean/"
output_dir = repo_data_folder / "yearly_predictions/"
os.makedirs(output_dir, exist_ok=True)

# %%
# 1. Select the index_dates of the training years.
train_patients = (
    outcome.filter(pl.col("index_date").dt.year().is_in(train_years))
    .get_column("person_id")
    .to_list()
)

# %%
# 2. Restrict to history window
# In this case the history window is the full training years
# Iterate over OMOP tables and erase any records outside the validation range
print("Processing training tables...")

# Start the list of files
file_list = os.listdir(input_dir)
# Get only parquet files
file_list = [f for f in file_list if f.endswith(".parquet")]
# Some tables have dates, but they should not be restricted
ignored_tables = [
    "PERSON",
    "PROVIDER",
    "CONCEPT",
    "CONCEPT_RELATIONSHIP",
    "VOCABULARY",
    "COHORT_DEFINITION",
    "COHORT",
    "CDM_SOURCE",
    "OBSERVATION_PERIOD",
    "output",
    "outcome",
    "LOCATION",
]
file_list = [f for f in file_list if not f.split(".")[0] in ignored_tables]

for f in file_list:
    table_name = f.split(".")[0]

    # Read the file
    print(f" Processing {table_name}")
    df = pl.read_parquet(input_dir / f)
    df = df.drop("__index_level_0__", strict=False)
    print(f"  {df.height:>7} initial records")

    # Leave only patients in the training set
    df = df.filter(pl.col("person_id").is_in(train_patients))
    print(f"  {df.height:>7} records left after filtering by patient in training years")

    # Leave only records within the training years
    start_date_col, _end_date_col = get_date_columns(df)
    df = df.filter(pl.col(start_date_col).dt.year().is_in(train_years))
    print(f"  {df.height:>7} records left after filtering by records in training years")

    # Save
    df.write_parquet(output_dir / f)

# %%
# 3. Generate the features for the training years.
print("Generating training features...")
features = generate_features(input_dir, feat_params)

for output_name, df in features.items():
    print(f" {output_name} data shape:", df.shape)
    df.to_parquet(output_dir / f"{output_name}.parquet")
