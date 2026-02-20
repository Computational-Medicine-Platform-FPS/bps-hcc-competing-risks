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
    4. Predict for test year.
3. Evaluate results
"""

# %%
import os
import pathlib
import shutil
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
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, SelectPercentile
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from src.featurize import generate_features
from src.models.models import models
from src.preprocessors.columnvalidator import ColumnValidator
from src.preprocessors.preprocessors import preprocessors
from src.train import (
    build_pipeline,
    combine_features,
    load_outcome,
    log_data_summary,
    prepare_training_data,
)
from src.utils.files import read_params
from src.utils.metrics import calculate_confusion_matrix_metrics
from src.utils.tables import get_date_columns, getfilter_type_concept

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# -- Load Data --
rev = "wrath-amie"

with dvc.api.open("params.yaml", rev=rev, mode="rb") as f:
    params = yaml.safe_load(f)
    gen_params = params["general_params"]
    feat_params = params["featurize_params"]
    train_params = params["train_params"]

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

# %%
# Full pipeline

# -- Train stage ------------------------------------------------------
train_stages = {
    # "train_2019_test_2020": ([2019], [2020]),
    # "train_2020_test_2021": ([2020], [2021]),
    # "train_2021_test_2022": ([2021], [2022]),
    # "train_2022_test_2023": ([2022], [2023]),
    # "train_2023_test_2024": ([2023], [2024]),
    # "train_2019_test_from_2020": ([2019], [2020, 2021, 2022, 2023, 2024]),
    # "train_2020_test_from_2021": ([2020], [2021, 2022, 2023, 2024]),
    # "train_2021_test_from_2022": ([2021], [2022, 2023, 2024]),
    # "train_2022_test_from_2023": ([2022], [2023, 2024]),
    # "train_2023_test_from_2024": ([2023], [2024]),
    # "train_upto_2019_test_2020": ([2019], [2020]),
    # "train_upto_2020_test_2021": ([2019, 2020], [2021]),
    # "train_upto_2021_test_2022": ([2019, 2020, 2021], [2022]),
    # "train_upto_2022_test_2023": ([2019, 2020, 2021, 2022], [2023]),
    # "train_upto_2023_test_2024": ([2019, 2020, 2021, 2022, 2023], [2024]),
    # - Entrenamiento upto_from_:
    # Use all years, first train with one year, test with the rest.
    # Increase to training with two years, test with all but the two training years.
    # Continue the pattern until training with every year but the test year.
    # Use the same folds for train-test as in the normal pipeline train (20-fold)
    "train_upto_2019_test_from_2020": ([2019], [2020, 2021, 2022, 2023, 2024]),
    "train_upto_2020_test_from_2021": ([2019, 2020], [2021, 2022, 2023, 2024]),
    "train_upto_2021_test_from_2022": ([2019, 2020, 2021], [2022, 2023, 2024]),
    "train_upto_2022_test_from_2023": ([2019, 2020, 2021, 2022], [2023, 2024]),
    "train_upto_2023_test_from_2024": ([2019, 2020, 2021, 2022, 2023], [2024]),
}

train_stages_results = {}
for train_stage_name, (train_years, test_years) in train_stages.items():

    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "population_clean/"
    output_dir = repo_data_folder / "yearly_predictions/"

    # Create the output dirs
    train_history_dir = output_dir / f"{train_stage_name}/train/history/"
    train_features_dir = output_dir / f"{train_stage_name}/train/features/"
    train_train_dir = output_dir / f"{train_stage_name}/train/train/"
    os.makedirs(train_history_dir, exist_ok=True)
    os.makedirs(train_features_dir, exist_ok=True)
    os.makedirs(train_train_dir, exist_ok=True)

    # -----------------------------------------------------------------
    # 1. Select the index_dates of the training years.
    outcome_train = outcome.filter(pl.col("index_date").dt.year().is_in(train_years))
    train_patients = outcome_train.get_column("person_id").to_list()

    # -----------------------------------------------------------------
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

    for f in file_list:
        table_name = f.split(".")[0]

        # -- Do not process if we should not filter dates on this table
        if table_name in ignored_tables:
            shutil.copyfile(
                input_dir / f,
                train_history_dir / f,
            )
            continue

        # Read the file
        print(f" Processing {table_name}")
        df = pl.read_parquet(input_dir / f)
        df = df.drop("__index_level_0__", strict=False)
        print(f"  {df.height:>7} initial records")

        # Leave only patients in the training set
        df = df.filter(pl.col("person_id").is_in(train_patients))
        print(
            f"  {df.height:>7} records left after filtering by patient in training years"
        )

        # Leave only records within the training years
        start_date_col, _end_date_col = get_date_columns(df)
        df = df.filter(pl.col(start_date_col).dt.year().is_in(train_years))
        print(
            f"  {df.height:>7} records left after filtering by records in training years"
        )

        # Save
        df.write_parquet(train_history_dir / f)

    # Resave outcome train to make sure it is the corret one
    outcome_train.write_parquet(train_history_dir / "outcome.parquet")

    # -----------------------------------------------------------------
    # 3. Generate the features for the training years.
    print("Generating training features...")
    features = generate_features(train_history_dir, feat_params)

    for output_name, df in features.items():
        print(f" {output_name} data shape:", df.shape)
        df.to_parquet(train_features_dir / f"{output_name}.parquet")

    # -----------------------------------------------------------------
    # 4. Train using only the training years.
    print("Training...")

    # Extract outcome and features
    outcome_df = load_outcome(train_history_dir)
    feature_df, transformers = combine_features(train_features_dir, train_params)

    print("Preparing training data...", flush=True)
    X_train, y_train = prepare_training_data(feature_df, outcome_df)

    log_data_summary(outcome_df, X_train)

    # -- Configure pipeline
    print("Defining pipeline:", flush=True)
    scoring = {}
    clf = build_pipeline(train_params, gen_params, models, scoring, transformers)
    print(clf)

    clf.fit(X_train, y_train)

    # Save data and model
    with open(train_train_dir / f"model_{train_stage_name}.pkl", "wb") as f:
        dump(clf, f, protocol=5)
    # Save train data
    pd.DataFrame(X_train).to_parquet(train_train_dir / "X_train.parquet")
    pd.DataFrame(y_train).to_parquet(train_train_dir / "y_train.parquet")

    # -----------------------------------------------------------------
    # -- Test stage ---------------------------------------------------
    # Create the output dirs
    test_history_dir = output_dir / f"{train_stage_name}/test/history/"
    test_features_dir = output_dir / f"{train_stage_name}/test/features/"
    test_predict_dir = output_dir / f"{train_stage_name}/test/train/"
    os.makedirs(test_history_dir, exist_ok=True)
    os.makedirs(test_features_dir, exist_ok=True)
    os.makedirs(test_predict_dir, exist_ok=True)

    # -----------------------------------------------------------------
    # 1. Select the index_dates of the test years.
    outcome_test = outcome.filter(pl.col("index_date").dt.year().is_in(test_years))
    test_patients = outcome_test.get_column("person_id").to_list()

    # -----------------------------------------------------------------
    # 2. Restrict to test history window.
    # In this case the history window is the full training years
    # Iterate over OMOP tables and erase any records outside the validation range
    print("Processing test tables...")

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

    for f in file_list:
        table_name = f.split(".")[0]

        # -- Do not process if we should not filter dates on this table
        if table_name in ignored_tables:
            shutil.copyfile(
                input_dir / f,
                test_history_dir / f,
            )
            continue

        # Read the file
        print(f" Processing {table_name}")
        df = pl.read_parquet(input_dir / f)
        df = df.drop("__index_level_0__", strict=False)
        print(f"  {df.height:>7} initial records")

        # Leave only patients in the test set
        df = df.filter(pl.col("person_id").is_in(test_patients))
        print(f"  {df.height:>7} records left after filtering by patient in test years")

        # Leave only records within the test years
        start_date_col, _end_date_col = get_date_columns(df)
        df = df.filter(pl.col(start_date_col).dt.year().is_in(test_years))
        print(f"  {df.height:>7} records left after filtering by records in test years")

        # Save
        df.write_parquet(test_history_dir / f)

    # Resave outcome train to make sure it is the corret one
    outcome_test.write_parquet(test_history_dir / "outcome.parquet")

    # -----------------------------------------------------------------
    # 3. Generate new features for the test years.
    print("Generating test features...")
    features = generate_features(test_history_dir, feat_params)

    for output_name, df in features.items():
        print(f" {output_name} data shape:", df.shape)
        df.to_parquet(test_features_dir / f"{output_name}.parquet")

    # -----------------------------------------------------------------
    # 4. Predict for test year.
    print("Preparing test data...")

    # Extract outcome and features
    outcome_df = load_outcome(test_history_dir)
    feature_df, transformers = combine_features(test_features_dir, train_params)

    print("Preparing training data...", flush=True)
    X_test, y_test = prepare_training_data(feature_df, outcome_df)

    log_data_summary(outcome_df, X_test)

    y_proba = clf.predict_proba(X_test)[:, 1]

    # -----------------------------------------------------------------
    # -- Evaluate results -------------------------------------------------
    # Add the area under the curves
    roc_auc = roc_auc_score(y_test.values, y_proba)
    pr_auc = average_precision_score(y_test.values, y_proba)

    # Save
    train_stages_results[train_stage_name] = {"roc_auc": roc_auc, "pr_auc": pr_auc}

# %%
train_stages_results_df = (
    pd.DataFrame(train_stages_results)
    .reset_index()
    .melt(id_vars="index")
    .rename({"index": "metric", "variable": "Experiment"}, axis=1)
)
train_stages_results_df.to_parquet(output_dir / "train_stages_results.parquet")
