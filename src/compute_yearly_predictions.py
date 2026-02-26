"""
Standalone script to analyze how the model behaves when train and predict are
done on different years.

More clearly, the goal is to evaluate what happens with a model if:
- trains with year_1 (eg 2019)
    - predicts for year_2, year_3 and so on (eg 2020, 2021, ..)
- trains with year_1 onwards (eg 2019-)
    - predicts for the same years
    - Repeat increasing the starting year

To do this, we need to first create the population with as many years as
possible. This will fill the clean_population stage with all necessary data.

With that, we can now:
1. Train stage:
    1. Select the index_dates of the training years. Use the splits fron train.
    2. Restrict to train history window.
    3. Generate the features for the training years.
    4. Train using only the training years.
2. Test stage:
    1. Select the index_dates of the test years. Use the splits fron train.
    2. Restrict to test history window.
    3. Generate new features for the test years.
    4. Predict for test year.
3. Evaluate results
"""

import argparse

# %%
import os
import pathlib
import shutil
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from joblib import dump
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from src.featurize import generate_features
from src.models.models import models
from src.train import (
    build_pipeline,
    combine_features,
    load_outcome,
    log_data_summary,
    prepare_training_data,
)
from src.utils.files import read_params
from src.utils.tables import get_date_columns
from src.utils.TeeOutput import TeeOutput, print_params

# %%
# Functions for processing the history window
IGNORED_TABLES = frozenset(
    {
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
    }
)

train_stages = {
    # - Entrenamiento upto_from_:
    # Use all years, first train with one year, test with the rest.
    # Increase to training with two years, test with all but the two training years.
    # Continue the pattern until training with every year but the test year.
    # Use the same folds for train-test as in the normal pipeline train (20-fold)
    "train_upto_2019_test_from_2019": (
        [2019],
        [2019, 2020, 2021, 2022, 2023, 2024],
    ),
    "train_upto_2020_test_from_2020": (
        [2019, 2020],
        [2020, 2021, 2022, 2023, 2024],
    ),
    "train_upto_2021_test_from_2021": (
        [2019, 2020, 2021],
        [2021, 2022, 2023, 2024],
    ),
    "train_upto_2022_test_from_2022": (
        [2019, 2020, 2021, 2022],
        [2022, 2023, 2024],
    ),
    "train_upto_2023_test_from_2023": (
        [2019, 2020, 2021, 2022, 2023],
        [2023, 2024],
    ),
    "train_upto_2024_test_from_2024": (
        [2019, 2020, 2021, 2022, 2023, 2024],
        [2024],
    ),
    # - Entrenamiento from_:
    # Use one year to train, test from the same year onwards.
    "train_test_from_2019": (
        [2019, 2020, 2021, 2022, 2023, 2024],
        [2019, 2020, 2021, 2022, 2023, 2024],
    ),
    "train_test_from_2020": (
        [2020, 2021, 2022, 2023, 2024],
        [2020, 2021, 2022, 2023, 2024],
    ),
    "train_test_from_2021": (
        [2021, 2022, 2023, 2024],
        [2021, 2022, 2023, 2024],
    ),
    "train_test_from_2022": (
        [2022, 2023, 2024],
        [2022, 2023, 2024],
    ),
    "train_test_from_2023": (
        [2023, 2024],
        [2023, 2024],
    ),
    "train_test_from_2024": (
        [2024],
        [2024],
    ),
}


def filter_table_to_training_window(
    df: pl.DataFrame,
    train_patients: set,
    train_years: set,
) -> pl.DataFrame:
    """Filter a table to only include records for training patients within training years."""
    df = df.drop("__index_level_0__", strict=False)

    initial_count = df.height
    df = df.filter(pl.col("person_id").is_in(train_patients))
    print(f"  {initial_count:>7} initial records")
    print(f"  {df.height:>7} records after filtering by training patients")

    start_date_col, _ = get_date_columns(df)
    df = df.filter(pl.col(start_date_col).dt.year().is_in(train_years))
    print(f"  {df.height:>7} records after filtering by training years")

    return df


def filter_table_up_to_index_date(df, outcome_df):
    # Limit to dates starting strictly before index_date
    start_date, _ = get_date_columns(df)
    df = (
        df.join(
            outcome_df.select("person_id", "index_date"),
            on="person_id",
            how="left",
        )
        .filter(pl.col(start_date) < pl.col("index_date"))
        .drop("index_date")
    )
    return df


def process_history_tables(
    input_dir: pathlib.Path,
    history_dir: pathlib.Path,
    patients: set,
    years: set,
    outcome_df: pl.DataFrame,
) -> None:
    """Copy or filter parquet tables into the history directory."""
    parquet_files = [f for f in os.listdir(input_dir) if f.endswith(".parquet")]

    for filename in parquet_files:
        table_name = filename.split(".")[0]

        if table_name in IGNORED_TABLES:
            shutil.copyfile(input_dir / filename, history_dir / filename)
            continue

        print(f" Processing {table_name}")
        df = pl.read_parquet(input_dir / filename)
        df = filter_table_to_training_window(df, patients, years)
        df = filter_table_up_to_index_date(df, outcome_df)
        df.write_parquet(history_dir / filename)

    # Resave outcome train to ensure it is the correct one
    outcome_df.write_parquet(history_dir / "outcome.parquet")


# %%
def main(params_file: str = "./params.yaml"):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    feat_params = params["featurize_params"]
    train_params = params["train_params"]
    yearly_params = params["yearly_predictions_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "population_clean/"
    output_dir = repo_data_folder / "yearly_predictions/"
    os.makedirs(output_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # %%
    # -- Print params info --------------------------------------------
    print("Params used:", flush=True)
    for pname, pvalue in gen_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in feat_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in train_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in yearly_params.items():
        print_params(pname, pvalue)

    # %%
    print("Reading data...", flush=True)
    cv_results = joblib.load("data/train/cv_results.pkl")

    y = pd.read_parquet("data/train/y.parquet")
    X = pd.read_parquet("data/train/X.parquet")
    outcome = pl.read_parquet("data/population_clean/outcome.parquet")

    # %%
    train_stages_results = {}
    # Iterate over each experiment
    for train_stage_name, (train_years, test_years) in train_stages.items():

        # Iterate over each cv fold
        for idx_fold in range(len(cv_results["estimator"])):

            # Create the output dirs
            working_dirs = {
                "train_history_dir": output_dir
                / f"{train_stage_name}/{idx_fold}/train/history/",
                "train_features_dir": output_dir
                / f"{train_stage_name}/{idx_fold}/train/features/",
                "train_train_dir": output_dir
                / f"{train_stage_name}/{idx_fold}/train/train/",
                "test_history_dir": output_dir
                / f"{train_stage_name}/{idx_fold}/test/history/",
                "test_features_dir": output_dir
                / f"{train_stage_name}/{idx_fold}/test/features/",
                "test_metrics_dir": output_dir
                / f"{train_stage_name}/{idx_fold}/test/metrics/",
            }
            for folder_name, folder_path in working_dirs.items():
                os.makedirs(folder_path, exist_ok=True)

            # -- Train stage ------------------------------------------------------

            # -----------------------------------------------------------------
            # 1. Select the index_dates of the training years.

            # Get data splits
            train_idx = cv_results["indices"]["train"][idx_fold]
            # calib_idx = cv_results["indices"]["calib"][idx_fold]
            test_idx = cv_results["indices"]["test"][idx_fold]

            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            # X_calib, y_calib = X.iloc[calib_idx], y.iloc[calib_idx]
            X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

            # Get person_id
            X_train_f = X_train.reset_index().rename({"index": "person_id"}, axis=1)
            y_train_f = y_train.reset_index().rename({"index": "person_id"}, axis=1)
            # X_calib_f = X_calib.reset_index().rename({"index": "person_id"}, axis=1)
            # y_calib_f = y_calib.reset_index().rename({"index": "person_id"}, axis=1)
            X_test_f = X_test.reset_index().rename({"index": "person_id"}, axis=1)
            y_test_f = y_test.reset_index().rename({"index": "person_id"}, axis=1)

            # Generate a subset
            outcome_train = outcome.filter(
                pl.col("index_date").dt.year().is_in(train_years)
                & pl.col("person_id").is_in(X_train_f["person_id"])
            )
            train_patients = outcome_train.get_column("person_id").to_list()
            # -----------------------------------------------------------------
            # 2. Restrict to history window
            # In this case the history window is the full training years
            # Iterate over OMOP tables and erase any records outside the validation range
            print("Processing training tables...")
            process_history_tables(
                input_dir=input_dir,
                history_dir=working_dirs["train_history_dir"],
                patients=train_patients,
                years=train_years,
                outcome_df=outcome_train,
            )

            # -----------------------------------------------------------------
            # 3. Generate the features for the training years.
            print("Generating training features...")
            features = generate_features(working_dirs["train_history_dir"], feat_params)

            for output_name, df in features.items():
                print(f" {output_name} data shape:", df.shape)
                df.to_parquet(
                    working_dirs["train_features_dir"] / f"{output_name}.parquet"
                )

            # -----------------------------------------------------------------
            # 4. Train using only the training years.
            print(f"Training '{train_stage_name}-{idx_fold}' ...")

            # Extract outcome and features
            outcome_df = load_outcome(working_dirs["train_history_dir"])
            feature_df, transformers = combine_features(
                working_dirs["train_features_dir"], train_params
            )

            print("Preparing training data...", flush=True)
            X_train, y_train = prepare_training_data(feature_df, outcome_df)

            log_data_summary(outcome_df, X_train)

            # -- Configure pipeline
            print("Defining pipeline:", flush=True)
            scoring = {}
            clf = build_pipeline(
                train_params, gen_params, models, scoring, transformers
            )
            print(clf)

            clf.fit(X_train, y_train)

            # Save data and model
            with open(
                working_dirs["train_train_dir"] / f"model_{train_stage_name}.pkl", "wb"
            ) as f:
                dump(clf, f, protocol=5)
            # Save train data
            pd.DataFrame(X_train).to_parquet(
                working_dirs["train_train_dir"] / "X_train.parquet"
            )
            pd.DataFrame(y_train).to_parquet(
                working_dirs["train_train_dir"] / "y_train.parquet"
            )

            # -- Test stage ---------------------------------------------------

            # -----------------------------------------------------------------
            # 1. Select the index_dates of the test years.
            outcome_test = outcome.filter(
                pl.col("index_date").dt.year().is_in(test_years)
                & pl.col("person_id").is_in(X_test_f["person_id"])
            )
            test_patients = outcome_test.get_column("person_id").to_list()

            # -----------------------------------------------------------------
            # 2. Restrict to test history window.
            # In this case the history window is the full training years
            # Iterate over OMOP tables and erase any records outside the validation range
            print("Processing test tables...")
            process_history_tables(
                input_dir=input_dir,
                history_dir=working_dirs["test_history_dir"],
                patients=test_patients,
                years=test_years,
                outcome_df=outcome_test,
            )

            # -----------------------------------------------------------------
            # 3. Generate new features for the test years.
            print("Generating test features...")
            features = generate_features(working_dirs["test_history_dir"], feat_params)

            for output_name, df in features.items():
                print(f" {output_name} data shape:", df.shape)
                df.to_parquet(
                    working_dirs["test_features_dir"] / f"{output_name}.parquet"
                )

            # -----------------------------------------------------------------
            # 4. Predict for test year.
            print("Preparing test data...")

            # Extract outcome and features
            outcome_df = load_outcome(working_dirs["test_history_dir"])
            feature_df, transformers = combine_features(
                working_dirs["test_features_dir"], train_params
            )

            print("Preparing training data...", flush=True)
            X_test, y_test = prepare_training_data(feature_df, outcome_df)

            log_data_summary(outcome_df, X_test)

            y_proba = clf.predict_proba(X_test)[:, 1]

            # -----------------------------------------------------------------
            # -- Evaluate results -------------------------------------------------
            # Add the area under the curves
            roc_auc = roc_auc_score(y_test.values, y_proba)
            pr_auc = average_precision_score(y_test.values, y_proba)

            pl.DataFrame(
                {
                    "roc_auc": roc_auc,
                    "pr_auc": pr_auc,
                }
            ).write_csv(working_dirs["test_metrics_dir"] / "metrics.csv")

            # Save
            train_stages_results[train_stage_name] = {
                "idx_fold": idx_fold,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }

    # %%
    train_stages_results_df = (
        pd.DataFrame(train_stages_results)
        .reset_index()
        .melt(id_vars="index")
        .rename({"index": "metric", "variable": "Experiment"}, axis=1)
    )
    train_stages_results_df.to_parquet(output_dir / "train_stages_results.parquet")

    # %%
    # -- Restore original stdout and close file -----------------------
    sys.stdout = original_stdout
    tee.close()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train using the dataset.")
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file)
