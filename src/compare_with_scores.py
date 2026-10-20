"""
Code to compare the model performance with literature scores.
"""

# %%
# -- Imports --
import argparse
import os
import pathlib
import sys
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from comprisk import CumulativeIncidence, FineGrayRegression, Surv, gray_test
from dvclive import Live
from joblib import load as joblib_load
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

from src.utils.files import read_params
from src.utils.metrics import (
    calculate_confusion_matrix_metrics,
    compute_classification_metrics,
    get_splits,
    plot_roc_pr_curves,
    print_metrics_summary,
)
from src.utils.TeeOutput import TeeOutput, print_params

# %%
# -- Constant definitions --
CLASS_COLORS = {0: "#4C72B0", 1: "#DD8452", 2: "#55A868"}


# %%
def main(params_file: str = "./params.yaml"):
    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    history_params = params["set_history_params"]
    train_params = params["train_params"]
    evaluate_params = params["evaluate_params"]
    comparison_params = params["comparison_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_history = repo_data_folder / "history/"
    input_dir_train = repo_data_folder / "train/"
    input_dir_validate = repo_data_folder / "validate/"
    input_dir_scores = repo_data_folder / "scores_restricted/"
    save_dir = repo_data_folder / "evaluate/"
    os.makedirs(save_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # %%
    # -- Print params info --------------------------------------------
    print("Params used:", flush=True)
    for pname, pvalue in evaluate_params.items():
        print_params(pname, pvalue)

    # %%
    # -- Read data ----------------------------------------------------
    print("Reading data...", flush=True)
    X = pd.read_parquet(input_dir_train / "X.parquet")
    y = pd.read_parquet(input_dir_train / "y.parquet")
    outcome = pd.read_parquet(input_dir_history / "outcome.parquet")
    optimal_thresholds = pl.read_csv(input_dir_validate / "optimal_thresholds.csv")
    score_raw = pd.read_parquet(repo_data_folder / "scores_raw/scores.parquet")
    event_raw = pd.read_parquet(repo_data_folder / "scores_raw/events.parquet")

    # Unpack parameters
    N_CLASSES = len(set(y["outcome"]))
    CLASSES = evaluate_params["classes"]
    N_REPEATS = train_params["n_repeats"]
    N_FOLDS = train_params["n_folds"]

    # Generate variables relevant to class loops for binary and multiclass
    classes_available = {c: CLASSES[c] for c in sorted(y["outcome"].unique())}
    # In the binary case, we add a fake class so labelbinarize always return a proper vector
    if N_CLASSES == 2:
        classes_available.update({99: "fake"})
    classes_to_loop = {1: CLASSES[1]} if N_CLASSES == 2 else CLASSES

    # %%
    # -- Collect metrics per fold -------------------------------------
    print("Computing metrics...", flush=True, end="")
    # Go over the folds collecting metrics
    metrics_rows = []  # one row per (fold, split, class, metric)
    folds_aucs_points = []

    for idx in range(N_REPEATS * N_FOLDS):

        # Retrieve fold data
        cv_results = joblib_load(input_dir_train / f"models/cv_results_{idx}.pkl")
        estimator = cv_results["estimator"]
        splits_data = get_splits(cv_results, X, y)

        # Open only the test data
        person_id_test = splits_data["test"]["person_id"]
        X_test = splits_data["test"]["X"].copy()
        y_test = splits_data["test"]["y"].copy()
        # Compute probabilities of the model
        y_proba = estimator.predict_proba(X_test)
        y_proba = pd.DataFrame({"y_proba": y_proba[:, 1]})  # Get HCC predictions

        # Add now the person_id for reference
        X_test.insert(0, "person_id", person_id_test)
        y_test.insert(0, "person_id", person_id_test)
        y_proba.insert(0, "person_id", person_id_test)

        # %%
        # ## Option A
        # -- Use the existing features and compare the predictions
        # -- with the closest existing score
        for score in comparison_params["scores_to_compare"]:
            # Limit score to patient in test and relevant measurements
            score_tmp = pl.DataFrame(score_raw)
            score_tmp = score_tmp.filter(
                pl.col("person_id").is_in(person_id_test) & pl.col(score).is_not_null()
            )

            # Retrieve the ML-outcome for these patients
            outcome_tmp = pl.DataFrame(outcome)
            outcome_tmp = outcome_tmp.filter(
                pl.col("person_id").is_in(person_id_test)
            ).with_columns(
                (
                    pl.col("index_date") - timedelta(days=history_params["horizon"])
                ).alias("prediction_date")
            )

            # Join both to see how it is
            df = score_tmp.join(
                outcome_tmp,
                on="person_id",
                how="left",
            )

            # Compute the delta
            df = df.with_columns(
                (pl.col("measurement_date") - pl.col("prediction_date"))
                .dt.total_days()
                .alias("meas_to_pred_days")
            ).with_columns(
                pl.col("meas_to_pred_days").abs().alias("meas_to_pred_days_abs")
            )

            # Limit to relevant results
            df = (
                df.group_by("person_id")
                # Pick the row closest to the prediction date
                .agg(pl.all().sort_by("meas_to_pred_days_abs").first())
                # remove anything further than 6 months
                .filter(pl.col("meas_to_pred_days_abs") <= 180)
            )

            # Get relevant features
            risks = df.select(
                "person_id", "outcome", "index_date", "measurement_date", score
            )

            # (!!)
            # This has an issue.
            # I am getting the closest dates to prediction time. If i am to compute the
            # competitive risks, this wont work as it is only going to be 180 days at most
            # since the measurement until the prediction date by construction.
            # (180+horizon days until index_date)
            # This severely limits the possibilities of the score. I need to go to option B

        # %%
        # ## Option B
        # -- Retrieve the score and predict at that point
        # -- This requires redoing the features for that specific point in time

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
