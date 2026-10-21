"""
Code to compare the model performance with literature scores.
"""

# %%
# -- Imports --
import argparse
import os
import pathlib
import shutil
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

from src.featurize import generate_features
from src.set_history import filter_history, get_date_columns
from src.survival.survival import set_segmentation
from src.train import combine_features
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
def main(
    params_file: str = "./params.yaml",
    params_segmentation: str = "./params_segmentation.yaml",
):
    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    history_params = params["set_history_params"]
    train_params = params["train_params"]
    evaluate_params = params["evaluate_params"]
    comparison_params = params["comparison_params"]
    segmentation_params = read_params(params_segmentation)

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_history = repo_data_folder / "history/"
    input_dir_train = repo_data_folder / "train/"
    input_dir_validate = repo_data_folder / "validate/"
    input_dir_scores = repo_data_folder / "scores_restricted/"
    output_dir = repo_data_folder / "compare_with_scores/"
    os.makedirs(output_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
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
    outcome_raw = pd.read_parquet(input_dir_history / "outcome.parquet")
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
            outcome_tmp = pl.DataFrame(outcome_raw)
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

        # Iterate over the scores
        for score in comparison_params["scores_to_compare"]:
            print(score)
            # load the data
            score_tmp = pl.read_parquet(
                input_dir_scores / f"restricted_{score}.parquet"
            )
            # Limit to patients in the test
            score_tmp = score_tmp.filter(pl.col("person_id").is_in(person_id_test))

            # Generate the survival data
            segmentation = segmentation_params["score_segmentation"]
            score_segmentation = {
                key: value for key, value in segmentation.items() if key == score
            }
            data_survival = set_segmentation(score_tmp, score_segmentation)
            # Append a label
            data_survival = data_survival.with_columns(
                pl.col("event")
                .cast(str)
                .replace(
                    {
                        "0": "CENSORED",
                        "1": "HCC",
                        "2": "DEATH/TRANSPLANT",
                    }
                )
                .alias("label")
            )

            # Retrieve the ML-outcome for these patients
            outcome_tmp = pl.DataFrame(outcome_raw)
            outcome_tmp = outcome_tmp.filter(pl.col("person_id").is_in(person_id_test))

            # Now, I already have the estimator, but I need to redo the features to align
            # with the index_date that is in the scores (which is the measurement date)
            # This means I have to:
            # 1. Retrieve data at clean population
            # 2. Restrict to data until the new index_date
            # 3. Generate features

            # %%
            ## == Set history stage ===================================
            # adaptation of params
            input_dir = repo_data_folder / "population_clean/"
            output_dir_history = output_dir / "history"
            os.makedirs(output_dir_history, exist_ok=True)
            horizon = 0
            history = 365 * 3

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

            validation_params = params["set_population_params"]
            # -- load relevant tables -----------------------------------------
            outcome = outcome_tmp

            # -- Restrict to history window -----------------------------------
            # Iterate over OMOP tables and erase any records outside the validation range
            print("Processing files...")

            file_list = os.listdir(input_dir)
            file_list = [f for f in file_list if f.endswith(".parquet")]

            for f in file_list:
                table_name = f.split(".")[0]

                # -- Do not process if we should not filter dates on this table
                if table_name in ignored_tables:
                    shutil.copyfile(
                        input_dir / f,
                        output_dir_history / f,
                    )
                    continue

                # -- Read the file
                print(f" Processing {table_name}")
                df = pl.read_parquet(input_dir / f)
                df = df.drop("__index_level_0__", strict=False)

                # -- Tranform table so it reflects number of days instead of dates
                start_date_col, _end_date_col = get_date_columns(df)

                df = df.join(outcome, on="person_id", how="inner").with_columns(
                    days_to_index=(
                        pl.col("index_date") - pl.col(start_date_col)
                    ).dt.total_days()
                )

                df = filter_history(
                    df, horizon, history, validation_params["static_type_concept_ids"]
                )

                # -- Remove columns from outcome to prevent data leaks
                outcome_cols = outcome.columns
                outcome_cols.remove("person_id")
                df = df.drop(outcome_cols)

                # -- Save
                df.write_parquet(output_dir_history / f)
            # =========================================================

            # %%
            # == featurization stage ==================================
            # Adaptation of the stage params
            input_dir = output_dir_history
            output_dir_features = output_dir / "features/"
            os.makedirs(output_dir_features, exist_ok=True)
            feat_params = params["featurize_params"]

            # -- Initial check ------------------------------------------------
            # Raise if nothing to apply
            apply_func = feat_params.get("apply_func", None)
            if apply_func is None:
                print("No function to apply.", flush=True)
                # Restore original stdout and close file
                sys.stdout = original_stdout
                tee.close()
                raise ValueError(
                    "No function to apply. See featurize_params section in params.yaml"
                )

            # -- Print params info --------------------------------------------
            print("Params used:", flush=True)
            for pname, pvalue in gen_params.items():
                print_params(pname, pvalue)
            for pname, pvalue in feat_params.items():
                print_params(pname, pvalue)

            # -- Apply functions ----------------------------------------------
            print("Generating features...", flush=True)
            features = generate_features(input_dir, feat_params)

            # -- Checks -------------------------------------------------------
            for output_name, df in features.items():
                print(f" {output_name} data shape:", df.shape)

            # -- Saving -------------------------------------------------------
            print(f"Saving to {output_dir_features}", flush=True)
            for output_name, df in features.items():
                df.to_parquet(output_dir_features / f"{output_name}.parquet")

            # %%
            # == Prediction ===========================================
            # Adapt parameters
            input_dir_features = output_dir_features
            # Now we recreate the feature preparation here and then use
            # the estimator from the test
            feature_df, _transformers = combine_features(
                input_dir_features, train_params
            )

            y_proba = estimator.predict_proba(feature_df)
            y_outcome = estimator.predict(feature_df)
            ebm_results = pd.DataFrame(
                {
                    "person_id": feature_df.index,
                    "ebm_proba_0": y_proba[:, 0],
                    "ebm_proba_1": y_proba[:, 1],
                    "ebm_proba_2": y_proba[:, 2],
                    "ebm_outcome": y_outcome,
                }
            )

            # %%
            # risk computation
            risks = y_test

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
