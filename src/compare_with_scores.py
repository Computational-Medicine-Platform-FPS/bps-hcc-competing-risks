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
    X_train = pd.read_parquet(input_dir_train / "X.parquet")
    y_train = pd.read_parquet(input_dir_train / "y.parquet")
    outcome_raw = pd.read_parquet(input_dir_history / "outcome.parquet")
    optimal_thresholds = pl.read_csv(input_dir_validate / "optimal_thresholds.csv")
    score_raw = pd.read_parquet(repo_data_folder / "scores_raw/scores.parquet")
    event_raw = pd.read_parquet(repo_data_folder / "scores_raw/events.parquet")

    # Unpack parameters
    N_CLASSES = len(set(y_train["outcome"]))
    CLASSES = evaluate_params["classes"]
    N_REPEATS = train_params["n_repeats"]
    N_FOLDS = train_params["n_folds"]

    # Generate variables relevant to class loops for binary and multiclass
    classes_available = {c: CLASSES[c] for c in sorted(y_train["outcome"].unique())}
    # In the binary case, we add a fake class so labelbinarize always return a proper vector
    if N_CLASSES == 2:
        classes_available.update({99: "fake"})
    classes_to_loop = {1: CLASSES[1]} if N_CLASSES == 2 else CLASSES

    # %%
    # -- Collect metrics per fold -------------------------------------
    print("Computing metrics...", flush=True, end="")
    # Go over the folds collecting metrics
    results = []

    for idx in range(N_REPEATS * N_FOLDS):

        # Retrieve fold data
        cv_results = joblib_load(input_dir_train / f"models/cv_results_{idx}.pkl")
        estimator = cv_results["estimator"]
        splits_data = get_splits(cv_results, X_train, y_train)

        # Open only the test data
        person_id_test = splits_data["test"]["person_id"]

        # -- Retrieve the score and predict at that point
        # -- This requires redoing the features for that specific point in time

        # Iterate over the scores
        for score in comparison_params["scores_to_compare"]:
            results_tmp = {"idx": idx, "score": score}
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
            outcome = score_tmp

            # -- Restrict to history window -----------------------------------
            # Iterate over OMOP tables and erase any records outside the validation range
            # print("Processing files...")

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
                # print(f" Processing {table_name}")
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
                # print("No function to apply.", flush=True)
                # Restore original stdout and close file
                sys.stdout = original_stdout
                tee.close()
                raise ValueError(
                    "No function to apply. See featurize_params section in params.yaml"
                )

            # # -- Print params info --------------------------------------------
            # print("Params used:", flush=True)
            # for pname, pvalue in gen_params.items():
            #     print_params(pname, pvalue)
            # for pname, pvalue in feat_params.items():
            #     print_params(pname, pvalue)

            # -- Apply functions ----------------------------------------------
            # print("Generating features...", flush=True)
            features = generate_features(input_dir, feat_params)

            # # -- Checks -------------------------------------------------------
            # for output_name, df in features.items():
            #     print(f" {output_name} data shape:", df.shape)

            # -- Saving -------------------------------------------------------
            # print(f"Saving to {output_dir_features}", flush=True)
            for output_name, df in features.items():
                df.to_parquet(output_dir_features / f"{output_name}.parquet")

            #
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
            ebm_results = pl.DataFrame(
                {
                    "person_id": feature_df.index,
                    "ebm_proba_0": y_proba[:, 0],
                    "ebm_proba_1": y_proba[:, 1],
                    "ebm_proba_2": y_proba[:, 2],
                    "ebm_outcome": y_outcome,
                }
            )
            # Define two groups within the ebm
            # A) HCC risk: for outcome == 1
            # B) no HCC risk: for the rest
            ebm_results = ebm_results.with_columns(
                pl.when(pl.col("ebm_outcome") == 1)
                .then(pl.lit("HCC_risk"))
                .otherwise(pl.lit("No_HCC_risk"))
                .alias("ebm_group")
            )

            #
            # risk computation
            risks = data_survival.join(
                ebm_results, on="person_id", how="left"
            ).to_pandas()

            # Define columns
            GROUP_COL_score = f"{score}_group"
            GROUP_COL_ebm = "ebm_group"
            TIME_COL = "months_since_index_date"
            EVENT_COL = "event"
            EVENT_LABEL = "label"

            # == Gray test ============================================
            gray_test_tmp = {}

            # Gray test score
            gray_res = gray_test(
                time=risks[TIME_COL],
                event=risks[EVENT_COL],
                group=risks[GROUP_COL_score],
                cause=1,  # Event code identifying the cause of interest.
            )
            gray_test_tmp[f"gray_test"] = gray_res

            # Gray test ebm
            gray_res = gray_test(
                time=risks[TIME_COL],
                event=risks[EVENT_COL],
                group=risks[GROUP_COL_ebm],
                cause=1,  # Event code identifying the cause of interest.
            )
            gray_test_tmp[f"gray_test_ebm"] = gray_res

            results_tmp.update(gray_test_tmp)

            # == CIF ==================================================
            cif_results_tmp = {}

            # -- Score computation
            group_list = risks[GROUP_COL_score].unique()
            for group in group_list:

                mask = risks[GROUP_COL_score] == group
                times = risks.loc[mask, TIME_COL]
                events = risks.loc[mask, EVENT_COL]

                ci = CumulativeIncidence().fit(time=times, event=events)

                cif_results_tmp[f"{score}_{group}"] = ci

            # ebm computation
            group_list = risks[GROUP_COL_ebm].unique()
            for group in group_list:

                mask = risks[GROUP_COL_ebm] == group
                times = risks.loc[mask, TIME_COL]
                events = risks.loc[mask, EVENT_COL]

                ci = CumulativeIncidence().fit(time=times, event=events)

                cif_results_tmp[f"ebm_{group}"] = ci

            # Update the temporary dict
            results_tmp.update(cif_results_tmp)

            # Append to the final list
            results.append(results_tmp)

    # %%
    # == Plot =========================================================
    MAX_TIME = 60
    # Style per group: (color, linestyle).
    STYLES = {
        # Toronto score: Blues, light -> dark
        "toronto_score_low_risk": ("#94c4df", "-"),
        "toronto_score_int_risk": ("#3585bf", "-"),
        "toronto_score_high_risk": ("#083c7d", "-"),
        # aMAP risk score: Greens, light -> dark
        "aMAP_risk_score_low_risk": ("#98d594", "-"),
        "aMAP_risk_score_high_risk": ("#005321", "-"),
        # EBM: Oranges, light -> dark, dashed
        "ebm_No_HCC_risk": ("#fda762", "--"),
        "ebm_HCC_risk": ("#8e2d04", "--"),
    }
    DEFAULT_STYLE = ("gray", ":")  # fallback so unknown groups still plot

    # Code
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    axes_dict = {"toronto_score": axes[0], "aMAP_risk_score": axes[1]}

    for result in results:
        # Retrieve the data
        score_lbl = result["score"]

        score_groups = [g for g in result.keys() if g.startswith(score_lbl)]
        ebm_groups = [g for g in result.keys() if g.startswith("ebm")]

        # Plot the normal groups
        for g in score_groups:
            est = result[g]
            if est.curves_:
                curve = est.curves_[(None, 1)]
                x = np.asarray(curve.times)
                y = np.asarray(curve.cif)
            else:
                x = [0]
                y = [0]

            # Extend curve to end of follow-up
            if len(x) > 0 and x[-1] < MAX_TIME:
                x = np.append(x, MAX_TIME)
                y = np.append(y, y[-1])

            # Plot the curve

            color, ls = STYLES.get(g, DEFAULT_STYLE)
            axes_dict[score_lbl].step(
                x, y, where="post", linewidth=1, label=g, color=color, linestyle=ls
            )

        # Plot the ebm groups
        for g in ebm_groups:
            est = result[g]
            if est.curves_:
                curve = est.curves_[(None, 1)]
                x = np.asarray(curve.times)
                y = np.asarray(curve.cif)
            else:
                x = [0]
                y = [0]
                continue

            x = np.asarray(curve.times)
            y = np.asarray(curve.cif)
            # Extend curve to end of follow-up
            if len(x) > 0 and x[-1] < MAX_TIME:
                x = np.append(x, MAX_TIME)
                y = np.append(y, y[-1])

            color, ls = STYLES.get(g, DEFAULT_STYLE)
            axes_dict[score_lbl].step(
                x, y, where="post", linewidth=1, label=g, color=color, linestyle=ls
            )

        if result["idx"] == 0:
            axes_dict[score_lbl].legend()
            axes_dict[score_lbl].set_title(f"{score} vs ebm")

    plt.tight_layout()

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
