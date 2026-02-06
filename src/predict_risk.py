"""
Code to train the model in the pipeline.
Relies on the parameters on params.yaml
"""

# %%
import argparse
import os
import pathlib
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from lifelines import AalenJohansenFitter, KaplanMeierFitter, NelsonAalenFitter
from lifelines.plotting import add_at_risk_counts
from sklearn.compose import ColumnTransformer

from src.preprocessors.preprocessors import preprocessors
from src.scores.dataprep import retrieve_cirrhosis_dates
from src.survival.survival import (
    fit_Aalen_Johansen,
    fit_Kaplan_Meier,
    fit_Nelson_Aalen,
    set_segmentation,
)
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params

warnings.filterwarnings("ignore", category=UserWarning)


# %%
def main(params_file: str = "./params.yaml"):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    train_params = params["train_params"]
    predict_risk_params = params["predict_risk_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_popclean = repo_data_folder / "population_clean/"
    input_dir_train = repo_data_folder / "train/"
    output_dir = repo_data_folder / "predict_risk/"
    os.makedirs(output_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # %%
    # -- Print params info --------------------------------------------
    print("Params used:", flush=True)
    for pname, pvalue in params["set_history_params"].items():
        print_params(pname, pvalue)
    for pname, pvalue in predict_risk_params.items():
        print_params(pname, pvalue)

    # %%
    # -- Read data ----------------------------------------------------
    print("Reading data...", flush=True)
    # == Load the data ==
    cv_results = joblib.load(input_dir_train / "cv_results.pkl")
    y = pd.read_parquet(input_dir_train / "y.parquet")
    X = pd.read_parquet(input_dir_train / "X.parquet")
    outcome = pd.read_parquet(input_dir_popclean / "outcome.parquet").set_index(
        "person_id"
    )

    # %%
    # -- Retrieve the test population ---------------------------------
    print("Retrieving test population...", flush=True)
    # Define split number
    idx_split = predict_risk_params["idx_split"]

    # Get data splits
    train_idx = cv_results["indices"]["train"][idx_split]
    test_idx = cv_results["indices"]["test"][idx_split]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    # Get person_id
    X_train = X_train.reset_index().rename({"index": "person_id"}, axis=1)
    y_train = y_train.reset_index().rename({"index": "person_id"}, axis=1)
    X_test = X_test.reset_index().rename({"index": "person_id"}, axis=1)
    y_test = y_test.reset_index().rename({"index": "person_id"}, axis=1)

    # %%
    print("Computing predictions...", flush=True)
    # Get the model
    model_split = cv_results["estimator"][idx_split]

    # Predict
    y_pred = pd.DataFrame(model_split.predict(X_test))
    y_pred_proba = pd.DataFrame(model_split.predict_proba(X_test))

    # Rename columns
    y_pred.columns = ["outcome_pred"]
    y_pred_proba.columns = ["Prob_0", "Prob_1"]

    # concat the initial X_test so we have the person_id
    pred_risk = pd.concat([X_test[["person_id"]], y_pred, y_pred_proba], axis=1)

    if train_params["model"]["name"] == "ebm":
        # To obtain the scores that the ebm gives, we need to use
        # .predict_with_uncertainty()
        # The preprocessors does not have this method, so we transform
        # first and then use the model.
        # (!) There is a final preprocessor that right now is passthrough,
        # We ignore it.
        X_test_step = X_test
        for i in range(len(model_split) - 1):
            try:
                X_test_step = model_split[i].transform(X_test_step)
            except AttributeError:  # This means is a 'passthrough'
                pass
        # Now predict
        y_pred_scores = model_split[-1].predict_with_uncertainty(X_test_step)
        y_pred_scores = pd.DataFrame(y_pred_scores)
        # Rename columns
        y_pred_scores.columns = ["ebm_score_mean", "ebm_score_unc"]

        # concat the initial X_test so we have the person_id
        pred_risk = pd.concat([pred_risk, y_pred_scores], axis=1)

    # Convert to polars
    pred_risk = pl.DataFrame(pred_risk)

    # %%
    print("Building survival data...", flush=True)
    # Do a first try with the time since cirrhosis to hcc or index_date
    cirrhosis_dates = retrieve_cirrhosis_dates()

    data_survival = pred_risk
    print(data_survival["person_id"].n_unique(), "patients in the test split")

    data_survival = data_survival.join(
        cirrhosis_dates, on="person_id", how="left"
    ).drop_nulls(subset=["cirrhosis_date"])
    print(data_survival["person_id"].n_unique(), "patients with cirrhosis date")

    data_survival = data_survival.join(
        pl.DataFrame(outcome.reset_index()), on="person_id", how="left"
    ).drop_nulls(subset=["index_date"])
    print(data_survival["person_id"].n_unique(), "patients with valid index_date date")

    data_survival = (
        data_survival.with_columns(
            (pl.col("index_date") - pl.col("cirrhosis_date"))
            .dt.total_days()
            .alias("days_to_index")
        )
        .with_columns((pl.col("days_to_index") / 30).alias("months_to_index"))
        .filter(pl.col("months_to_index") > 0)
    )
    print(
        data_survival["person_id"].n_unique(),
        "patients with index_date after cirrhosis",
    )
    # TODO:
    # Check these ppl with index_date after cirrhosis.
    # - It can happen since the index_date is random, so it might happen before the
    #   cirrhosis date which is ignored by the model.
    # - We also need to check if this is what we are actually looking for.
    #   In reality, we are predicting the hcc at horizon days from index_date, not
    #   since the cirrhosis date.

    # %%
    print(" Apply segmentation...", flush=True)
    segmentation = {
        # "outcome_pred": {"low_risk": (0.0, 0.5), "high_risk": (0.5, 1.1)},
        # "Prob_0": {
        #     "low_risk": (0, 0.9),
        #     "high_risk": (0.9, 1.0),
        # },
        "Prob_1": {
            "low_risk": (0, 0.09),
            "high_risk": (0.09, 1.0),
        },
        "ebm_score_mean": {
            "low_risk": (-100, -2),
            "high_risk": (-2, 100),
        },
    }
    data_survival = set_segmentation(data_survival, segmentation)

    # %%
    print(" Fitting the estimators... ", flush=True)

    # First we need to adapt pred_risk to what the fitters expect

    print("  Kaplan Meier... ", flush=True, end="")
    surv_params = {
        "duration_col": "months_to_index",
        "max_duration": predict_risk_params["max_duration"],
    }

    for set_score in segmentation:
        print(f" Setting segmentation for {set_score}... ", flush=True)
        # Using just predicted outcomes
        score_segmentation = {
            key: value for key, value in segmentation.items() if key == set_score
        }

        print("  Kaplan Meier... ", flush=True, end="")
        fig = fit_Kaplan_Meier(data_survival, score_segmentation, surv_params)

        fig.savefig(output_dir / f"Kaplan_Meier_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Kaplan_Meier_{set_score}.pdf", dpi=300)

        print("  Nelson Aalen... ", flush=True, end="")
        fig = fit_Nelson_Aalen(data_survival, score_segmentation, surv_params)
        fig.savefig(output_dir / f"Nelson_Aalen_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Nelson_Aalen_{set_score}.pdf", dpi=300)
        print("Done!")

        # TODO:
        # Prepare data to deal with competing risks
        # print("  Aalen Johansen... ", flush=True)
        # with warnings.catch_warnings():
        #     warnings.filterwarnings(
        #         "once", message=".*Tied event times were detected.*"
        #     )
        #     fig = fit_Aalen_Johansen(data_survival, score_segmentation, surv_params)
        # fig.savefig(output_dir / f"Aalen_Johansen_{set_score}.png", dpi=300)
        # fig.savefig(output_dir / f"Aalen_Johansen_{set_score}.pdf", dpi=300)

    print("Done!")

    # %%
    # -- Save ---------------------------------------------------------
    print(f"Saving to {output_dir}", flush=True)
    # Save survival data
    data_survival.write_parquet(output_dir / "data_survival.parquet")

    # %%
    # -- Restore original stdout and close file -----------------------
    sys.stdout = original_stdout
    tee.close()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the test patients")
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file)

    # %%
