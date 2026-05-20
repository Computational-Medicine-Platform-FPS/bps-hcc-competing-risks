"""
Code to use the predictions of the model as a risk score.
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

from src.survival.survival import (
    fit_Aalen_Johansen,
    fit_Kaplan_Meier,
    fit_Nelson_Aalen,
    set_segmentation,
)
from src.train import combine_features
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
    set_history_score_params = params["set_history_score_params"]
    predictor_segmentation = params["predictor_segmentation"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_scores = repo_data_folder / "scores_restricted/"
    input_dir_features = repo_data_folder / "scores_features/"
    output_dir = repo_data_folder / "scores_predict_risk/"
    os.makedirs(output_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # %%
    # Early exit
    if not predictor_segmentation:
        print(" Stage parameters not defined. Closing up early.")
        # -- Restore original stdout and close file -----------------------
        sys.stdout = original_stdout
        tee.close()

        return
    # %%
    # -- Print params info --------------------------------------------
    print("Params used:", flush=True)
    for pname, pvalue in params["set_history_params"].items():
        print_params(pname, pvalue)
    for pname, pvalue in train_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in set_history_score_params.items():
        print_params(pname, pvalue)

    # %%
    # -- Read data ----------------------------------------------------
    print("Reading training data...", flush=True)
    # == Load the data ==
    cv_results = joblib.load("data/train/cv_results.pkl")
    y = pd.read_parquet("data/train/y.parquet")

    # %%
    # -- Retrieve the test population ---------------------------------
    print("Retrieving test population...", flush=True)
    # Define split number
    idx_split = 0

    # Get data splits
    test_idx = cv_results["indices"]["test"][idx_split]
    y_test = y.iloc[test_idx]

    # Get the model
    model_split = cv_results["estimator"][idx_split]

    # %%
    # -- Combine features ---------------------------------------------
    # Combine features
    feature_df, _transformers = combine_features(input_dir_features, train_params)

    # %%
    # Get only those in the test
    X_test = feature_df.join(y_test, how="right")

    # # Get expected features from the trained model
    # if hasattr(model_split, 'feature_names_in_'):
    #     expected_features = model_split.feature_names_in_
    # elif hasattr(model_split[:-1], 'get_feature_names_out'):  # If it's a pipeline
    #     expected_features = model_split[:-1].get_feature_names_out()
    # else:
    #     raise ValueError("Cannot determine expected features from model")

    # # Add missing columns with zeros
    # X_test = X_test.reindex(columns=expected_features, fill_value=0).reset_index()

    # %%
    print("Generating predictions on test population...", flush=True)
    # Predict
    y_pred = pd.DataFrame(model_split.predict(X_test))
    y_pred_proba = pd.DataFrame(model_split.predict_proba(X_test))

    # Rename columns
    y_pred.columns = ["outcome_pred"]
    y_pred_proba.columns = ["Prob_0", "Prob_1"]

    # concat the initial X_test so we have the person_id
    pred_risk = pd.concat(
        [X_test.reset_index()[["person_id"]], y_pred, y_pred_proba], axis=1
    )

    model_name = train_params["model"].get("name", None)
    if model_name == "ebm":
        # To obtain the scores that the ebm gives, we need to use
        # .predict_with_uncertainty()
        # The preprocessor does not have this method, so we transform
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
    else:
        raise KeyError(f"Model name {model_name} not found.")

    # Convert to polars
    pred_risk = pl.DataFrame(pred_risk)

    # %%
    print("Building survival data...", flush=True)
    # Do a first try with the time since cirrhosis to hcc or index_date
    score_name = set_history_score_params["score"]
    score_df = pl.read_parquet(input_dir_scores / f"restricted_{score_name}.parquet")

    data_survival = score_df.join(pred_risk, on="person_id", how="inner")

    # %%
    print(" Apply segmentation...", flush=True)
    data_survival = set_segmentation(data_survival, predictor_segmentation)

    print(f" Saving to {output_dir}", flush=True)
    # Save train data
    data_survival.write_parquet(output_dir / "data.parquet")

    # %%
    print(" Fitting the estimators... ", flush=True)

    surv_params = {
        "duration_col": "months_since_index_date",
        "max_duration": 60,
    }

    for set_score in predictor_segmentation:
        print(f" Setting segmentation for {set_score}... ", flush=True)
        # Using just predicted outcomes
        score_segmentation = {
            key: value
            for key, value in predictor_segmentation.items()
            if key == set_score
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

        print("  Aalen Johansen... ", flush=True)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "once", message=".*Tied event times were detected.*"
            )
            fig = fit_Aalen_Johansen(data_survival, score_segmentation, surv_params)
        fig.savefig(output_dir / f"Aalen_Johansen_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Aalen_Johansen_{set_score}.pdf", dpi=300)

    print("Done!")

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
