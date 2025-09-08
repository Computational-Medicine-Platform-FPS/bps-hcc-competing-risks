"""
This script applies the model trained in train stage to generate a
csv file with the outputs of the training.
"""

import argparse
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from joblib import load

from utils.files import read_params
from utils.TeeOutput import TeeOutput, print_params


def main(params_file: str = "./params.yaml"):

    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    predict_params = params["predict_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    save_dir = repo_data_folder / "predict/"
    os.makedirs(save_dir, exist_ok=True)

    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # -- Print params info --------------------------------------------
    print("Params used:", flush=True)
    for pname, pvalue in gen_params.items():
        print_params(pname, pvalue)
    # for pname, pvalue in predict_params.items():
    #     print_params(pname, pvalue)

    # -- Read data ----------------------------------------------------
    # Extract outcome
    print(f"Retrieving outcome from:\n {repo_data_folder / 'history/'}", flush=True)
    outcome_df = pd.read_parquet(repo_data_folder / "history/outcome.parquet")
    outcome_df = outcome_df.set_index("person_id")

    # Extract model
    model_folder = pathlib.Path(repo_data_folder / "train/")
    print(f"Retrieving data from:\n {model_folder}", flush=True)
    best_model = load(model_folder / "best_model.pkl")

    # -- Predict ------------------------------------------------------
    # -- Read data
    print("Reading data to predict...", flush=True)
    df = pd.read_parquet(model_folder / "data.parquet")

    # Join to ensure alignment X-y
    predict_data = pd.merge(
        df,
        outcome_df,
        left_index=True,
        right_index=True,
        how="right",
    )

    # Drop outcome
    X = predict_data.drop(["outcome"], axis=1)
    print(" predict data shape:", X.shape, flush=True)

    # -- Make the prediction
    print("Predicting...", flush=True)
    # print(coefs)
    y_pred = best_model.predict(X)
    y_pred = np.array(y_pred, dtype=float)
    print(f"{' Proportion of positive class:':<40}" + f"{np.mean(y_pred)*100:>6.2f} %")
    y_pred_proba = best_model.predict_proba(X)
    print(
        f"{' Average probability of positive class:':<40}"
        + f"{y_pred_proba[:, 1].mean():>6.2f}"
    )
    # Create submission dataframe
    results_df = pd.DataFrame.from_dict(
        {
            "person_id": X.index.values,
            "Class": y_pred.astype(int),
            "Probability of Class 0": y_pred_proba[:, 0].round(10),
            "Probability of Class 1": y_pred_proba[:, 1].round(10),
        }
    )

    # -- Save ---------------------------------------------------------
    print(f"Saving to {save_dir}", flush=True)
    # Save submission
    results_df.to_csv(save_dir / "prediction.csv", index=False, sep="\t")

    # -- Restore original stdout and close file -----------------------
    sys.stdout = original_stdout
    tee.close()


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

    # %%
