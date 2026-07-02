"""
Code to find the optimized threhold of the model.
Relies on the parameters on params.yaml
"""

# %%
import argparse
import os
import pathlib
import sys
import warnings
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dvclive import Live
from joblib import load as joblib_load
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, SelectPercentile
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    make_scorer,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from src.models.models import models
from src.preprocessors.columnvalidator import ColumnValidator
from src.preprocessors.preprocessors import preprocessors
from src.utils.files import read_params
from src.utils.metrics import find_threshold_for_fpr, get_splits
from src.utils.TeeOutput import TeeOutput, print_params


# %%
def main(params_file: str = "./params.yaml"):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    train_params = params["train_params"]
    validate_params = params["validate_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "train/"
    save_dir = repo_data_folder / "validate"
    os.makedirs(save_dir, exist_ok=True)

    # Address randomness
    random_state = gen_params["random_state"]
    rng = np.random.RandomState(random_state)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # %%
    # -- Print params info --------------------------------------------
    print("Params used:", flush=True)
    for pname, pvalue in validate_params.items():
        print_params(pname, pvalue)

    # %%
    # -- Read data ----------------------------------------------------
    print("Reading data...", flush=True, end="")
    X = pd.read_parquet(input_dir / "X.parquet")
    y = pd.read_parquet(input_dir / "y.parquet")
    print(" Done!", flush=True)

    # %%
    # -- Find threshold on validation set -----------------------------
    print("Computing threshold...", flush=True, end="")
    # Iterate over the data
    optimal_threshold = []
    for idx in range(train_params["n_repeats"] * train_params["n_splits"]):
        # Load
        cv_results = joblib_load(input_dir / f"models/cv_results_{idx}.pkl")
        split_data = get_splits(cv_results, X, y)

        # Unpack
        X_validate = split_data["validate"]["X"]
        y_validate = split_data["validate"]["y"]
        estimator = cv_results["estimator"]

        y_validate_proba = estimator.predict_proba(X_validate)
        fold_optimal_threshold = find_threshold_for_fpr(
            y_validate,
            y_validate_proba,
            fpr_target=params["validate_params"]["fpr_target"],
            target_class=params["validate_params"].get("target_class"),
        )

        optimal_threshold.append(
            {
                "repetition": cv_results["repeat"],
                "fold": cv_results["fold"],
                "target_class": params["validate_params"].get("target_class"),
                "optimal_threshold": fold_optimal_threshold,
            }
        )

    df = pd.DataFrame.from_records(optimal_threshold)
    print(" Done!", flush=True)

    # %%
    # -- Save ---------------------------------------------------------
    print(
        f"Saving to {save_dir}",
        flush=True,
    )
    df.to_csv(save_dir / "optimal_thresholds.csv", index=False)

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

    # %%
