# %%
# -- Imports --
import contextlib
import os
import pathlib

import dvc.api
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from tableone import TableOne

from src.utils.metrics import print_metrics_summary
from src.utils.tables import add_concept_name_column

# %%
# -- Constant definitions --
CLASSES = [
    0,
    1,
    2,
]
CLASS_NAMES = {
    0: "controls",
    1: "cases",
    2: "deaths",
}
CLASS_COLORS = {0: "#4C72B0", 1: "#DD8452", 2: "#55A868"}


# %%
# -- Function definitions --
def load_rev_data(rev):
    """
    Get data from an experiment
    """

    with dvc.api.open("data/train/y.parquet", rev=rev, mode="rb") as f:
        y = pd.read_parquet(f)
    with dvc.api.open("data/train/X.parquet", rev=rev, mode="rb") as f:
        X = pd.read_parquet(f)
    with dvc.api.open("data/history/outcome.parquet", rev=rev, mode="rb") as f:
        outcome = pd.read_parquet(f)
        outcome = outcome.rename({"outcome": "y_true"}, axis=1).set_index("person_id")

    return {"y": y, "X": X, "outcome": outcome}


def load_cv_results(rev, n_exp):
    """
    Get cv_results from a specific repetition
    """
    with dvc.api.open(
        f"data/train/models/cv_results_{n_exp}.pkl", rev=rev, mode="rb"
    ) as f:
        cv_results = joblib.load(f)

    return cv_results


# %%
if __name__ == "__main__":

    # %%
    # Load data
    revs = {
        "c012219": "ternary_1-1095_main-features",
        "88cf646": "ternary_30-1095_main-features",
        "af1be6b": "binary_30-1095_main-features",
        "5025e14": "binary_365-1095_main-features",
        "20b7a68": "ternary_365-1095_main-features",
        "376b5a1": "binary_180-1095_main-features",
        "2e8339a": "ternary_1-1095_full-features",
        "4e0c505": "ternary_180-1095_full-features",
        "af0e5e1": "ternary_365-1095_full-features",
        "d6b4a0c": "binary_1-1095_main-features",
        "e5bc0fc": "ternary_30-1095_full-features",
        "b59f5a7": "ternary_180-1095_main-features",
    }

    for rev, name in revs.items():

        print(rev, name)
        # Get data and model
        try:
            rev_data = load_rev_data(rev)
            print(" OK!")
        except:
            print(" Failed!")
            continue

        # Get train params
        with dvc.api.open("params.yaml", rev=rev, mode="r") as f:
            params = yaml.safe_load(f)
        gen_params = params["general_params"]
        train_params = params["train_params"]
        evaluate_params = params["evaluate_params"]

        # Create dirs
        repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
        input_dir_train = repo_data_folder / "train/"
        input_dir_validate = repo_data_folder / "validate/"
        save_dir = pathlib.Path(f"data/analysis/paper/{name}")
        os.makedirs(save_dir, exist_ok=True)

        with open(save_dir / "params.yaml", "w") as f:
            yaml.dump(
                params,
                f,
                sort_keys=False,
            )

        # -- Retrieve train data --------------------------------------
        X = rev_data["X"]
        y = rev_data["y"]

        # Unpack parameters
        N_CLASSES = len(set(y["outcome"]))
        CLASSES = evaluate_params["classes"]
        N_REPEATS = train_params["n_repeats"]
        N_FOLDS = train_params["n_folds"]

        with dvc.api.open("data/train/output.log", rev=rev, mode="rb") as f:
            output = f.read()

        # -- Retrieve threshold on validation set ---------------------
        with dvc.api.open(
            "data/validate/optimal_thresholds.csv", rev=rev, mode="rb"
        ) as f:
            optimal_thresholds = pl.read_csv(f)
        # optimal_thresholds.write_csv(f"data/analysis/tmp/{rev}/optimal_threshold.csv")

        # -- Retrieve metrics -----------------------------------------
        with dvc.api.open("data/evaluate/metrics.parquet", rev=rev, mode="rb") as f:
            metrics_df = pl.read_parquet(f)
        metrics_df.write_parquet(save_dir / "metrics.parquet")

        # This is only to save the output
        with open(save_dir / "metrics_summary.log", "w") as f:
            with contextlib.redirect_stdout(f):
                metric_order = print_metrics_summary(metrics_df)

        with dvc.api.open("data/evaluate/auc_curves.png", rev=rev, mode="rb") as f:
            data = f.read()

        with open(save_dir / "auc_curves.png", "wb") as out_f:
            out_f.write(data)

        # -- Retrieve model -------------------------------------------
        cv_results = load_cv_results(rev, 0)
        model_split = cv_results["estimator"]

        # -- Compute class balance ------------------------------------
        with dvc.api.open(
            "data/population_clean/outcome.parquet", rev=rev, mode="rb"
        ) as f:
            outcome_clean = pl.read_parquet(f)

        print(
            outcome_clean.with_columns(
                pl.col("outcome")
                .replace_strict({0: "Controls", 1: "HCC", 2: "Death"})
                .alias("class_name")
            )
            .group_by("class_name")
            .len()
        )

        # %%
