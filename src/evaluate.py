"""
Code to train the model in the pipeline.
Relies on the parameters on params.yaml
"""

# %%
# -- Imports --
import argparse
import os
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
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
    train_params = params["train_params"]
    evaluate_params = params["evaluate_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_train = repo_data_folder / "train/"
    input_dir_validate = repo_data_folder / "validate/"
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
    optimal_thresholds = pl.read_csv(input_dir_validate / "optimal_thresholds.csv")

    # Unpack parameters
    N_CLASSES = len(set(y["outcome"]))
    CLASSES = evaluate_params["classes"]
    N_REPEATS = train_params["n_repeats"]
    N_FOLDS = train_params["n_splits"]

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

        splits_aucs_points = {}
        for split_name, split_dict in splits_data.items():

            X_split = split_dict["X"]
            y_split = split_dict["y"]

            y_bin = label_binarize(y_split, classes=list(classes_available.keys()))
            y_proba = estimator.predict_proba(X_split)

            classes_aucs_points = {}
            for i_class, class_name in classes_to_loop.items():

                # -- 0. Define class variables ------------------------
                y_true_class = y_bin[:, i_class]
                y_proba_class = y_proba[:, i_class]

                # -- 1. Compute the ROC and PR curves points ----------
                fpr_roc, tpr_roc, _ = roc_curve(y_true_class, y_proba_class)
                ppv_pr, tpr_pr, _ = precision_recall_curve(y_true_class, y_proba_class)
                classes_aucs_points[class_name] = {
                    "fpr_roc": fpr_roc,
                    "tpr_roc": tpr_roc,
                    "ppv_pr": ppv_pr,
                    "tpr_pr": tpr_pr,
                }

                # -- 2. Threshold-independent metrics -----------------
                classification_metrics = compute_classification_metrics(
                    y_true_class, y_proba_class
                )

                # -- 3. Threshold-dependent metrics -------------------
                # Check if we have a threshold for the class
                # Retrieve it an apply it
                if i_class in optimal_thresholds["target_class"].unique():
                    threshold = (
                        optimal_thresholds.filter(
                            (pl.col("repeat") == cv_results["repeat"])
                            & (pl.col("fold") == cv_results["fold"])
                            & (pl.col("target_class") == i_class)
                        )
                        .select("optimal_threshold")
                        .item()
                    )

                    y_pred_class = (y_proba_class >= threshold).astype(int)
                # Just use 0.5
                else:
                    y_pred_class = (y_proba_class >= 0.5).astype(int)

                cm = confusion_matrix(y_true_class, y_pred_class)
                cm_metrics = calculate_confusion_matrix_metrics(cm)

                # One row per metric for this (fold, split, class)
                for metric_name, metric_value in {
                    **classification_metrics,
                    **cm_metrics,
                }.items():
                    metrics_rows.append(
                        {
                            "repeat": cv_results["repeat"],
                            "fold": cv_results["fold"],
                            "split": split_name,
                            "class": class_name,
                            "metric": metric_name,
                            "value": metric_value,
                        }
                    )

            splits_aucs_points[split_name] = classes_aucs_points

        folds_aucs_points.append(splits_aucs_points)

    # Build the dataframe once, outside the loop
    metrics_df = pl.DataFrame(metrics_rows).with_columns(
        pl.col("fold").cast(pl.Int32),
        pl.col("value").cast(pl.Float64),
    )
    metrics_df.write_parquet(save_dir / "metrics.parquet")
    print(" Done!", flush=True)

    metric_order = print_metrics_summary(metrics_df)

    # %%
    # -- Plot aucs ------------------------------------------------
    print("Generating aucs panel...", flush=True, end="")
    fig = plot_roc_pr_curves(
        folds_aucs_points, metrics_df, classes_to_loop, CLASS_COLORS
    )

    fig.savefig(save_dir / "auc_curves.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(" Done!", flush=True)

    # %%
    # -- Log for dvc --------------------------------------------------
    with Live(dir=str(save_dir), report="md") as live:
        logged_metrics = metrics_df.filter(pl.col("split") == "test").drop("split")

        for class_name in logged_metrics["class"].unique().to_list():
            for metric in metric_order:
                values = (
                    logged_metrics.filter(
                        (pl.col("class") == class_name) & (pl.col("metric") == metric)
                    )
                    .get_column("value")
                    .to_numpy()
                )

                live.log_metric(
                    f"{class_name}/avg_{metric}", float(values.mean()), plot=False
                )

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
