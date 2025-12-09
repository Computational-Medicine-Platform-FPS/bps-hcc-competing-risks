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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dvclive import Live
from joblib import dump
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import make_scorer, matthews_corrcoef, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.models.models import models
from src.preprocessors.preprocessors import preprocessors
from src.utils.files import read_params
from src.utils.metrics import plot_cv_aucs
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

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    save_dir = repo_data_folder / "train/"
    os.makedirs(save_dir, exist_ok=True)

    # Address randomness
    random_state = gen_params["random_state"]
    rng = np.random.RandomState(random_state)

    # Configure scoring
    # TODO: move this to a specific script
    matthews_score = make_scorer(matthews_corrcoef)
    scoring = {
        "neg_brier_score": "neg_brier_score",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "specificity": make_scorer(recall_score, pos_label=0),
        "balanced_accuracy": "balanced_accuracy",
        "f1": "f1",
        "jaccard": "jaccard",
        "matthews_score": make_scorer(matthews_corrcoef),
    }

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # %%
    # -- Print params info --------------------------------------------
    print("Params used:", flush=True)
    for pname, pvalue in gen_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in train_params.items():
        print_params(pname, pvalue)

    # %%
    # -- Read data ----------------------------------------------------
    print("Reading data...", flush=True)
    # Extract outcome
    outcome_df = pd.read_parquet(repo_data_folder / "history/outcome.parquet")
    outcome_df = outcome_df.set_index("person_id")
    print(f" 0 outcome {outcome_df.shape}")

    # Combine features
    df = None
    transformers = []

    preprocessors_to_use = train_params["preprocessors_to_use"]
    for i, (table_file, table_preproc) in enumerate(preprocessors_to_use.items()):
        if table_file is None:
            raise ValueError("No files to use. Check features_to_use at params.yaml")
        print(f" {i+1} {table_file}", end=" ", flush=True)
        # Retrieve the file
        file_path = repo_data_folder / f"features/{table_file}.parquet"
        # break
        tmp_file = pd.read_parquet(file_path).set_index("person_id")

        # Make sure we have one row per patient
        assert (
            not tmp_file.index.has_duplicates
        ), f"{table_file} has duplicated person_id values."

        print(f"{tmp_file.shape}", flush=True)
        if isinstance(df, pd.DataFrame):
            df = pd.merge(df, tmp_file, left_index=True, right_index=True, how="outer")
        else:
            df = tmp_file

        # TODO: Save this data
        # TODO: Add a check here to see if the preprocessor is listed in preprocessing.py
        # |-> It can be that is not defined in preprocessing.py or in params.yaml. Suggest it!

        # Add the associated transformers to the list
        transformers.append(
            (
                f"{table_preproc}_{table_file}",
                preprocessors[table_preproc],
                tmp_file.columns.tolist(),
            )
        )

    print("Preparing training data...", flush=True)

    # Join to ensure alignment X-y
    X = pd.merge(
        df,
        outcome_df,
        left_index=True,
        right_index=True,
        how="right",
    )

    # Retrieve the outcome
    y = X["outcome"]
    # Remove columns from outcome
    X = X.loc[:, list(set(X.columns).difference(set(outcome_df.columns)))]
    # Retrieve the out
    print(" train data shape:", X.shape, flush=True)
    print(f" class balance: {outcome_df['outcome'].mean():.3f}", flush=True)

    # %%
    # -- Configure pipeline -------------------------------------------
    print("Defining pipeline:", flush=True)
    # Define a KFold strategy
    skf = RepeatedStratifiedKFold(
        n_repeats=train_params["n_repeats"],
        n_splits=train_params["n_splits"],
        random_state=rng,
    )

    # Define preprocessor and pipeline
    preprocessor = ColumnTransformer(transformers=transformers)

    # Load model and params
    model = models[train_params["model"]["name"]]
    model_params = train_params["model"].get("params", None)

    # Use scoring dict to retrieve a valid input for the model
    if model_params is None:
        model_params = {}
    elif model_params.get("scoring", None):
        model_params["scoring"] = scoring[model_params["scoring"]]

    # %%
    # -- Specific Model adaptations --
    # Adapt random_state to model
    if train_params["model"]["name"] in ["ebm"]:
        rng = gen_params["random_state"]

    # Define the pipeline
    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                model(random_state=rng, **model_params),
            ),
        ]
    )
    print(clf)

    # %%
    # -- Train with cross_validate strategy ---------------------------
    print("Training...", flush=True)
    cv_results = cross_validate(
        clf,
        X,
        y,
        cv=skf,
        scoring=scoring,
        return_train_score=True,
        return_estimator=True,
        return_indices=True,
    )

    # Refit to all data
    clf = clone(clf)
    clf.fit(X, y)

    # %%
    # -- Metrics ------------------------------------------------------
    print("Relevant metrics:")
    for key, value in cv_results.items():
        if key[5:] in scoring:
            print(
                f" {key:<25}",
                f"{value.mean():>6.3f}  +/- {value.std():>6.3f}  ",
                f"({value.max():>6.3f}, {value.min():>6.3f})",
            )

    # Create and save the figure with the aucs
    plt.style.use("seaborn-v0_8-whitegrid")
    axes = plot_cv_aucs(cv_results, X, y)
    fig = axes[0, 0].get_figure()
    plt.close()

    # %%
    # -- Save ---------------------------------------------------------
    print(f"Saving to {save_dir}", flush=True)
    # Save train data
    df.to_parquet(save_dir / "data.parquet")
    # Save figure
    fig.savefig(save_dir / "aucs.png")
    # Save cv_results
    with open(save_dir / "cv_results.pkl", "wb") as f:
        dump(cv_results, f, protocol=5)
    # Save model
    with open(save_dir / "best_model.pkl", "wb") as f:
        dump(clf, f, protocol=5)

    # Save the log for dvc
    with Live(dir=save_dir, report="md") as live:
        # Log the model
        live.log_artifact(
            str(save_dir / "best_model.pkl"),
            type="model",
        )
        # Log the metrics
        for key, value in cv_results.items():
            if key[5:] in scoring:
                live.log_metric(f"avg_{key}", value.mean(), plot=False)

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
