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
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dvclive import Live
from joblib import dump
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
from src.utils.metrics import (
    calculate_confusion_matrix_metrics,
    find_threshold_for_fpr,
    plot_cv_aucs,
)
from src.utils.TeeOutput import TeeOutput, print_params

warnings.filterwarnings("ignore", category=UserWarning)

STATEFUL_RANDOM_MODELS = ["ebm"]

SELECTOR_REGISTRY = {
    "SelectKBest": SelectKBest,
    "SelectPercentile": SelectPercentile,
}


def load_outcome(input_dir_outcome: pathlib.Path) -> pd.DataFrame:
    """Load and index outcome data by person_id."""
    outcome_df = pd.read_parquet(input_dir_outcome / "outcome.parquet")
    return outcome_df.set_index("person_id")


def prepare_training_data(
    feature_df: pd.DataFrame,
    outcome_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Align features with outcomes and split into X and y.
    Uses a right join to keep all outcome rows, even if features are missing.
    """
    df = pd.merge(
        feature_df,
        outcome_df,
        left_index=True,
        right_index=True,
        how="right",
    )

    y = df["outcome"]
    X = df.drop(columns=outcome_df.columns)
    return X, y


def log_data_summary(outcome_df: pd.DataFrame, X: pd.DataFrame) -> None:
    """Print a summary of the loaded data."""
    print(f"  Outcome shape:  {outcome_df.shape}")
    print(f"  Features shape: {X.shape}")
    print(f"  Class balance:  {outcome_df['outcome'].mean():.3f}")


def combine_features(
    input_dir_features: str, train_params: Dict[str, Any]
) -> Tuple[pd.DataFrame, List[Tuple[str, Any, List[str]]]]:
    """
    Combine features from multiple parquet files into a single DataFrame.

    Parameters
    ----------
    input_dir_features : str
        Path to features directory.
    train_params : dict
        Training parameters containing 'features_to_use' key mapping table names to preprocessors.

    Returns
    -------
    tuple of (pd.DataFrame, list of tuples)
        A tuple containing:
        - df : pd.DataFrame
            Combined features DataFrame with person_id as index
        - transformers : list of tuples
            List of (name, preprocessor, columns) tuples for each feature table
    """
    # Unpack params
    features_to_use = train_params["features_to_use"]

    # Make sure input_dir_features is a path
    input_dir_features = pathlib.Path(input_dir_features)

    # Initialize the loop
    df = None
    transformers = []

    if len(features_to_use) == 0:
        raise ValueError(
            "No features_to_use provided. Check features_to_use at params.yaml"
        )

    for i, (table_file, table_preproc) in enumerate(features_to_use.items()):
        if table_file is None:
            raise ValueError("No files to use. Check features_to_use at params.yaml")
        print(f" {i+1} {table_file}", end=" ", flush=True)

        # Retrieve the file
        file_path = input_dir_features / f"{table_file}.parquet"

        # Check if file exists
        if not file_path.exists():
            raise FileNotFoundError(f"Feature file not found: {file_path}")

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

        # Add the associated transformers to the list
        if table_preproc not in preprocessors:
            print(
                f"Warning: Preprocessor '{table_preproc}' not found in preprocessors. "
                f"Consider adding it to preprocessing.py or params.yaml."
            )

        # Add the associated transformers to the list
        transformers.append(
            (
                f"{table_preproc}_{table_file}",
                preprocessors[table_preproc],
                tmp_file.columns.tolist(),
            )
        )
    return df, transformers


def build_feature_selector(train_params: dict) -> Pipeline | str:
    """
    Build a feature selection step from train_params.
    Returns 'passthrough' if no feature selection is configured.
    """
    selection_config = train_params.get("feature_selection", None)
    if not selection_config:
        return "passthrough"

    selector_name, selector_params = next(iter(selection_config.items()))
    selector_cls = SELECTOR_REGISTRY.get(selector_name)

    if selector_cls is None:
        raise ValueError(f"Unsupported feature selector: '{selector_name}'")

    return Pipeline(steps=[(selector_name, selector_cls(**selector_params))])


def resolve_model_params(model_params: dict | None, scoring: dict) -> dict:
    """Resolve model params, substituting any scoring string with its callable."""
    if model_params is None:
        return {}

    model_params = model_params.copy()
    if scoring_key := model_params.get("scoring"):
        model_params["scoring"] = scoring[scoring_key]

    return model_params


def compute_sample_weights(y_train):
    "Compute sample weights for the model"
    # Sample Weights
    # HCC is usually around 4%, force the model to pay attention
    clases, conteos = np.unique(y_train, return_counts=True)
    total_muestras = len(y_train)

    # Formula: Total / (Num_Clases * Muestras_de_esa_clase)
    pesos_dic = {
        c: total_muestras / (len(clases) * conteo) for c, conteo in zip(clases, conteos)
    }
    pesos_train = np.array([pesos_dic[clase] for clase in y_train])

    return pesos_train


def build_pipeline(
    train_params: dict,
    gen_params: dict,
    models: dict,
    scoring: dict,
    transformers: list,
) -> Pipeline:
    """Assemble and return the full training pipeline."""
    model_name = train_params["model"]["name"]
    model_cls = models[model_name]
    model_params = resolve_model_params(train_params["model"].get("params"), scoring)

    rng = (
        gen_params["random_state"]
        if model_name in STATEFUL_RANDOM_MODELS
        else gen_params["random_state"]
    )

    return Pipeline(
        steps=[
            (
                "validator",
                ColumnValidator(
                    default_fill_value=np.nan,
                    critical_features=["age_at_index_days", "gender_concept_id"],
                ),
            ),
            ("preprocessor", ColumnTransformer(transformers=transformers)),
            ("feature_selection", build_feature_selector(train_params)),
            ("classifier", model_cls(random_state=rng, **model_params)),
        ]
    )


def train_cv_folds(
    clf: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    train_params: Dict[str, Any],
    gen_params: Dict[str, Any],
) -> List:
    """
    Train model using cross-validation strategy and return results.

    Parameters
    ----------
    clf : Pipeline
        The complete pipeline to train
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    train_params : dict
        Training parameters
    gen_params : dict
        General parameters

    Returns
    -------
    List
        Cross-validation results in a list. Each item is a fold
    """
    # Store results for each iteration
    cv_results_all = []

    random_state = gen_params["random_state"]

    for fold_idx in tqdm(range(train_params["n_repeats"]), desc="Training..."):
        # Initialize the dict to store the cv data
        cv_results = {}
        # Split into train+calibration vs test
        train_validate_idx, test_idx = train_test_split(
            range(len(X)),
            test_size=train_params["test_size"],
            stratify=y,
            random_state=random_state + fold_idx,
        )
        X_train_calib, _X_test = X.iloc[train_validate_idx], X.iloc[test_idx]
        y_train_calib, _y_test = y.iloc[train_validate_idx], y.iloc[test_idx]

        # Further split train_calib into train and calibration
        train_idx, validate_idx = train_test_split(
            range(len(X_train_calib)),
            test_size=train_params["calib_size"],
            stratify=y_train_calib,
            random_state=random_state + fold_idx,
        )
        X_train, _X_calib = (
            X_train_calib.iloc[train_idx],
            X_train_calib.iloc[validate_idx],
        )
        y_train, _y_calib = (
            y_train_calib.iloc[train_idx],
            y_train_calib.iloc[validate_idx],
        )

        # Map indices back to original X
        original_validate_idx = [train_validate_idx[i] for i in validate_idx]
        original_train_idx = [train_validate_idx[i] for i in train_idx]

        # Save indices
        cv_results["indices"] = {
            "train": np.array(original_train_idx),
            "validation": np.array(original_validate_idx),
            "test": np.array(test_idx),
        }

        # Define dictionary to run at fit time
        fit_params = {}
        if train_params.get("train_with_class_weight", False):
            # Compute the weights so we pay more attention to underrepresented classes
            fit_params["classifier__sample_weight"] = compute_sample_weights(y_train)
        else:
            pass

        # Train and save fitted pipeline
        clf_tmp = clone(clf)
        clf_tmp.fit(X_train, y_train, **fit_params)
        cv_results["estimator"] = clf_tmp

        # Save
        cv_results_all.append(cv_results)

        # # Find threshold on calibration set
        # y_calib_proba = clf_tmp.predict_proba(X_calib)[:, 1]
        # optimal_threshold = find_threshold_for_fpr(
        #     y_calib,
        #     y_calib_proba,
        #     fpr_target=train_params["fpr_target"],
        # )
        # cv_results["optimal_threshold"].append(optimal_threshold)

        # # Compute fold metrics
        # splits_dict = {
        #     "train": (X_train, y_train),
        #     "calib": (X_calib, y_calib),
        #     "test": (X_test, y_test),
        # }
        # metrics_fold = {}
        # for split, (X_split, y_split) in splits_dict.items():
        #     # Compute confusion matrix
        #     y_proba = clf_tmp.predict_proba(X_split)[:, 1]
        #     y_pred = (y_proba >= optimal_threshold).astype(int)
        #     cm_split = confusion_matrix(y_split, y_pred)
        #     metrics_split = calculate_confusion_matrix_metrics(cm_split)
        #     # Save metrics from confusion matrix
        #     metrics_fold.update(
        #         {f"{split}_{key}": value for key, value in metrics_split.items()}
        #     )
        #     # Add the area under the curves
        #     split_roc_auc = roc_auc_score(y_split, y_proba)
        #     split_pr_auc = average_precision_score(y_split, y_proba)
        #     metrics_fold.update(
        #         {f"{split}_AUROC": split_roc_auc, f"{split}_AVG_PREC": split_pr_auc}
        #     )

        # # Save fold metrics
        # for key, value in metrics_fold.items():
        #     if key not in cv_results:
        #         cv_results[key] = [value]
        #     else:
        #         cv_results[key].append(value)

    return cv_results_all


# def compute_final_metrics(cv_results: Dict[str, Any]) -> None:
#     """
#     Compute and print final metrics from cross-validation results.

#     Parameters
#     ----------
#     cv_results : dict
#         Cross-validation results
#     """
#     print("Computing relevant metrics...", flush=True)
#     for key, value in cv_results.items():
#         if key.startswith("test"):
#             value = np.array(value)
#             print(
#                 f" {key:<25}",
#                 f"{value.mean():>6.3f}  +/- {value.std():>6.3f}  ",
#                 f"({value.max():>6.3f}, {value.min():>6.3f})",
#             )


def save_results(
    clf: Pipeline,
    cv_results_all: List,
    save_dir: pathlib.Path,
    X: pd.DataFrame,
    y: pd.Series,
) -> None:
    """
    Save training results and model.

    Parameters
    ----------
    df : dataframe
        Feature and outcome table
    clf : Pipeline
        Trained model
    cv_results_all : List
        Cross-validation results for every fold
    save_dir : pathlib.Path
        Directory to save results
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    """
    # Save train data
    pd.DataFrame(X).to_parquet(save_dir / "X.parquet")
    pd.DataFrame(y).to_parquet(save_dir / "y.parquet")

    # # Create and save the figure with the aucs
    # plt.style.use("seaborn-v0_8-whitegrid")
    # axes = plot_cv_aucs(cv_results, X, y)
    # fig = axes[0, 0].get_figure()
    # plt.close()

    # # Save figure
    # fig.savefig(save_dir / "aucs.png")

    # Save cv_results
    os.makedirs(save_dir / "models/")
    for n_exp, cv_results in enumerate(cv_results_all):
        with open(save_dir / f"models/cv_results_{n_exp}.pkl", "wb") as f:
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
        # # Log the aucs image
        # live.log_image("aucs.png", fig)
        # Log the metrics
        for key, value in cv_results.items():
            if key.startswith("test"):
                value = np.array(value)
                live.log_metric(f"avg_{key}", value.mean(), plot=False)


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
    input_dir_outcome = repo_data_folder / "population_clean/"
    input_dir_features = repo_data_folder / "features/"
    save_dir = repo_data_folder / "train/"
    os.makedirs(save_dir, exist_ok=True)

    # Address randomness
    random_state = gen_params["random_state"]
    rng = np.random.RandomState(random_state)

    # Configure scoring
    # TODO: move this to a specific script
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
    for pname, pvalue in params["set_history_params"].items():
        print_params(pname, pvalue)
    for pname, pvalue in train_params.items():
        print_params(pname, pvalue)

    # %%
    # -- Read data ----------------------------------------------------
    print("Reading data...", flush=True)
    outcome_df = load_outcome(input_dir_outcome)
    feature_df, transformers = combine_features(input_dir_features, train_params)

    print("Preparing training data...", flush=True)
    X, y = prepare_training_data(feature_df, outcome_df)

    # Save original before removing dead patients
    outcome_df.to_parquet(save_dir / "outcome_original.parquet")
    X.to_parquet(save_dir / "X_original.parquet")
    pd.DataFrame(y).to_parquet(save_dir / "y_original.parquet")

    # # Remove patients with deaths
    # death = pd.read_parquet(input_dir_outcome / "DEATH.parquet")
    # dead_patients = death["person_id"].unique()
    # outcome_df = outcome_df[~outcome_df.index.isin(dead_patients)]
    # X = X[~X.index.isin(dead_patients)]
    # y = y[~y.index.isin(dead_patients)]

    log_data_summary(outcome_df, X)

    # %%
    # -- Configure pipeline -------------------------------------------
    print("Defining pipeline:", flush=True)
    clf = build_pipeline(train_params, gen_params, models, scoring, transformers)
    print(clf)

    # %%
    # -- Train with cross_validate strategy ---------------------------
    print("Training model...", flush=True)
    cv_results_all = train_cv_folds(clf, X, y, train_params, gen_params)
    print(" Done!...", flush=True)

    # Refit to all data
    clf = clone(clf)
    clf.fit(X, y)

    # %%
    # -- Metrics ------------------------------------------------------
    # print("Computing metrics... ", flush=True, end="")
    # compute_final_metrics(cv_results)
    # print("Done!", flush=True)

    # %%
    # -- Save ---------------------------------------------------------
    print(f"Saving to {save_dir}", flush=True)
    save_results(clf, cv_results_all, save_dir, X, y)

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
