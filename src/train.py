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

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, SelectPercentile
from sklearn.metrics import make_scorer, matthews_corrcoef, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from src.models.models import models
from src.preprocessors.columnvalidator import ColumnValidator
from src.preprocessors.preprocessors import preprocessors
from src.utils.files import read_params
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


def fit_fold(
    clf: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    train_params: Dict[str, Any],
    random_state: int,
    repeat_idx: int,
    fold_idx: int,
    train_validate_idx: np.ndarray,
    test_idx: np.ndarray,
    strata: pd.Series,
) -> Dict[str, Any]:
    """Fit one CV fold: split its train part into train and validate, and fit a
    clone of the pipeline on train. Returns the fold's results."""
    cv_results = {}

    X_train_validate = X.iloc[train_validate_idx]
    y_train_validate = y.iloc[train_validate_idx]

    # Further split train_validate into train and validate
    train_idx, validate_idx = train_test_split(
        range(len(X_train_validate)),
        test_size=train_params["validate_size"],
        stratify=strata.iloc[train_validate_idx],
        random_state=random_state + fold_idx,
    )
    X_train, _X_validate = (
        X_train_validate.iloc[train_idx],
        X_train_validate.iloc[validate_idx],
    )
    y_train, _y_validate = (
        y_train_validate.iloc[train_idx],
        y_train_validate.iloc[validate_idx],
    )

    # Map indices back to original X
    original_validate_idx = [train_validate_idx[i] for i in validate_idx]
    original_train_idx = [train_validate_idx[i] for i in train_idx]

    # Save indices and bookkeeping
    cv_results["repeat"] = repeat_idx
    cv_results["fold"] = fold_idx
    cv_results["indices"] = {
        "train": np.array(original_train_idx),
        "validate": np.array(original_validate_idx),
        "test": np.array(test_idx),
    }

    # Define dictionary to run at fit time
    fit_params = {}
    if train_params.get("train_with_class_weight", False):
        # Compute the weights so we pay more attention to underrepresented classes
        fit_params["classifier__sample_weight"] = compute_sample_weights(y_train)
    else:
        pass

    # Train and save fitted pipeline. The folds run in parallel, so the model
    # runs single-threaded (an EBM's bags in turn: the same fit, as it is seeded)
    clf_tmp = clone(clf)
    if "n_jobs" in clf_tmp.named_steps["classifier"].get_params():
        clf_tmp.set_params(classifier__n_jobs=1)
    clf_tmp.fit(X_train, y_train, **fit_params)
    cv_results["estimator"] = clf_tmp

    return cv_results


def train_cv_folds(
    clf: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    train_params: Dict[str, Any],
    gen_params: Dict[str, Any],
    strata: pd.Series | None = None,
) -> List:
    """
    Train model using cross-validation strategy and return results.

    Every fold of every repeat is fitted in parallel (fit_fold), one process
    each, the results returned in repeat and fold order.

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
    strata : pd.Series, optional
        Labels the folds are stratified by, y if not given (the three-class
        outcome for a binary y, so both models share their folds)

    Returns
    -------
    List
        Cross-validation results in a list. Each item is a fold
    """
    random_state = gen_params["random_state"]
    n_folds = train_params.get("n_folds", 5)
    strata = y if strata is None else strata

    folds = []
    for repeat_idx in range(train_params["n_repeats"]):

        # Here we do a StratifiedKFold so folds are different each repetition
        skf = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=random_state + repeat_idx,
        )

        for fold_idx, (train_validate_idx, test_idx) in enumerate(skf.split(X, strata)):
            folds.append((repeat_idx, fold_idx, train_validate_idx, test_idx))

    results = Parallel(n_jobs=-1, return_as="generator")(
        delayed(fit_fold)(clf, X, y, train_params, random_state, *fold, strata)
        for fold in folds
    )
    return list(tqdm(results, total=len(folds), desc="Folds"))


def save_results(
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

    # Save cv_results
    os.makedirs(save_dir / "models/")
    for n_exp, cv_results in enumerate(cv_results_all):
        with open(save_dir / f"models/cv_results_{n_exp}.pkl", "wb") as f:
            dump(cv_results, f, protocol=5)


# %%
def main(params_file: str = "./params.yaml", binary_dir: bool = False):
    """Train the model; with binary_dir, the binary one (HCC against the rest)
    into data/train_binary/ instead (train_params.binary_outcome trains it into
    data/train/)."""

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
    save_dir = repo_data_folder / ("train_binary/" if binary_dir else "train/")
    os.makedirs(save_dir, exist_ok=True)
    binary = binary_dir or train_params.get("binary_outcome", False)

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
    strata = y
    if binary:
        # HCC against the rest, death without HCC merged into event-free, on the
        # folds of the three-class model
        y = (y == 1).astype(y.dtype)
        print(" Binary outcome: HCC against the rest", flush=True)
    print(" Done!", flush=True)

    log_data_summary(outcome_df, X)

    # %%
    # -- Configure pipeline -------------------------------------------
    print("Defining pipeline:", flush=True)
    clf = build_pipeline(train_params, gen_params, models, scoring, transformers)
    print(clf)

    # %%
    # -- Train with cross_validate strategy ---------------------------
    print("Training model...", flush=True)
    cv_results_all = train_cv_folds(clf, X, y, train_params, gen_params, strata)

    # %%
    # -- Save ---------------------------------------------------------
    print(f"Saving to {save_dir}", flush=True, end="")
    save_results(cv_results_all, save_dir, X, y)
    print(" Done!", flush=True)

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
    parser.add_argument(
        "--binary",
        action="store_true",
        help="Train the binary model (HCC against the rest) into data/train_binary/.",
    )
    args = parser.parse_args()
    main(args.parameters_file, args.binary)

    # %%
