"""
Standalone script to analyze how the model behaves when train and predict are
done on different years.

More clearly, the goal is to evaluate what happens with a model if:
- trains with year_1 (eg 2019)
    - predicts for year_2, year_3 and so on (eg 2020, 2021, ..)
- trains with year_1 and year_2 (eg 2019-2020)
    - predicts for year_3 and so on (eg 2021, ...)


To do this, we need to first create the population with as many years as
possible. This will fill the clean_population stage with all necessary data.

With that, we can now:
1. Train stage:
    1. Select the index_dates of the training years.
    2. Generate the features for the training years.
    3. Train using only the training years.
2. Test stage:
    1. Select the index_dates of the test years.
    2. Generate new features for the test years.
    3. Predict for each subsequent test year.
3. Evaluate results
"""

# %%
import os
import pathlib
import warnings

import dvc.api
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import yaml
from dotenv import find_dotenv
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

from src.utils.files import read_params
from src.utils.metrics import calculate_confusion_matrix_metrics

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# -- Load Data --
rev = "livid-vine"

with dvc.api.open("params.yaml", rev=rev, mode="rb") as f:
    params = yaml.safe_load(f)

with dvc.api.open("data/train/cv_results.pkl", rev=rev, mode="rb") as f:
    cv_results = joblib.load(f)

# Load the model trained on all data
with dvc.api.open("data/train/best_model.pkl", rev=rev, mode="rb") as f:
    best_model = joblib.load(f)

with dvc.api.open("data/train/y.parquet", rev=rev, mode="rb") as f:
    y = pl.read_parquet(f)
with dvc.api.open("data/train/X.parquet", rev=rev, mode="rb") as f:
    X = pl.read_parquet(f)
with dvc.api.open("data/history/outcome.parquet", rev=rev, mode="rb") as f:
    outcome = pl.read_parquet(f)
    outcome = outcome.rename({"outcome": "y_true"})

# %%
# -- Train stage --
train_years = [2019]

# %%
# 1. Select the index_dates of the training years.
train_patients = (
    outcome.filter(pl.col("index_date").dt.year().is_in(train_years))
    .get_column("person_id")
    .to_list()
)

# %%
# 2. Generate the features for the training years.


# %%
# -- Get the population --
def get_split_data(cv_results, X, y, idx_split):
    # Get data splits
    train_idx = cv_results["indices"]["train"][idx_split]
    calib_idx = cv_results["indices"]["calib"][idx_split]
    test_idx = cv_results["indices"]["test"][idx_split]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_calib, y_calib = X.iloc[calib_idx], y.iloc[calib_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    # Get person_id
    X_train = X_train.reset_index().rename({"index": "person_id"}, axis=1)
    y_train = y_train.reset_index().rename({"index": "person_id"}, axis=1)
    X_calib = X_calib.reset_index().rename({"index": "person_id"}, axis=1)
    y_calib = y_calib.reset_index().rename({"index": "person_id"}, axis=1)
    X_test = X_test.reset_index().rename({"index": "person_id"}, axis=1)
    y_test = y_test.reset_index().rename({"index": "person_id"}, axis=1)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_calib": X_calib,
        "y_calib": y_calib,
        "X_test": X_test,
        "y_test": y_test,
    }


# Define split number
idx_split = 0
data_dict = get_split_data(cv_results, X, y, idx_split)

# %%
# -- Retrieve the data for each year --
years = range(2019, 2024)

metrics = []

# Iterate over splits
for idx_split in tqdm(range(0, len(cv_results["estimator"]))):
    # Retrieve the model
    model_split = cv_results["estimator"][idx_split]

    # Retrieve the data
    data_split = get_split_data(cv_results, X, y, idx_split)

    # Get true labels
    y_split = data_split["y_test"]["outcome"]
    X_split = data_split["X_test"]

    # Get probabilites
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y_proba = model_split.predict_proba(X_split)[:, 1]

    # Compute threshold-independent metrics
    # Create a dataframe with relevant data
    df_split = (
        pl.DataFrame(
            {
                "person_id": data_split["y_test"]["person_id"],
                "y_split": y_split,
                "y_proba": y_proba,
            }
        )
        .join(pl.DataFrame(outcome.reset_index()), on="person_id", how="left")
        .with_columns(pl.col("index_date").dt.year().alias("year"))
    )

    # Group and compute metrics
    metrics_split = (
        # Group the DataFrame by the "year" column so all metrics are computed per year
        df_split.group_by("year").agg(
            [
                # Bundle "y_true" and "y_proba" into a struct so both columns can be
                # accessed together inside a single map_elements call (Polars agg
                # expressions operate on one column at a time, so structing is the
                # standard workaround for multi-column custom functions)
                pl.struct(["y_true", "y_proba"])
                .map_elements(
                    # For each year-group, unpack the struct fields and pass them to
                    # sklearn's roc_auc_score to compute the Area Under the ROC Curve
                    lambda x: roc_auc_score(
                        x.struct.field("y_true"),  # ground-truth binary labels
                        x.struct.field("y_proba"),  # predicted probabilities
                    ),
                    # tell Polars the scalar return type to avoid dtype inference overhead
                    return_dtype=pl.Float64,
                )
                .alias("auroc"),  # name the resulting column "auroc"
                # Same struct trick as above — bundle both columns so they can be
                # used together in a single map_elements call
                pl.struct(["y_true", "y_proba"])
                .map_elements(
                    # Compute Average Precision (area under the Precision-Recall curve),
                    # which is more informative than AUROC on imbalanced datasets
                    lambda x: average_precision_score(
                        x.struct.field("y_true"),  # ground-truth binary labels
                        x.struct.field("y_proba"),  # predicted probabilities
                    ),
                    # tell Polars the scalar return type to avoid dtype inference overhead
                    return_dtype=pl.Float64,
                )
                .alias("avg_precision"),  # name the resulting column "avg_precision"
            ]
        )
        # Sort the resulting per-year metrics table chronologically for readability
        # and consistent downstream use (e.g. plotting, slicing by year index)
        .sort("year")
    )

    # # Compute threshold dependant metrics
    # # Get predictions
    # y_pred = (y_proba >= 0.1).astype(int)
    # # Compute metrics
    # cm_split = confusion_matrix(y_split, y_pred)
    # metrics_split = calculate_confusion_matrix_metrics(cm_split)

    metrics.append(metrics_split)


metrics = pl.concat(metrics)

# %%
# -- Plotting --
sns.set_style("whitegrid")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

# Start the figure
sns.lineplot(data=metrics, x="year", y="auroc", ax=ax1)
sns.lineplot(data=metrics, x="year", y="avg_precision", ax=ax2)

# %%
