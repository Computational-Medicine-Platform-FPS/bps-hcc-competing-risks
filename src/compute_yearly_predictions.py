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
