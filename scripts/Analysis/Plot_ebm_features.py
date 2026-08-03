# %%
# %%
import importlib
import math
import os
import warnings
from pathlib import Path

import dvc.api
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import yaml
from dotenv import find_dotenv
from tqdm import tqdm

from src.utils import ebm_features

importlib.reload(ebm_features)

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# -- Shared setup --
# In an interactive session, run this cell once per rev. `splits` holds
# every CV split's fitted model + cleaned feature scores in memory, so
# both plot_targeted_features and plot_category_raw below can be called
# (and re-called, as many times as you like while you explore) without
# re-reading anything from disk.
rev = "binary_365-1095_main-features"

params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
plot_params = ebm_features.load_params(params_path)

rev_data = ebm_features.load_rev_data(rev)

with dvc.api.open("data/raw/CONCEPT.parquet", rev=rev, mode="rb") as f:
    concept = pl.read_parquet(f)

with dvc.api.open("params.yaml", rev=rev, mode="rb") as f:
    train_params = yaml.safe_load(f)
    n_repeats = train_params["train_params"]["n_repeats"]
    n_folds = train_params["train_params"]["n_folds"]

save_dir = Path(f"data/analysis/paper/{rev}/ebm_features/")
save_dir.mkdir(parents=True, exist_ok=True)

# Load splits
# splits is a list with one item per repeat*fold
# each item is 2-tuple:
#   1st item is the model pipeline object
#   2nd item is the featre_score_clean dataframe
splits = ebm_features.load_all_splits(rev, n_repeats, n_folds, concept)

# %%
# Extract general info
model_split, feature_scores_clean = splits[0]
feature_scores_clean


# %%
feature_name = (
    "median Alpha-1-fetoprotein.tumor marker [Mass/volume] in Serum or Plasma"
)
row_df, stat, name = ebm_features.resolve_feature_row(
    feature_scores_clean, feature_name
)
feature_info = row_df.row(0, named=True)
feature_info

params = ebm_features.get_feature_params(feature_info["category"], name, plot_params)

X_feature, y_feature = ebm_features.extract_curve(model_split, feature_info)
X_feature, y_feature = ebm_features.window_feature_curve(X_feature, y_feature, params)


xp = X_feature
yp = y_feature
num_points
xp_centers = [(x_i[:-1] + x_i[1:]) / 2 for x_i in xp]

x_plot, ys_classes = ebm_features.aggregate_curves(
    np.array([X_feature]), y_feature, 100
)

# %%
start_str = "median alpha-1"
matches = ebm_features.find_feature(start_str, feature_scores_clean, exact=False)


# %%
# Test numeric variable
params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
plot_params = ebm_features.load_params(params_path)
ebm_features.plot_targeted_features(
    splits,
    rev,
    ["median Alpha-1-fetoprotein.tumor marker [Mass/volume] in Serum or Plasma"],
    plot_params,
    rev_data,
    save_dir=None,
    y_ebm_lims=(-0.3, 0.3),
)


# %%
# Test binary variable
feature = "K76"
params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
plot_params = ebm_features.load_params(params_path)
for cat in plot_params.keys():
    feature_params = plot_params[cat].get(feature, None)
    if feature_params:
        print(feature_params)
        break

ebm_features.plot_targeted_features(
    splits,
    rev,
    [feature],
    plot_params,
    rev_data,
    save_dir=save_dir,
    # y_ebm_lims=(-0.03, 0.03),
)

# %%
# -- Raw exploration: every feature in a category, no windowing --
# Use this first to see everything in a category before deciding which
# features deserve an entry in config/meas_params.yaml. Cheap to re-run
# for a different category -- splits are already in memory.

ebm_features.plot_category_raw(
    splits,
    "measurement stats",
    rev,
    rev_data,
    save_dir,
    y_ebm_lims=(-0.05, 0.05),
)
# ebm_features.plot_category_raw(
#     splits,
#     "measurement slope",
#     rev,
#     rev_data,
#     save_dir,
#     y_ebm_lims=(-0.04, 0.04),
# )
ebm_features.plot_category_raw(
    splits,
    "chronic condition",
    rev,
    rev_data,
    save_dir,
    y_ebm_lims=(-0.5, 0.5),
    num_points=2,
)

# %%
# -- Targeted plotting: specific features, windowed per config --
MEASUREMENT_NAMES = [
    "bilirubin",
    # "platelets",
    # "platelet mean",
    # "alanine",
    # "albumin",
    # "alpha-1",
    # "aspartate",
    # "prothrombin",
]
STAT_NAMES = ["median"]

start_strs = [
    f"{stat} {measurement}" for measurement in MEASUREMENT_NAMES for stat in STAT_NAMES
]

ebm_features.plot_targeted_features(
    splits,
    rev,
    start_strs,
    plot_params,
    rev_data,
    save_dir,
)

ebm_features.plot_targeted_features(
    splits,
    rev,
    ["median alpha-1"],
    plot_params,
    rev_data,
    save_dir=None,
    y_ebm_lims=(-0.3, 0.3),
)

ebm_features.plot_targeted_features(
    splits,
    rev,
    ["proc_ICD10PCS_BW40"],
    plot_params,
    rev_data,
    save_dir=None,
    y_ebm_lims=(-0.3, 0.3),
)


ebm_features.plot_targeted_features(
    splits,
    rev,
    ["slope Cholesterol in VLDL"],
    plot_params,
    rev_data,
    save_dir=None,
    y_ebm_lims=(-0.05, 0.05),
)


# %%

ebm_features.plot_targeted_features(
    splits,
    rev,
    ["male"],
    plot_params,
    rev_data,
    save_dir=None,
    # y_ebm_lims=(-0.03, 0.03),
)
