# %%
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
from matplotlib.patches import Patch
from tqdm import tqdm

from src.utils.ebm_features import (
    aggregate_curves,
    extract_curve,
    load_all_splits,
    load_params,
    load_rev_data,
    nice_limits,
)

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# Custom functions and parameters
Y_SCORE_MIN = -0.6
Y_SCORE_MAX = 0.6
Y_SCORE_STEP = 0.2


def load_curve_points(splits, feature_name, plot_params):
    curves = {"xp": [], "yp": []}
    feature_info = None
    for model_split, feature_scores_clean in tqdm(splits, desc="Extracting features"):

        if feature_info is None:
            row = feature_scores_clean.filter(pl.col("feature") == feature_name)
            feature_info = row.row(0, named=True)

        X_feature, y_feature = extract_curve(model_split, feature_info)

        curves["xp"].append(X_feature)
        curves["yp"].append(y_feature)

    xp, yp = curves["xp"], curves["yp"]

    # prepare common x grid
    num_points = plot_params.get("num_points", 1000)
    common_x, ys_classes = aggregate_curves(xp, yp, num_points)

    # Retrieve original data for histogram
    x_orig = rev_data["X"][feature_info["original_feature"]].to_numpy()

    # Rescale both by the conversion factor
    common_x = common_x * plot_params.get("conv_factor", 1)
    x_orig = x_orig * plot_params.get("conv_factor", 1)

    return feature_info, {"ebm": (common_x, ys_classes), "pop": x_orig}


def plot_paper_binary_feature(plot_params_dict, feature_data):
    # Prepare figure
    sns.set_style("whitegrid")
    # sns.set_context("notebook")
    fig, axes = plt.subplots(
        2,
        len(plot_params_dict),
        figsize=(8, 5),
        sharex="col",
        # layout="constrained",
        gridspec_kw={"hspace": 0.02, "wspace": 0.02},
    )
    # Make it so top row shares y axes
    for ax in axes[0, 1:]:
        ax.sharey(axes[0, 0])
        ax.tick_params(labelleft=False)

    # Assign axes
    axes_dict = {k: (axes[0, i], axes[1, i]) for i, k in enumerate(plot_params_dict)}

    for i_f, feature_name in enumerate(plot_params_dict):
        # Prepare axes
        ax1, ax2 = axes_dict[feature_name]

        # Prepare plotting data
        curve_points = feature_data[feature_name]["curve_points"]
        x_plot, ys_classes = curve_points["ebm"]
        x_orig = curve_points["pop"]

        # The plotting rationale assume the first binary point is rounded
        # to 0.25 and the second to 0.75
        x_plot[x_plot == x_plot[0]] = 0.25
        x_plot[x_plot == x_plot[1]] = 0.75
        x_orig[x_orig == x_orig[0]] = 0.0
        x_orig[x_orig == x_orig[1]] = 1.0

        # Prepare plotting params
        plot_params = plot_params_dict[feature_name]
        y_score_min = plot_params.get("y_score_min", Y_SCORE_MIN)
        y_score_max = plot_params.get("y_score_max", Y_SCORE_MAX)
        y_score_step = plot_params.get("y_score_step", Y_SCORE_STEP)
        x_min = plot_params.get("x_min", x_plot.min())
        x_max = plot_params.get("x_max", x_plot.max())
        x_step = plot_params.get("x_step", (x_max - x_min) / 10)
        x_label = plot_params.get("x_label", feature_name)

        # Loop over the classes to plot every line
        y_min, y_max = None, None
        x_offset = np.array([0, 0.5 / 3, 0.5 / 3 * 2]) + 0.5 / 6 - 0.25
        for i, (class_name, (mean_y, std_y)) in enumerate(ys_classes.items()):
            # Plot the errorbar
            ax1.errorbar(
                x=x_plot + x_offset[i],
                y=mean_y,
                yerr=std_y,
                capsize=5,
                marker="",
                markersize=3,
                linestyle="none",
                label=f"{class_name} All splits ±1 std",
            )
            ax1.bar(
                x=x_plot + x_offset[i],
                height=mean_y,
                width=0.5 / 3 * 0.95,
                align="center",
                alpha=0.7,
                label=f"{class_name} All splits mean",
            )
            # Save for nicer limits later
            curve_min = (mean_y - std_y).min()
            curve_max = (mean_y + std_y).max()
            y_min = curve_min if y_min is None else min(y_min, curve_min)
            y_max = curve_max if y_max is None else max(y_max, curve_max)

        hist, _, _ = ax2.hist(
            x_orig.astype(float),
            bins=2,
            edgecolor="white",
            facecolor="#8e9094",
            density=False,
        )

        # Legend
        if i_f == 0:
            handles, labels = ax1.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="outside upper center",
                # bbox_to_anchor=(-0.14, 1.30),
                ncol=3,
                frameon=False,
                fontsize=9,
            )

        # Finish up
        if i_f == 0:
            ax1.set_ylabel("Score")
            ax2.set_ylabel("Population")
        ax1.set_ylim(y_score_min, y_score_max)
        ax1.set_yticks(
            np.arange(y_score_min, y_score_max + y_score_step * 0.9, y_score_step)
        )
        # Set common tikcs for population
        ax2.set_yticks(np.arange(0, 30000, 5000))
        ax2.set_ylim(0, 29000)
        if i_f != 0:
            ax2.tick_params(labelleft=False)
        # Set common x axes
        ax2.set_xlabel(x_label)
        ax2.set_xlim(-0.05, 1.05)
        x_ticks = np.concatenate(
            [[x_plot[0] + x_offset], [x_plot[1] + x_offset]], axis=1
        )[0]
        x_ticklabels = [
            (
                0
                if t == x_plot[0] + x_offset[1]
                else 1 if t == x_plot[1] + x_offset[1] else ""
            )
            for t in x_ticks
        ]
        ax2.set_xticks(x_ticks)
        ax2.set_xticklabels(x_ticklabels)
        ax2.grid(True)

    return fig


# %%
# -- Shared setup --
# In an interactive session, run this cell once per rev. `splits` holds
# every CV split's fitted model + cleaned feature scores in memory, so
# both plot_targeted_features and plot_category_raw below can be called
# (and re-called, as many times as you like while you explore) without
# re-reading anything from disk.
rev = "ternary_365-1095_main-features"

params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
params_plot = load_params(params_path)

rev_data = load_rev_data(rev)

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
splits = load_all_splits(rev, n_repeats, n_folds, concept)

# %% RANKING
# == RANKING ==========================================================
i = 0
feature_scores_clean_all = []
for model_split, feature_scores_clean in tqdm(
    splits, desc="Extracting features for ranking"
):
    feature_scores_clean = feature_scores_clean.with_columns(pl.lit(i).alias("index"))
    feature_scores_clean_all.append(feature_scores_clean)
    i += 1
feature_scores_clean_all = pl.concat(feature_scores_clean_all)

# Combine and compute mean and std for each feature
ranking = (
    feature_scores_clean_all.group_by("preprocessor", "feature")
    .agg(
        pl.col("score").mean().round(3).alias("mean"),
        pl.col("score").std().round(3).alias("std"),
    )
    .sort("mean", descending=True)
)

# save to excel
ranking.select("feature", "mean", "std").to_pandas().to_excel(
    f"data/analysis/paper/{rev}/features_ranking.xlsx", index=False
)

# Prepare figure
sns.set_style("whitegrid")
fig, ax = plt.subplots(1, 1, figsize=(8, 6))

# Prepare data
n_top = 25
top = (
    ranking.with_columns(
        pl.when(
            pl.col("preprocessor").str.contains("measurement")
            & ~pl.col("preprocessor").str.contains("measurement_slope")
        )
        .then(
            pl.col("feature").str.replace_many(
                {
                    " [#/volume]": "",
                    " [Mass/volume]": "",
                    " [Enzymatic activity/volume]": "",
                }
            )
        )
        .otherwise(pl.col("feature"))
    )
    .head(n_top)
    .sort("mean")
)
features = top.get_column("feature")
means = top.get_column("mean")
stds = top.get_column("std")

# Assign a color to each feature according to its preprocessor
palette = sns.color_palette("muted", n_colors=3).as_hex()
group_to_color = {
    "Demographics": palette[0],
    "Chronic conditions": palette[1],
    "Measurements": palette[2],
}

colors_dict = {
    "sociodemo_age_prep_sociodemo_age": group_to_color["Demographics"],
    "sociodemo_gender_prep_sociodemo_gender": group_to_color["Demographics"],
    "count_num_chronic_bps_flag_group": group_to_color["Chronic conditions"],
    "num_median_robust_measurement": group_to_color["Measurements"],
}
colors = (
    top.with_columns(pl.col("preprocessor").replace(colors_dict).alias("colors"))
    .get_column("colors")
    .to_list()
)

# Actual plotting
bars = ax.barh(features, means, color=colors)
ax.errorbar(y=features, x=means, xerr=stds, ls="", c="k")

# Build one legend entry per unique group
legend_handles = [
    Patch(facecolor=color, label=group) for group, color in group_to_color.items()
]

ax.set_xlabel("Mean ebm score")
ax.set_title(f"Top {n_top} features")
ax.legend(handles=legend_handles, title="Feature type", frameon=True, loc="lower right")
# fig.tight_layout()
fig.savefig(f"data/analysis/paper/{rev}/top_{n_top}_features.png", dpi=300)

# %% AGE
# == AGE ==============================================================
# -- Define feature_name and parameters for plotting ------------------
feature_name = "Age at index (days)"

plot_params = {
    "conv_factor": 1 / 365,
    "x_label": "Age at index date (years)",
    "x_max": 100,
    "x_min": 15,
    "x_step": 5,
    "y_score_max": 1.2,
    "y_score_min": -1.0,
    "y_score_step": 0.2,
}

# -- Manual extraction of feature points across splits ----------------
feature_info, curve_points = load_curve_points(splits, feature_name, plot_params)
common_x, ys_classes = curve_points["ebm"]
x_orig = curve_points["pop"]

# -- Plotting ---------------------------------------------------------
# Prepare plotting params
y_score_min = plot_params.get("y_score_min", -0.5)
y_score_max = plot_params.get("y_score_max", 0.5)
y_score_step = plot_params.get("y_score_step", 0.1)
x_min = plot_params.get("x_min", common_x.min())
x_max = plot_params.get("x_max", common_x.max())
x_step = plot_params.get("x_step", (x_max - x_min) / 10)
x_label = plot_params.get("x_label", feature_name)
bins = np.arange(x_min, x_max + 1, x_step / 2)


# Prepare figure
sns.set_style("whitegrid")
# sns.set_context("notebook")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

# Loop over the classes to plot every line
for class_name, (mean_y, std_y) in ys_classes.items():

    # Plot ebm feature
    ax1.plot(common_x, mean_y, ls=":", alpha=0.8, label=f"{class_name} All splits mean")
    ax1.fill_between(
        common_x,
        mean_y - std_y,
        mean_y + std_y,
        alpha=0.3,
        label=f"{class_name} All splits ±1 std",
    )

    # Plot population
    hist, _, _ = ax2.hist(
        x_orig, bins=bins, density=False, edgecolor="white", facecolor="#8e9094"
    )

    # Legend
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.28),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )

    # Finish up
    ax1.set_ylabel("Score")
    ax2.set_ylabel("Population")
    ax2.set_xlabel(x_label)
    ax1.set_ylim(y_score_min, y_score_max)
    ax1.set_yticks(
        np.arange(y_score_min, y_score_max + y_score_step * 0.9, y_score_step)
    )
    for ax in (ax1, ax2):
        ax.set_xticks(np.arange(0, x_max + 1, x_step))
        ax.set_xlim(x_min, x_max)
        ax.grid(True)

fig.tight_layout()
fig.savefig(save_dir / "age.png", dpi=300)
plt.show(fig)
plt.close(fig)


# %% AFP
# == AFP ==============================================================

params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
params_plot = load_params(params_path)


# -- Define feature_name and parameters for plotting ------------------
feature_name = (
    "median Alpha-1-fetoprotein.tumor marker [Mass/volume] in Serum or Plasma"
)

plot_params = {
    "conv_factor": 1,
    "x_label": "AFP (µg/L)",
    "x_max": 40,
    "x_min": 0,
    "x_step": 4,
    "num_points": 10000,
    "y_score_max": 0.3,
    "y_score_min": -0.5,
    "y_score_step": 0.1,
}

# -- Manual extraction of feature points across splits ----------------
feature_info, curve_points = load_curve_points(splits, feature_name, plot_params)
common_x, ys_classes = curve_points["ebm"]
x_orig = curve_points["pop"]

# -- Plotting ---------------------------------------------------------
# Prepare plotting params
y_score_min = plot_params.get("y_score_min", -0.5)
y_score_max = plot_params.get("y_score_max", 0.5)
y_score_step = plot_params.get("y_score_step", 0.1)
x_min = plot_params.get("x_min", common_x.min())
x_max = plot_params.get("x_max", common_x.max())
x_step = plot_params.get("x_step", (x_max - x_min) / 10)
x_label = plot_params.get("x_label", feature_name)
bins = np.arange(x_min, x_max + 1, x_step / 2)


# Prepare figure
sns.set_style("whitegrid")
# sns.set_context("notebook")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

# Loop over the classes to plot every line
for class_name, (mean_y, std_y) in ys_classes.items():

    # Plot ebm feature
    ax1.plot(common_x, mean_y, ls=":", alpha=0.8, label=f"{class_name} All splits mean")
    ax1.fill_between(
        common_x,
        mean_y - std_y,
        mean_y + std_y,
        alpha=0.3,
        label=f"{class_name} All splits ±1 std",
    )

    # Plot population
    hist, _, _ = ax2.hist(
        x_orig, bins=bins, density=False, edgecolor="white", facecolor="#8e9094"
    )

# Legend
ax1.legend(
    loc="upper center", bbox_to_anchor=(0.48, 1.28), ncol=3, frameon=False, fontsize=9.5
)

# Finish up
ax1.set_ylabel("Score")
ax2.set_ylabel("Population")
ax2.set_xlabel(x_label)
ax1.set_ylim(y_score_min, y_score_max)
ax1.set_yticks(np.arange(y_score_min, y_score_max + y_score_step * 0.9, y_score_step))
for ax in (ax1, ax2):
    ax.set_xticks(np.arange(0, x_max + 1, x_step))
    ax.set_xlim(x_min, x_max)
    ax.grid(True)

fig.tight_layout()
fig.savefig(save_dir / "AFP.png", dpi=300)
plt.show(fig)
plt.close(fig)


# %% Platelets
# == Platelets ==============================================================

params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
params_plot = load_params(params_path)


# -- Define feature_name and parameters for plotting ------------------
feature_name = "median Platelets [#/volume] in Blood by Automated count"

plot_params = {
    "conv_factor": 1,
    "x_label": "Platelets Count (10^9/L)",
    "x_max": 500,
    "x_min": 0,
    "x_step": 50,
    "num_points": 1000,
    "y_score_max": 0.3,
    "y_score_min": -0.5,
    "y_score_step": 0.1,
}

# -- Manual extraction of feature points across splits ----------------
feature_info, curve_points = load_curve_points(splits, feature_name, plot_params)
common_x, ys_classes = curve_points["ebm"]
x_orig = curve_points["pop"]

# -- Plotting ---------------------------------------------------------
# Prepare plotting params
y_score_min = plot_params.get("y_score_min", -0.5)
y_score_max = plot_params.get("y_score_max", 0.5)
y_score_step = plot_params.get("y_score_step", 0.1)
x_min = plot_params.get("x_min", common_x.min())
x_max = plot_params.get("x_max", common_x.max())
x_step = plot_params.get("x_step", (x_max - x_min) / 10)
x_label = plot_params.get("x_label", feature_name)
bins = np.arange(x_min, x_max + 1, x_step / 2)


# Prepare figure
sns.set_style("whitegrid")
# sns.set_context("notebook")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

# Loop over the classes to plot every line
for class_name, (mean_y, std_y) in ys_classes.items():

    # Plot ebm feature
    ax1.plot(common_x, mean_y, ls=":", alpha=0.8, label=f"{class_name} All splits mean")
    ax1.fill_between(
        common_x,
        mean_y - std_y,
        mean_y + std_y,
        alpha=0.3,
        label=f"{class_name} All splits ±1 std",
    )

    # Plot population
    hist, _, _ = ax2.hist(
        x_orig, bins=bins, density=False, edgecolor="white", facecolor="#8e9094"
    )

# Legend
ax1.legend(
    loc="upper center", bbox_to_anchor=(0.48, 1.28), ncol=3, frameon=False, fontsize=9.5
)

# Finish up
ax1.set_ylabel("Score")
ax2.set_ylabel("Population")
ax2.set_xlabel(x_label)
ax1.set_ylim(y_score_min, y_score_max)
ax1.set_yticks(np.arange(y_score_min, y_score_max + y_score_step * 0.9, y_score_step))
for ax in (ax1, ax2):
    ax.set_xticks(np.arange(0, x_max + 1, x_step))
    ax.set_xlim(x_min, x_max)
    ax.grid(True)

fig.tight_layout()
fig.savefig(save_dir / "platelets.png", dpi=300)
plt.show(fig)
plt.close(fig)


# %% Alb, PS, bilirubin
# == Albumin, prothrombin time and bilirubin ==========================

# -- Define feature_name and parameters for plotting ------------------
feature_names = [
    "median Albumin [Mass/volume] in Serum or Plasma",
    "median Prothrombin time (PT)",
    "median Bilirubin.total [Moles/volume] in Serum or Plasma",
]

plot_params_dict = {
    "median Albumin [Mass/volume] in Serum or Plasma": {
        "conv_factor": 1,
        "x_label": "Albumin (g/L)",
        "x_max": 60,
        "x_min": 0,
        "x_step": 10,
        "num_points": 1000,
        "y_score_max": 0.3,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
    },
    "median Prothrombin time (PT)": {
        "conv_factor": 1,
        "x_label": "PT (s)",
        "x_max": 40,
        "x_min": 5,
        "x_step": 5,
        "num_points": 1000,
        "y_score_max": 0.3,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
    },
    "median Bilirubin.total [Moles/volume] in Serum or Plasma": {
        "conv_factor": 1 / 17.1,
        "x_label": "Total Bilirubin (µmol/L)",
        "x_max": 5,
        "x_min": 0,
        "x_step": 1,
        "num_points": 1000,
        "y_score_max": 0.3,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
    },
}

# -- Manual extraction of feature points across splits ----------------
feature_data = {}
for feature_name in feature_names:
    plot_params = plot_params_dict[feature_name]
    feature_info, curve_points = load_curve_points(splits, feature_name, plot_params)
    feature_data[feature_name] = {
        "feature_info": feature_info,
        "curve_points": curve_points,
    }

# -- Plotting ---------------------------------------------------------
# Prepare figure
sns.set_style("whitegrid")
# sns.set_context("notebook")
fig, axes = plt.subplots(
    2,
    3,
    figsize=(8, 5),
    sharex="col",
    # layout="constrained",
    gridspec_kw={"hspace": 0.02, "wspace": 0.02},
)
# Make it so top row shares y axes
for ax in axes[0, 1:]:
    ax.sharey(axes[0, 0])
    ax.tick_params(labelleft=False)

# Assign axes
axes_dict = {
    "median Albumin [Mass/volume] in Serum or Plasma": (axes[0, 0], axes[1, 0]),
    "median Prothrombin time (PT)": (axes[0, 1], axes[1, 1]),
    "median Bilirubin.total [Moles/volume] in Serum or Plasma": (
        axes[0, 2],
        axes[1, 2],
    ),
}

for i_f, feature_name in enumerate(feature_names):
    # Prepare axes
    ax1, ax2 = axes_dict[feature_name]

    # Prepare plotting data
    curve_points = feature_data[feature_name]["curve_points"]
    common_x, ys_classes = curve_points["ebm"]
    x_orig = curve_points["pop"]

    # Prepare plotting params
    plot_params = plot_params_dict[feature_name]
    y_score_min = plot_params.get("y_score_min", -0.5)
    y_score_max = plot_params.get("y_score_max", 0.5)
    y_score_step = plot_params.get("y_score_step", 0.1)
    x_min = plot_params.get("x_min", common_x.min())
    x_max = plot_params.get("x_max", common_x.max())
    x_step = plot_params.get("x_step", (x_max - x_min) / 10)
    x_label = plot_params.get("x_label", feature_name)
    bins = np.arange(x_min, x_max + 1, x_step / 2)

    # Loop over the classes to plot every line
    for class_name, (mean_y, std_y) in ys_classes.items():

        # Plot ebm feature
        ax1.plot(
            common_x, mean_y, ls=":", alpha=0.8, label=f"{class_name} All splits mean"
        )
        ax1.fill_between(
            common_x,
            mean_y - std_y,
            mean_y + std_y,
            alpha=0.3,
            label=f"{class_name} All splits ±1 std",
        )

        # Plot population
        hist, _, _ = ax2.hist(
            x_orig, bins=bins, density=False, edgecolor="white", facecolor="#8e9094"
        )

    # Legend
    if i_f == 0:
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            # bbox_to_anchor=(-0.14, 1.30),
            ncol=3,
            frameon=False,
            fontsize=9,
        )

    # Finish up
    if i_f == 0:
        ax1.set_ylabel("Score")
        ax2.set_ylabel("Population")
    ax2.set_xlabel(x_label)
    ax1.set_ylim(y_score_min, y_score_max)
    ax1.set_yticks(
        np.arange(y_score_min, y_score_max + y_score_step * 0.9, y_score_step)
    )
    # Set common tikcs for population
    ax2.set_yticks(np.linspace(0, 6000, 7))
    ax2.set_ylim(0, 5900)
    if i_f != 0:
        ax2.tick_params(labelleft=False)
    # Set common y axes for ebm
    ax1.set_xticks(np.arange(0, x_max + 1, x_step))
    ax1.set_xlim(x_min - x_step * 0.3, x_max + x_step * 0.3)
    ax1.grid(True)

# fig.tight_layout()
fig.savefig(save_dir / "albumin_PT_bilirubin.png", dpi=300)
plt.show(fig)
plt.close(fig)

# %% AST and ALT
# == AST and ALT ======================================================

# -- Define feature_name and parameters for plotting ------------------
feature_names = [
    "median Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma",
    "median Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma",
]

plot_params_dict = {
    "median Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma": {
        "conv_factor": 1 / 0.0167,
        "x_label": "AST (IU/L)",
        "x_max": 150,
        "x_min": 0,
        "x_step": 20,
        "num_points": 1000,
        "y_score_max": 0.3,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
    },
    "median Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma": {
        "conv_factor": 1 / 0.0167,
        "x_label": "ALT (IU/L)",
        "x_max": 100,
        "x_min": 0,
        "x_step": 20,
        "num_points": 1000,
        "y_score_max": 0.3,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
    },
}

# -- Manual extraction of feature points across splits ----------------
feature_data = {}
for feature_name in feature_names:
    plot_params = plot_params_dict[feature_name]
    feature_info, curve_points = load_curve_points(splits, feature_name, plot_params)
    feature_data[feature_name] = {
        "feature_info": feature_info,
        "curve_points": curve_points,
    }

# -- Plotting ---------------------------------------------------------
# Prepare figure
sns.set_style("whitegrid")
# sns.set_context("notebook")
fig, axes = plt.subplots(
    2,
    2,
    figsize=(8, 5),
    sharex="col",
    # layout="constrained",
    gridspec_kw={"hspace": 0.02, "wspace": 0.02},
)
# Make it so top row shares y axes
for ax in axes[0, 1:]:
    ax.sharey(axes[0, 0])
    ax.tick_params(labelleft=False)

# Assign axes
axes_dict = {
    "median Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma": (
        axes[0, 0],
        axes[1, 0],
    ),
    "median Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma": (
        axes[0, 1],
        axes[1, 1],
    ),
}

for i_f, feature_name in enumerate(feature_names):
    # Prepare axes
    ax1, ax2 = axes_dict[feature_name]

    # Prepare plotting data
    curve_points = feature_data[feature_name]["curve_points"]
    common_x, ys_classes = curve_points["ebm"]
    x_orig = curve_points["pop"]

    # Prepare plotting params
    plot_params = plot_params_dict[feature_name]
    y_score_min = plot_params.get("y_score_min", -0.5)
    y_score_max = plot_params.get("y_score_max", 0.5)
    y_score_step = plot_params.get("y_score_step", 0.1)
    x_min = plot_params.get("x_min", common_x.min())
    x_max = plot_params.get("x_max", common_x.max())
    x_step = plot_params.get("x_step", (x_max - x_min) / 10)
    x_label = plot_params.get("x_label", feature_name)
    bins = np.arange(x_min, x_max + 1, x_step / 2)

    # Loop over the classes to plot every line
    for class_name, (mean_y, std_y) in ys_classes.items():

        # Plot ebm feature
        ax1.plot(
            common_x, mean_y, ls=":", alpha=0.8, label=f"{class_name} All splits mean"
        )
        ax1.fill_between(
            common_x,
            mean_y - std_y,
            mean_y + std_y,
            alpha=0.3,
            label=f"{class_name} All splits ±1 std",
        )

    # Plot population
    hist, _, _ = ax2.hist(
        x_orig, bins=bins, density=False, edgecolor="white", facecolor="#8e9094"
    )

    # Legend
    if i_f == 0:
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            # bbox_to_anchor=(-0.14, 1.30),
            ncol=3,
            frameon=False,
            fontsize=9,
        )

    # Finish up
    if i_f == 0:
        ax1.set_ylabel("Score")
        ax2.set_ylabel("Population")
    ax2.set_xlabel(x_label)
    ax1.set_ylim(y_score_min, y_score_max)
    ax1.set_yticks(
        np.arange(y_score_min, y_score_max + y_score_step * 0.9, y_score_step)
    )
    # Set common tikcs for population
    ax2.set_yticks(np.linspace(0, 5000, 6))
    ax2.set_ylim(0, 4900)
    if i_f != 0:
        ax2.tick_params(labelleft=False)
    # Set common y axes for ebm
    ax1.set_xticks(np.arange(0, x_max + 1, x_step))
    ax1.set_xlim(x_min - x_step * 0.1, x_max + x_step * 0.1)
    ax1.grid(True)

# fig.tight_layout()
fig.savefig(save_dir / "AST_ALT.png", dpi=300)
plt.show(fig)
plt.close(fig)


# %% K70, K74 and K76
# == K70, K74 and K76 binary contributions ===========================

# -- Define feature_name and parameters for plotting ------------------
feature_names = [
    "chronic K70 Alcoholic liver disease",
    "chronic K74 Fibrosis and cirrhosis of liver",
    "chronic K76 Other diseases of liver",
]

plot_params_dict = {
    "chronic K70 Alcoholic liver disease": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "K70\nAlcoholic liver disease",
    },
    "chronic K74 Fibrosis and cirrhosis of liver": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "K74\nFibrosis and cirrhosis of liver",
    },
    "chronic K76 Other diseases of liver": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "K76\nOther diseases of liver",
    },
}

# -- Manual extraction of feature points across splits ----------------
feature_data = {}
for feature_name in feature_names:
    plot_params = plot_params_dict[feature_name]
    feature_info, curve_points = load_curve_points(splits, feature_name, plot_params)
    feature_data[feature_name] = {
        "feature_info": feature_info,
        "curve_points": curve_points,
    }

# -- Plotting ---------------------------------------------------------
# Prepare figure
sns.set_style("whitegrid")
# sns.set_context("notebook")
fig, axes = plt.subplots(
    2,
    3,
    figsize=(8, 5),
    sharex="col",
    # layout="constrained",
    gridspec_kw={"hspace": 0.02, "wspace": 0.02},
)
# Make it so top row shares y axes
for ax in axes[0, 1:]:
    ax.sharey(axes[0, 0])
    ax.tick_params(labelleft=False)

# Assign axes
axes_dict = {
    "chronic K70 Alcoholic liver disease": (axes[0, 0], axes[1, 0]),
    "chronic K74 Fibrosis and cirrhosis of liver": (axes[0, 1], axes[1, 1]),
    "chronic K76 Other diseases of liver": (
        axes[0, 2],
        axes[1, 2],
    ),
}

for i_f, feature_name in enumerate(feature_names):
    # Prepare axes
    ax1, ax2 = axes_dict[feature_name]

    # Prepare plotting data
    curve_points = feature_data[feature_name]["curve_points"]
    x_plot, ys_classes = curve_points["ebm"]
    x_orig = curve_points["pop"]

    # The plotting rationale assume the first binary point is rounded
    # to 0.25 and the second to 0.75
    x_plot[x_plot == x_plot[0]] = 0.25
    x_plot[x_plot == x_plot[1]] = 0.75

    # Prepare plotting params
    plot_params = plot_params_dict[feature_name]
    y_score_min = plot_params.get("y_score_min", -0.6)
    y_score_max = plot_params.get("y_score_max", 0.5)
    y_score_step = plot_params.get("y_score_step", 0.1)
    x_min = plot_params.get("x_min", x_plot.min())
    x_max = plot_params.get("x_max", x_plot.max())
    x_step = plot_params.get("x_step", (x_max - x_min) / 10)
    x_label = plot_params.get("x_label", feature_name)
    bins = np.arange(x_min, x_max + 1, x_step / 2)

    # Loop over the classes to plot every line
    y_min, y_max = None, None
    xbar_separation = 0.5
    x_offset = (
        np.array([0, xbar_separation / 3, xbar_separation / 3 * 2]) + 0.5 / 6 - 0.25
    )
    for i, (class_name, (mean_y, std_y)) in enumerate(ys_classes.items()):
        # Plot the errorbar
        ax1.errorbar(
            x=x_plot + x_offset[i],
            y=mean_y,
            yerr=std_y,
            capsize=5,
            marker="",
            markersize=3,
            linestyle="none",
            label=f"{class_name} All splits ±1 std",
        )
        ax1.bar(
            x=x_plot + x_offset[i],
            height=mean_y,
            width=xbar_separation / 3 * 0.95,
            align="center",
            alpha=0.7,
            label=f"{class_name} All splits mean",
        )
        # Save for nicer limits later
        curve_min = (mean_y - std_y).min()
        curve_max = (mean_y + std_y).max()
        y_min = curve_min if y_min is None else min(y_min, curve_min)
        y_max = curve_max if y_max is None else max(y_max, curve_max)

    hist, _, _ = ax2.hist(
        x_orig.astype(float),
        bins=2,
        edgecolor="white",
        facecolor="#8e9094",
        density=False,
    )

    # Legend
    if i_f == 0:
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            # bbox_to_anchor=(-0.14, 1.30),
            ncol=3,
            frameon=False,
            fontsize=9,
        )

    # Finish up
    if i_f == 0:
        ax1.set_ylabel("Score")
        ax2.set_ylabel("Population")
    ax1.set_ylim(y_score_min, y_score_max)
    ax1.set_yticks(
        np.arange(y_score_min, y_score_max + y_score_step * 0.9, y_score_step)
    )
    # Set common tikcs for population
    ax2.set_yticks(np.arange(0, 20000, 3000))
    ax2.set_ylim(0, 19900)
    if i_f != 0:
        ax2.tick_params(labelleft=False)
    # Set common x axes
    ax2.set_xlabel(x_label)
    ax2.set_xlim(-0.05, 1.05)
    x_ticks = np.concatenate([[x_plot[0] + x_offset], [x_plot[1] + x_offset]], axis=1)[
        0
    ]
    x_ticklabels = [
        0 if t == x_plot[0] else 1 if t == x_plot[1] else "" for t in x_ticks
    ]
    ax2.set_xticks(x_ticks)
    ax2.set_xticklabels(x_ticklabels)
    ax2.grid(True)

# fig.tight_layout()
fig.savefig(save_dir / "K70_K74_K76.png", dpi=300)
plt.show(fig)
plt.close(fig)

# %% K71, K73 and K75
# == K71, K73 and K75 binary contributions ===========================

# -- Define feature_name and parameters for plotting ------------------
feature_names = [
    "chronic K71 Toxic liver disease",  # Low 1
    "chronic K73 Chronic hepatitis, not elsewhere classified",  #  Low 1
    "chronic K75 Other inflammatory liver diseases",  # Low 1
]

plot_params_dict = {
    "chronic K71 Toxic liver disease": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "K71 Toxic liver disease",
    },
    "chronic K73 Chronic hepatitis, not elsewhere classified": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "K73 Chronic hepatitis,\nnot elsewhere classified",
    },
    "chronic K75 Other inflammatory liver diseases": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "K75 Other inflammatory\nliver diseases",
    },
}

# -- Manual extraction of feature points across splits ----------------
feature_data = {}
for feature_name in feature_names:
    plot_params = plot_params_dict[feature_name]
    feature_info, curve_points = load_curve_points(splits, feature_name, plot_params)
    feature_data[feature_name] = {
        "feature_info": feature_info,
        "curve_points": curve_points,
    }

# -- Plotting ---------------------------------------------------------
# Prepare figure
sns.set_style("whitegrid")
# sns.set_context("notebook")
fig, axes = plt.subplots(
    2,
    3,
    figsize=(8, 5),
    sharex="col",
    # layout="constrained",
    gridspec_kw={"hspace": 0.02, "wspace": 0.02},
)
# Make it so top row shares y axes
for ax in axes[0, 1:]:
    ax.sharey(axes[0, 0])
    ax.tick_params(labelleft=False)

# Assign axes
axes_dict = {
    "chronic K71 Toxic liver disease": (axes[0, 0], axes[1, 0]),
    "chronic K73 Chronic hepatitis, not elsewhere classified": (axes[0, 1], axes[1, 1]),
    "chronic K75 Other inflammatory liver diseases": (
        axes[0, 2],
        axes[1, 2],
    ),
}

for i_f, feature_name in enumerate(feature_names):
    # Prepare axes
    ax1, ax2 = axes_dict[feature_name]

    # Prepare plotting data
    curve_points = feature_data[feature_name]["curve_points"]
    x_plot, ys_classes = curve_points["ebm"]
    x_orig = curve_points["pop"]

    # The plotting rationale assume the first binary point is rounded
    # to 0.25 and the second to 0.75
    x_plot[x_plot == x_plot[0]] = 0.25
    x_plot[x_plot == x_plot[1]] = 0.75
    x_orig[x_orig == x_orig[0]] = 0.0
    x_orig[x_orig == x_orig[1]] = 1.0

    # Prepare plotting params
    plot_params = plot_params_dict[feature_name]
    y_score_min = plot_params.get("y_score_min", -0.4)
    y_score_max = plot_params.get("y_score_max", 0.6)
    y_score_step = plot_params.get("y_score_step", 0.1)
    x_min = plot_params.get("x_min", x_plot.min())
    x_max = plot_params.get("x_max", x_plot.max())
    x_step = plot_params.get("x_step", (x_max - x_min) / 10)
    x_label = plot_params.get("x_label", feature_name)
    bins = np.arange(x_min, x_max + 1, x_step / 2)

    # Loop over the classes to plot every line
    y_min, y_max = None, None
    x_offset = np.array([0, 0.5 / 3, 0.5 / 3 * 2]) + 0.5 / 6 - 0.25
    for i, (class_name, (mean_y, std_y)) in enumerate(ys_classes.items()):
        # Plot the errorbar
        ax1.errorbar(
            x=x_plot + x_offset[i],
            y=mean_y,
            yerr=std_y,
            capsize=5,
            marker="",
            markersize=3,
            linestyle="none",
            label=f"{class_name} All splits ±1 std",
        )
        ax1.bar(
            x=x_plot + x_offset[i],
            height=mean_y,
            width=0.5 / 3 * 0.95,
            align="center",
            alpha=0.7,
            label=f"{class_name} All splits mean",
        )
        # Save for nicer limits later
        curve_min = (mean_y - std_y).min()
        curve_max = (mean_y + std_y).max()
        y_min = curve_min if y_min is None else min(y_min, curve_min)
        y_max = curve_max if y_max is None else max(y_max, curve_max)

    hist, _, _ = ax2.hist(
        x_orig.astype(float),
        bins=2,
        edgecolor="white",
        facecolor="#8e9094",
        density=False,
    )

    # Legend
    if i_f == 0:
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            # bbox_to_anchor=(-0.14, 1.30),
            ncol=3,
            frameon=False,
            fontsize=9,
        )

    # Finish up
    if i_f == 0:
        ax1.set_ylabel("Score")
        ax2.set_ylabel("Population")
    ax1.set_ylim(y_score_min, y_score_max)
    ax1.set_yticks(
        np.arange(y_score_min, y_score_max + y_score_step * 0.9, y_score_step)
    )
    # Set common tikcs for population
    ax2.set_yticks(np.arange(0, 400000, 5000))
    ax2.set_ylim(0, 27000)
    if i_f != 0:
        ax2.tick_params(labelleft=False)
    # Set common x axes
    ax2.set_xlabel(x_label)
    ax2.set_xlim(-0.05, 1.05)
    x_ticks = np.concatenate([[x_plot[0] + x_offset], [x_plot[1] + x_offset]], axis=1)[
        0
    ]
    x_ticklabels = [
        0 if t == x_plot[0] + x_offset[1] else 1 if t == x_plot[1] + x_offset[1] else ""
        for t in x_ticks
    ]
    ax2.set_xticks(x_ticks)
    ax2.set_xticklabels(x_ticklabels)
    ax2.grid(True)

# fig.tight_layout()
fig.savefig(save_dir / "K71_K73_K75.png", dpi=300)
plt.show(fig)
plt.close(fig)

# %% I30-I52, I10-I15
# == I30-I52, I10-I15 binary contributions ===========================

# -- Define savename and parameters for plotting ------------------
savename = "Cardiac_conditions"

plot_params_dict = {
    "chronic I30-I52 Other forms of heart disease": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "I30-I52\nOther forms of heart disease",
    },
    "chronic E70-E90 Metabolic disorders": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "E70-E90\nMetabolic disorders",
    },
}

# -- Manual extraction of feature points across splits ----------------
feature_data = {}
for feature_name in plot_params_dict:
    plot_params = plot_params_dict[feature_name]
    feature_info, curve_points = load_curve_points(splits, feature_name, plot_params)
    feature_data[feature_name] = {
        "feature_info": feature_info,
        "curve_points": curve_points,
    }

# -- Plotting ---------------------------------------------------------
fig = plot_paper_binary_feature(plot_params_dict, feature_data)
# fig.tight_layout()
fig.savefig(save_dir / f"{savename}.png", dpi=300)
plt.show(fig)
plt.close(fig)


# %%
