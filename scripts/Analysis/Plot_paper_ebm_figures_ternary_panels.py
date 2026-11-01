# %%
import argparse
import os
from pathlib import Path

import dvc.api
import matplotlib.pyplot as plt
import numpy as np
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
)

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# Custom functions and parameters
Y_SCORE_MIN = -0.5
Y_SCORE_MAX = 0.5
Y_SCORE_STEP = 0.1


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


def population_bars(ax, x, bins):
    """The population histogram, bins of fewer than 10 patients left empty
    (small-cell rule for released aggregates)."""
    x = np.asarray(x, dtype=float)
    counts, edges = np.histogram(x[~np.isnan(x)], bins=bins)
    ax.bar(
        edges[:-1],
        np.where(counts < 10, 0, counts),
        width=np.diff(edges),
        align="edge",
        edgecolor="white",
        facecolor="#8e9094",
    )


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
    if len(plot_params_dict) == 1:
        # Assign axes
        axes_dict = {k: (axes[0], axes[1]) for i, k in enumerate(plot_params_dict)}

    else:
        for ax in axes[0, 1:]:
            ax.sharey(axes[0, 0])
            ax.tick_params(labelleft=False)

        # Assign axes
        axes_dict = {
            k: (axes[0, i], axes[1, i]) for i, k in enumerate(plot_params_dict)
        }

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

        # Prepare plotting params
        plot_params = plot_params_dict[feature_name]
        y_score_min = plot_params.get("y_score_min", Y_SCORE_MIN)
        y_score_max = plot_params.get("y_score_max", Y_SCORE_MAX)
        y_score_step = plot_params.get("y_score_step", Y_SCORE_STEP)
        x_label = plot_params.get("x_label", feature_name)

        # Loop over the classes to plot every line
        y_min, y_max = None, None
        x_offset = np.array([0, 0.5 / 3, 0.5 / 3 * 2]) + 0.5 / 6 - 0.25
        for i, (class_name, (mean_y, std_y)) in enumerate(ys_classes.items()):

            # Plot horizontal line at 0
            ax1.hlines(
                0,
                -1,
                2,
                colors="k",
                linewidths=1.0,
                alpha=0.5,
            )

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

        population_bars(ax2, x_orig.astype(float), 2)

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


def plot_paper_numeric_feature(plot_params_dict, feature_data):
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
    if len(plot_params_dict) == 1:
        # Assign axes
        axes_dict = {k: (axes[0], axes[1]) for i, k in enumerate(plot_params_dict)}

    else:
        for ax in axes[0, 1:]:
            ax.sharey(axes[0, 0])
            ax.tick_params(labelleft=False)

        # Assign axes
        axes_dict = {
            k: (axes[0, i], axes[1, i]) for i, k in enumerate(plot_params_dict)
        }

    for i_f, feature_name in enumerate(plot_params_dict):
        # Prepare axes
        ax1, ax2 = axes_dict[feature_name]

        # Prepare plotting data
        curve_points = feature_data[feature_name]["curve_points"]
        common_x, ys_classes = curve_points["ebm"]
        x_orig = curve_points["pop"]

        # Prepare plotting params
        plot_params = plot_params_dict[feature_name]
        y_score_min = plot_params.get("y_score_min", Y_SCORE_MIN)
        y_score_max = plot_params.get("y_score_max", Y_SCORE_MAX)
        y_score_step = plot_params.get("y_score_step", Y_SCORE_STEP)
        x_min = plot_params.get("x_min", common_x.min())
        x_max = plot_params.get("x_max", common_x.max())
        x_step = plot_params.get("x_step", (x_max - x_min) / 10)
        x_label = plot_params.get("x_label", feature_name)
        bins = np.arange(x_min, x_max + 1, x_step / 2)

        # Loop over the classes to plot every line
        for class_name, (mean_y, std_y) in ys_classes.items():

            # Plot horizontal line at 0
            ax1.hlines(
                0,
                x_min,
                x_max,
                colors="k",
                linewidths=1.0,
                alpha=0.5,
            )

            # Plot ebm feature
            ax1.plot(
                common_x,
                mean_y,
                ls=":",
                alpha=0.8,
                label=f"{class_name} All splits mean",
            )
            ax1.fill_between(
                common_x,
                mean_y - std_y,
                mean_y + std_y,
                alpha=0.3,
                label=f"{class_name} All splits ±1 std",
            )

        # Plot population
        population_bars(ax2, x_orig, bins)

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

    return fig


# == == == == == == == == == == == == == == == == == == == == == == ==
#
# == == == == == == == == == == == == == == == == == == == == == == ==

# %%
# -- Shared setup --
# In an interactive session, run this cell once per rev. `splits` holds
# every CV split's fitted model + cleaned feature scores in memory, so
# both plot_targeted_features and plot_category_raw below can be called
# (and re-called, as many times as you like while you explore) without
# re-reading anything from disk.
# The dvc experiment (or git rev) to plot, or the workspace without --rev,
# and the training outputs to read (data/train_binary for the binary model).
parser = argparse.ArgumentParser()
parser.add_argument("--rev", default=None)
parser.add_argument("--train_dir", default="data/train")
parser.add_argument("--name", default=None, help="output subfolder")
args, _ = parser.parse_known_args()  # known only: also runs in a notebook
rev, train_dir = args.rev, args.train_dir
name = args.name or rev or "ternary_workspace"

params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
params_plot = load_params(params_path)

rev_data = load_rev_data(rev, train_dir)

with dvc.api.open("data/raw/CONCEPT.parquet", rev=rev, mode="rb") as f:
    concept = pl.read_parquet(f)

with dvc.api.open("params.yaml", rev=rev, mode="rb") as f:
    train_params = yaml.safe_load(f)
    n_repeats = train_params["train_params"]["n_repeats"]
    n_folds = train_params["train_params"]["n_folds"]

save_dir = Path(f"data/analysis/paper/{name}/")
save_dir.mkdir(parents=True, exist_ok=True)

# Load splits
# splits is a list with one item per repeat*fold
# each item is 2-tuple:
#   1st item is the model pipeline object
#   2nd item is the featre_score_clean dataframe
splits = load_all_splits(rev, n_repeats, n_folds, concept, train_dir=train_dir)

# == == == == == == == == == == == == == == == == == == == == == == ==
#
# == == == == == == == == == == == == == == == == == == == == == == ==

# %% AGE
# == AGE ==============================================================
# -- Define feature_name and parameters for plotting ------------------
savename = "Fig_Age"

plot_params_dict = {
    "Age at index (days)": {
        "conv_factor": 1 / 365,
        "x_label": "Age at index date (years)",
        "x_max": 100,
        "x_min": 20,
        "x_step": 5,
        "y_score_max": 1.0,
        "y_score_min": -1.0,
        "y_score_step": 0.2,
    }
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
fig = plot_paper_numeric_feature(plot_params_dict, feature_data)
# fig.tight_layout()
fig.savefig(save_dir / f"{savename}.png", dpi=300)
plt.show()
plt.close(fig)

# %% Gender
# == Gender binary contributions ===========================

# -- Define savename and parameters for plotting ------------------
savename = "Fig_Male"

plot_params_dict = {
    "Male": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "Male",
        "y_score_max": 0.3,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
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
plt.show()
plt.close(fig)

# %% AFP
# == AFP ==============================================================

params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
params_plot = load_params(params_path)


# -- Define feature_name and parameters for plotting ------------------
savename = "Fig_AFP"

plot_params_dict = {
    "median Alpha-1-fetoprotein.tumor marker [Mass/volume] in Serum or Plasma": {
        "conv_factor": 1,
        "x_label": "AFP (µg/L)",
        "x_max": 40,
        "x_min": 0,
        "x_step": 4,
        "num_points": 10000,
        "y_score_max": 0.3,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
    }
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
fig = plot_paper_numeric_feature(plot_params_dict, feature_data)
# fig.tight_layout()
fig.savefig(save_dir / f"{savename}.png", dpi=300)
plt.show()
plt.close(fig)


# %% Platelets
# == Platelets ==============================================================

params_path = Path("./scripts/Analysis/Plot_ebm_features_params.yaml")
params_plot = load_params(params_path)


# -- Define feature_name and parameters for plotting ------------------
savename = "Fig_platelets"

plot_params_dict = {
    "median Platelets [#/volume] in Blood by Automated count": {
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
fig = plot_paper_numeric_feature(plot_params_dict, feature_data)
# fig.tight_layout()
fig.savefig(save_dir / f"{savename}.png", dpi=300)
plt.show()
plt.close(fig)


# %% Alb, PS, bilirubin
# == Albumin, prothrombin time and bilirubin ==========================

# -- Define feature_name and parameters for plotting ------------------
savename = "Fig_albumin_PT_bilirubin"

plot_params_dict = {
    "median Albumin [Mass/volume] in Serum or Plasma": {
        "conv_factor": 1,
        "x_label": "Albumin (g/L)",
        "x_max": 60,
        "x_min": 0,
        "x_step": 10,
        "num_points": 1000,
    },
    "median Prothrombin time (PT)": {
        "conv_factor": 1,
        "x_label": "PT (s)",
        "x_max": 40,
        "x_min": 5,
        "x_step": 5,
        "num_points": 1000,
    },
    "median Bilirubin.total [Moles/volume] in Serum or Plasma": {
        "conv_factor": 1,  # stored in µmol/L
        "x_label": "Total Bilirubin (µmol/L)",
        "x_max": 100,
        "x_min": 0,
        "x_step": 20,
        "num_points": 1000,
        "y_score_max": 0.2,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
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
fig = plot_paper_numeric_feature(plot_params_dict, feature_data)
# fig.tight_layout()
fig.savefig(save_dir / f"{savename}.png", dpi=300)
plt.show()
plt.close(fig)

# %% AST and ALT
# == AST and ALT ======================================================

# -- Define feature_name and parameters for plotting ------------------
savename = "Fig_AST_ALT"

plot_params_dict = {
    "median Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma": {
        "conv_factor": 1 / 0.0167,
        "x_label": "AST (IU/L)",
        "x_max": 150,
        "x_min": 0,
        "x_step": 20,
        "num_points": 1000,
    },
    "median Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma": {
        "conv_factor": 1 / 0.0167,
        "x_label": "ALT (IU/L)",
        "x_max": 100,
        "x_min": 0,
        "x_step": 20,
        "num_points": 1000,
        "y_score_max": 0.2,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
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
fig = plot_paper_numeric_feature(plot_params_dict, feature_data)
# fig.tight_layout()
fig.savefig(save_dir / f"{savename}.png", dpi=300)
plt.show()
plt.close(fig)


# %% K70, K74 and K76
# == K70, K74 and K76 binary contributions ===========================

# -- Define feature_name and parameters for plotting ------------------
savename = "Fig_K70_K74_K76"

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
        "y_score_max": 0.6,
        "y_score_min": -0.6,
        "y_score_step": 0.1,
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
plt.show()
plt.close(fig)

# %% K71, K73 and K75
# == K71, K73 and K75 binary contributions ===========================

# -- Define feature_name and parameters for plotting ------------------
savename = "Fig_K71_K73_K75"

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
        "y_score_max": 0.6,
        "y_score_min": -0.4,
        "y_score_step": 0.1,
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
plt.show()
plt.close(fig)

# %% I10-I15, I30-I52
# == I10-I15, I30-I52 binary contributions ===========================

# -- Define savename and parameters for plotting ------------------
savename = "Fig_Cardiac_conditions"

plot_params_dict = {
    "chronic I10-I15 Hypertensive diseases": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "I10-I15\nHypertensive diseases",
    },
    "chronic I30-I52 Other forms of heart disease": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "I30-I52\nOther forms of heart disease",
        "y_score_max": 0.3,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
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
plt.show()
plt.close(fig)


# %% E10-E14, E70-E90
# == E10-E14, E70-E90 binary contributions ===========================

# -- Define savename and parameters for plotting ------------------
savename = "Fig_Endocryne_Metabolic_conditions"

plot_params_dict = {
    "chronic E00-E07 Disorders of thyroid gland": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "E00-E07\nDisorders of thyroid gland",
    },
    "chronic E10-E14 Diabetes mellitus": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "E10-E14\nDiabetes mellitus",
    },
    "chronic E70-E90 Metabolic disorders": {
        "type": "binary",
        "conv_factor": 1,
        "num_points": 2,
        "title": "",
        "x_label": "E70-E90\nMetabolic disorders",
        "y_score_max": 0.2,
        "y_score_min": -0.3,
        "y_score_step": 0.1,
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
plt.show()
plt.close(fig)

# %%
