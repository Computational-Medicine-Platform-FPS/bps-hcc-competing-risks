# %%
import math
import os

import dvc.api
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from dotenv import find_dotenv
from interpret.glassbox import ExplainableBoostingClassifier

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())


# -- Function definitions --
def load_rev_data(rev):
    """
    Get data from an experiment
    """

    with dvc.api.open("data/train/cv_results.pkl", rev=rev, mode="rb") as f:
        cv_results = joblib.load(f)
    with dvc.api.open("data/train/y.parquet", rev=rev, mode="rb") as f:
        y = pd.read_parquet(f)
    with dvc.api.open("data/train/X.parquet", rev=rev, mode="rb") as f:
        X = pd.read_parquet(f)
    with dvc.api.open("data/history/outcome.parquet", rev=rev, mode="rb") as f:
        outcome = pd.read_parquet(f)
        outcome = outcome.rename({"outcome": "y_true"}, axis=1).set_index("person_id")

    return {"cv_results": cv_results, "y": y, "X": X, "outcome": outcome}


def get_split_data(rev_data, idx_split):
    """
    Get the data from a specific split
    """

    # Unpack
    cv_results = rev_data["cv_results"]
    X = rev_data["X"]
    y = rev_data["y"]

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


def replace_all_features(text, names_dict):
    result = text
    for old, new in names_dict.items():
        result = result.replace(old, new)
    return result


def get_feature_scores(model_split):
    """
    Get a dataframe with the scores from a model split
    """

    # Retrieve feature info
    model = model_split[-1]
    scores = model.explain_global().data()["scores"]
    names = model.explain_global().data()["names"]

    # Create the dict to switch between the feature_nnnn and the actual name
    feature_names = model_split[1].get_feature_names_out()
    names_dict = dict(zip(names[: len(feature_names)], feature_names))

    # Create dataframe with long names
    feature_scores = (
        pl.DataFrame({"names": names, "score": scores})
        .with_columns(
            pl.col("names")
            .map_elements(
                lambda x: replace_all_features(x, names_dict),
                return_dtype=pl.String,
            )
            .alias("names_long")
        )
        .sort("score", descending=True)
    )
    return feature_scores


def clean_feature_names(feature_scores, concept):
    """
    Provides the feature dataframes with cleaner names and organization
    """

    # -- Prepare transformation dicts for features --

    # Prepare a dict to transform gender
    gender_dict = {8532: "Female", 8507: "Male"}

    # Prepare a dict to transform measurements
    measurement_dict = dict(
        concept.filter(pl.col("domain_id") == "Measurement")
        .select(pl.col("concept_id").cast(pl.String), "concept_name")
        .unique()
        .iter_rows()
    )

    # Prepare a dict to transform icd10 codes
    icd10_dict = dict(
        concept.filter(
            (pl.col("domain_id") == "Condition")
            & (pl.col("vocabulary_id").str.contains("ICD10"))
        )
        .with_columns(
            pl.col("concept_code").str.slice(0, 3).cast(pl.String).alias("ICD10_group")
        )
        .group_by("ICD10_group")
        .agg(pl.col("concept_name").sort_by("concept_code").first())
        .select(["ICD10_group", "concept_name"])
        .iter_rows()
    )

    # Clean the features info for output
    feature_scores_clean = (
        feature_scores.with_columns(
            pl.col("names_long")
            .str.split_exact("__", 1)
            .struct.field("field_0")
            .alias("preprocessor"),
            pl.col("names_long")
            .str.split_exact("__", 1)
            .struct.field("field_1")
            .alias("original_feature"),
            pl.lit(None).alias("feature"),
            pl.lit(None).alias("category"),
        )
        # This first with_columns deals with the feature column, leaving it with a nice name
        .with_columns(
            # Identify and rename sociodemo_cat features
            pl.when(pl.col("preprocessor").str.contains("sociodemo_cat"))
            .then(
                pl.col("original_feature")
                .str.split("_")
                .list.last()
                .replace(gender_dict)
            )
            # Identify and rename gender features
            .when(pl.col("preprocessor").str.contains("gender"))
            .then(pl.col("original_feature").str.split("_").list.last())
            # Identify and rename age at index
            .when(
                pl.col("preprocessor").str.contains("age")
                & ~pl.col("original_feature").str.contains("&")
            )
            .then(pl.lit("Age at index (days)"))
            # Identify and rename slope measurements
            .when(pl.col("preprocessor").str.contains("measurement_slope"))
            .then(
                pl.col("original_feature")
                .str.replace_many(measurement_dict)
                .str.replace("_", " ")
            )
            # Identify and rename other measurements stats
            .when(
                pl.col("preprocessor").str.contains("measurement")
                & ~pl.col("preprocessor").str.contains("measurement_slope")
            )
            # This somehow flips the original order number_str to str_number
            .then(
                pl.col("original_feature")
                .str.replace(r"^(\d+)_(\w+)$", "${2}_${1}")
                .str.replace_many(measurement_dict)
                .str.replace("_", " ")
            )
            # Identify and rename conditions
            .when(
                (
                    pl.col("preprocessor").str.contains("chronic_bps")
                    | pl.col("preprocessor").str.contains("condition")
                )
            )
            .then(
                pl.col("original_feature").str.split("_").list.last()
                + " "
                + pl.col("original_feature")
                .str.split("_")
                .list.last()
                .str.replace_many(icd10_dict)
            )
            # Wrap up
            .otherwise(pl.col("feature"))
            .alias("feature"),
        )
        .with_columns(pl.coalesce("feature", "original_feature").alias("feature"))
        # This second with_columns deals with the category column, so we can sort by the origin of the data
        .with_columns(
            # Identify sociodemo_cat features
            pl.when(pl.col("preprocessor").str.contains("sociodemo_cat"))
            .then(pl.lit("sociodemo"))
            # Identify gender features
            .when(pl.col("preprocessor").str.contains("gender"))
            .then(pl.lit("sociodemo"))
            # Identify age at index
            .when(pl.col("preprocessor").str.contains("age"))
            .then(pl.lit("sociodemo"))
            # Identify slope measurements
            .when(pl.col("preprocessor").str.contains("measurement_slope"))
            .then(pl.lit("measurement slope"))
            # Identify other measurements stats
            .when(
                pl.col("preprocessor").str.contains("measurement")
                & ~pl.col("preprocessor").str.contains("measurement_slope")
            )
            .then(pl.lit("measurement stats"))
            # Identify chronic conditions
            .when((pl.col("preprocessor").str.contains("chronic_bps")))
            .then(pl.lit("chronic condition"))
            # Identify non chronic conditions
            .when(
                (
                    ~pl.col("preprocessor").str.contains("chronic_bps")
                    & pl.col("preprocessor").str.contains("condition")
                )
            )
            .then(pl.lit("non-chronic condition"))
            # Identify drugs
            .when((pl.col("preprocessor").str.contains("drug")))
            .then(pl.lit("drug"))
            # Identify procedures
            .when((pl.col("preprocessor").str.contains("procedure")))
            .then(pl.lit("procedure"))
            # Identify visits
            .when((pl.col("preprocessor").str.contains("visit")))
            .then(pl.lit("visits"))
            # Wrap up
            .otherwise(pl.col("category"))
            .alias("category"),
        )
        # Now we just select the final columns and move on
        .select(
            "names_long",
            "preprocessor",
            "original_feature",
            "feature",
            "category",
            "score",
        )
        .sort(["feature", "score"], descending=[True, True])
    )

    return feature_scores_clean


def find_feature(start_str, feature_scores_clean):
    """
    Look up a single feature row from the cleaned feature scores by partial name match.
    Raises ValueError if the match is absent or ambiguous.
    """
    matches = feature_scores_clean.filter(
        pl.col("feature").str.to_lowercase().str.contains(start_str.lower())
    )

    if len(matches) == 0:
        raise ValueError(f"No features found containing '{start_str}'.")

    if len(matches) > 1:
        found = matches["feature"].to_list()
        raise ValueError(
            f"Multiple features matched '{start_str}': {found}. Be more specific."
        )

    return matches


def _resolve_pipeline_feature_index(full_feature_name: str, pipeline) -> int:
    """Returns the index of a feature in the full preprocessor output."""
    all_feature_names = pipeline["preprocessor"].get_feature_names_out()
    matches = np.where(all_feature_names == full_feature_name)[0]
    if len(matches) == 0:
        raise ValueError(
            f"Feature '{full_feature_name}' not found in pipeline output. "
            "Check that the pipeline is fitted and the feature name is correct."
        )
    return int(matches[0])


def _resolve_scaler_feature_index(
    feature_name: str, scaler, preprocessor_name: str
) -> int:
    """Returns the index of a feature within a specific scaler."""
    matches = np.where(scaler.feature_names_in_ == feature_name)[0]
    if len(matches) == 0:
        raise ValueError(
            f"Feature '{feature_name}' not found in scaler '{preprocessor_name}'. "
            f"Available features: {scaler.feature_names_in_.tolist()}"
        )
    return int(matches[0])


def inverse_transform_single_feature(
    X_feature_transformed: np.ndarray,
    scaler,
    feature_idx_scaler: int,
) -> np.ndarray:
    """Inverse-transforms a single feature by building a zeroed-out fake matrix."""
    n_values = len(X_feature_transformed)
    n_scaler_features = len(scaler.feature_names_in_)

    fake_matrix = np.zeros((n_values, n_scaler_features))
    fake_matrix[:, feature_idx_scaler] = X_feature_transformed

    inv_matrix = scaler.inverse_transform(fake_matrix)
    return inv_matrix[:, feature_idx_scaler]


def resolve_feature_indices(
    feature_row,
    pipeline,
) -> np.ndarray:
    """
    Given a single-row feature DataFrame and a fitted sklearn pipeline,
    resolves the feature's index in the full pipeline output and in its
    specific scaler, then inverse-transforms the feature values.

    Returns the inverse-transformed feature array.
    """
    feature_name = feature_row["original_feature"].item()
    preprocessor_name = feature_row["preprocessor"].item()
    full_feature_name = f"{preprocessor_name}__{feature_name}"

    feature_idx = _resolve_pipeline_feature_index(full_feature_name, pipeline)

    scaler = pipeline["preprocessor"][preprocessor_name]["scaler"]
    feature_idx_scaler = _resolve_scaler_feature_index(
        feature_name, scaler, preprocessor_name
    )

    return feature_idx, feature_idx_scaler, scaler


def plot_feature_function(x_score, y_score, feature_name, bins="fd"):
    """
    Plot the feature function
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))

    fig.suptitle(feature_name)

    # Plot score function
    ax1.plot(x_score, y_score, ls="-", marker=".")
    ax1.set_ylabel("Score")
    ax1.set_title(f"Score Function")
    ax1.grid(True)

    ax2.hist(x_score, bins=bins, density=True)
    ax2.set_ylabel("Counts")
    # ax2.set_title(f"Distribution")
    ax2.grid(True)

    ymin, ymax = nice_limits(min(y_score), max(y_score))
    ax1.set_ylim(ymin, ymax)

    plt.tight_layout()

    return fig


def adapt_to_feature(fig, start_str):

    if "alpha" in start_str.lower():
        max = 100
        step = 5
        fig.get_axes()[0].set_xticks(np.arange(0, max, step))
        fig.get_axes()[1].set_xticks(np.arange(0, max, step))
    elif "platelets" in start_str.lower():
        max = 650
        step = 40
        fig.get_axes()[0].set_xticks(np.arange(0, max, step))
        fig.get_axes()[1].set_xticks(np.arange(0, max, step))
    elif "age" in start_str.lower():
        max = 3650 * 10
        step = 3650
        fig.get_axes()[0].set_xticks(np.arange(0, max, step))
        fig.get_axes()[0].set_xticklabels(
            np.arange(0, max / step * 10, step / step * 10)
        )
        fig.get_axes()[1].set_xticks(np.arange(0, max, step))
        fig.get_axes()[1].set_xticklabels(
            np.arange(0, max / step * 10, step / step * 10)
        )

        fig.suptitle("Age at index (years)")

    # Add the rev to the suptitle
    supt = fig._suptitle.get_text()
    fig.suptitle(f"{supt}\n{rev_dict[rev]}")

    return fig


def nice_limits(vmin, vmax):
    mag = 10 ** math.floor(math.log10(vmax - vmin))
    return math.floor(vmin / mag) * mag, math.ceil(vmax / mag) * mag


# =====================================================================
# -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- --
# =====================================================================

# %%
# -- params --
rev_dict = {
    "brood-lure": [1, 1095],
    "enate-hunt": [30, 1095],
    "amber-many": [180, 1095],
    "uveal-snug": [365, 1095],
    "gulfy-slob": [365, 1095],
}


# %%
# -- Single split ------------------------------------
# Rev and feature starter string
rev = "gulfy-slob"
start_str = "median platelets"
# Define split number
idx_split = 0

# -- Load Data --
# We need the concept table
with dvc.api.open("data/raw/CONCEPT.parquet", rev=rev, mode="rb") as f:
    concept = pl.read_parquet(f)

# Use All Cross Validation data
rev_data = load_rev_data(rev)

# %%
# data_dict = get_split_data(rev_data, idx_split)
model_split = rev_data["cv_results"]["estimator"][idx_split]


# -- Get the features scores --
feature_scores = get_feature_scores(model_split)
feature_scores_clean = clean_feature_names(feature_scores, concept)


# -- Retrieve feature data --
# Retrieve indexes
if "age" in start_str.lower():
    feature_row = feature_scores_clean.filter(
        pl.col("feature") == "Age at index (days)"
    )
else:
    feature_row = find_feature(start_str, feature_scores_clean)
feature_idx, feature_idx_scaler, scaler = resolve_feature_indices(
    feature_row, model_split
)
feature_name = feature_row["feature"].item()

# -- Retrieve data --
# Use the EBM (last step) to access the global explanation if needed
global_explanation = model_split[-1].explain_global()
X_feature_transformed = global_explanation.data(key=feature_idx)["names"][:-1]
y_feature = global_explanation.data(key=feature_idx)["scores"]

X_feature = inverse_transform_single_feature(
    X_feature_transformed, scaler, feature_idx_scaler
)

# -- Plot --
sns.set_style("whitegrid")

if "alpha" in start_str.lower():
    bins = "doane"
    x_mask = X_feature < 100
    X_feature = X_feature[x_mask]
    y_feature = y_feature[x_mask]
else:
    bins = "fd"

fig = plot_feature_function(X_feature, y_feature, feature_name, bins)

fig = adapt_to_feature(fig)

plt.tight_layout()
plt.show()

# fig.savefig(
#     f"./sandbox/report_2026-03-27/{feature_row['original_feature'].item()}.png",
#     dpi=300,
# )

# %%
# For the three case outcome
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))

fig.suptitle(feature_name)

# Plot score function
ax1.plot(X_feature, y_feature[:, 0], ls="-", marker=".", label="Controls")
ax1.plot(X_feature, y_feature[:, 1], ls="-", marker=".", label="HCC")
ax1.plot(X_feature, y_feature[:, 2], ls="-", marker=".", label="Deaths")
ax1.set_ylabel("Score")
ax1.set_title(f"Score Function")
ax1.grid(True)

ax2.hist(X_feature, bins=bins, density=True)
ax2.set_ylabel("Counts")
# ax2.set_title(f"Distribution")
ax2.grid(True)

fig.legend()
plt.tight_layout()
plt.show()

# %%
# -- Plot all splits and best model --
# Rev and feature starter string
rev = "brood-lure"
start_str = "median albumin"

# -- Load Data --
# We need the concept table
with dvc.api.open("data/raw/CONCEPT.parquet", rev=rev, mode="rb") as f:
    concept = pl.read_parquet(f)

# -- All splits computation --
# All Cross Validation data
rev_data = load_rev_data(rev)
xp, yp = [], []
for i_split in np.arange(len(rev_data["cv_results"]["estimator"])):

    # Get the model
    model_split = rev_data["cv_results"]["estimator"][i_split]

    # Retrieve data
    # Use the EBM (last step) to access the global explanation if needed
    global_explanation = model_split[-1].explain_global()
    X_feature_transformed = global_explanation.data(key=feature_idx)["names"][:-1]
    y_feature = global_explanation.data(key=feature_idx)["scores"]

    X_feature = inverse_transform_single_feature(
        X_feature_transformed, scaler, feature_idx_scaler
    )

    xp.append(X_feature)
    yp.append(y_feature)

# Build common grid from the union of all x points
common_x = np.linspace(np.concatenate(xp).min(), np.concatenate(xp).max(), 500)

# Interpolate each iteration onto the common grid
ys_interp = np.array([np.interp(common_x, x_i, y_i) for x_i, y_i in zip(xp, yp)])

# Aggregate
mean_y = ys_interp.mean(axis=0)
std_y = ys_interp.std(axis=0)

# -- Fit all data --
# Load the model fit to all data
with dvc.api.open("data/train/best_model.pkl", rev=rev, mode="rb") as f:
    best_model = joblib.load(f)

# Retrieve data
# Use the EBM (last step) to access the global explanation if needed
global_explanation = best_model[-1].explain_global()
X_feature_transformed = global_explanation.data(key=feature_idx)["names"][:-1]
y_feature = global_explanation.data(key=feature_idx)["scores"]

X_feature = inverse_transform_single_feature(
    X_feature_transformed, scaler, feature_idx_scaler
)

# Plot
sns.set_style("whitegrid")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
fig.suptitle(f"{feature_name}\n{rev_dict[rev]} All splits vs Fit all")

# Plot all splits
ax1.plot(common_x, mean_y, ls=":", alpha=0.8, label="All splits mean")
ax1.fill_between(
    common_x, mean_y - std_y, mean_y + std_y, alpha=0.3, label="All splits ±1 std"
)

# plot fit_all
ax1.plot(X_feature, y_feature, ls="-", color="k", alpha=0.5, label="Fit to all data")

# Make it nicer
ax1.set_ylabel("Score")
ax1.set_title(f"Score Function")
ax1.grid(True)

# ymin, ymax = nice_limits(min(mean_y - std_y), max(mean_y + std_y))
# ax1.set_ylim(ymin, ymax)

ax1.legend()

# Plot histogram
ax2.hist(np.concatenate(xp), bins="doane", density=True)
ax2.set_ylabel("Counts")
ax2.grid(True)

# %%
# -- Fit to all for several horizons ----------------------------------
# Rev and feature starter string
rev_dict = {
    # "brood-lure": [1, 1095],
    # "enate-hunt": [30, 1095],
    # "amber-many": [180, 1095],
    "uveal-snug": [365, 1095],
    "toned-fids": [365, 2095],
}
start_str = "median albumin"

# We need the concept table
concept_rev = "brood-lure"
with dvc.api.open("data/raw/CONCEPT.parquet", rev=concept_rev, mode="rb") as f:
    concept = pl.read_parquet(f)

# Prepare the plot
sns.set_style("whitegrid")
sns.set_palette("tab10")
fig, ax1 = plt.subplots(1, 1, figsize=(8, 5))

for rev in rev_dict:

    # -- Fit to all computation --
    # Load the model fit to all data
    with dvc.api.open("data/train/best_model.pkl", rev=rev, mode="rb") as f:
        best_model = joblib.load(f)

    # -- Get the features scores --
    feature_scores = get_feature_scores(best_model)
    feature_scores_clean = clean_feature_names(feature_scores, concept)

    # -- Retrieve feature data --
    # Retrieve indexes
    if "age" in start_str.lower():
        feature_row = feature_scores_clean.filter(
            pl.col("feature") == "Age at index (days)"
        )
    else:
        feature_row = find_feature(start_str, feature_scores_clean)
    feature_idx, feature_idx_scaler, scaler = resolve_feature_indices(
        feature_row, best_model
    )
    feature_name = feature_row["feature"].item()

    # # -- Retrieve data --
    # # Use the EBM (last step) to access the global explanation if needed
    # global_explanation = best_model[-1].explain_global()
    # X_feature_transformed = global_explanation.data(key=feature_idx)["names"][:-1]
    # y_feature = global_explanation.data(key=feature_idx)["scores"]

    # X_feature = inverse_transform_single_feature(
    #     X_feature_transformed, scaler, feature_idx_scaler
    # )
    # # -- Plot --
    # # plot fit_all
    # ax1.plot(X_feature, y_feature, ls="-", alpha=0.8, label=f"{rev_dict[rev]} Fit all")

    # -- All splits computation --
    # All Cross Validation data
    rev_data = load_rev_data(rev)
    xp, yp = [], []
    for i_split in np.arange(len(rev_data["cv_results"]["estimator"])):

        # Get the model
        model_split = rev_data["cv_results"]["estimator"][i_split]

        # Retrieve data
        # Use the EBM (last step) to access the global explanation if needed
        global_explanation = model_split[-1].explain_global()
        X_feature_transformed = global_explanation.data(key=feature_idx)["names"][:-1]
        y_feature = global_explanation.data(key=feature_idx)["scores"]

        X_feature = inverse_transform_single_feature(
            X_feature_transformed, scaler, feature_idx_scaler
        )

        xp.append(X_feature)
        yp.append(y_feature)

    # Build common grid from the union of all x points
    common_x = np.linspace(np.concatenate(xp).min(), np.concatenate(xp).max(), 500)

    # Interpolate each iteration onto the common grid
    ys_interp = np.array([np.interp(common_x, x_i, y_i) for x_i, y_i in zip(xp, yp)])

    # Aggregate
    mean_y = ys_interp.mean(axis=0)
    std_y = ys_interp.std(axis=0)

    # -- Plot --
    # Plot all splits
    ax1.plot(common_x, mean_y, ls=":", alpha=0.8, label=f"{rev_dict[rev]} All splits")
    ax1.fill_between(
        common_x,
        mean_y - std_y,
        mean_y + std_y,
        alpha=0.3,
        label=f"{rev_dict[rev]} All splits ±1 std",
    )


# Make plot nicer
ax1.set_ylabel("Score")
ax1.set_title(f"Score Function")
ax1.grid(True)

ymin, ymax = nice_limits(min(mean_y - std_y), max(mean_y + std_y))
ax1.set_ylim(ymin, ymax)
# ax1.set_ylim(-0.1, 0.1)
# ax1.set_xlim(20, 50)

ax1.legend(
    title="[Horizon, History]",
    loc="center",
    bbox_to_anchor=(1.25, 0.9),
    bbox_transform=ax1.transAxes,
    frameon=False,
)

fig.suptitle(f"{feature_name}s")

fig = adapt_to_feature(fig, start_str)

# %%
# To test if our graph is the same as the one they draw
if False:

    from interpret import set_visualize_provider, show
    from interpret.provider import InlineProvider

    set_visualize_provider(InlineProvider())

    rev = "gulfy-slob"
    i_split = 0
    rev_data = load_rev_data(rev)
    model_split = rev_data["cv_results"]["estimator"][i_split]

    global_explanation = model_split[-1].explain_global()
    show(global_explanation)

# %%
