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
from tqdm import tqdm

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())


# -- Data loading --
def load_rev_data(rev):
    """
    Get data from an experiment
    """

    with dvc.api.open("data/train/y.parquet", rev=rev, mode="rb") as f:
        y = pd.read_parquet(f)
    with dvc.api.open("data/train/X.parquet", rev=rev, mode="rb") as f:
        X = pd.read_parquet(f)
    with dvc.api.open("data/history/outcome.parquet", rev=rev, mode="rb") as f:
        outcome = pd.read_parquet(f)
        outcome = outcome.rename({"outcome": "y_true"}, axis=1).set_index("person_id")

    return {"y": y, "X": X, "outcome": outcome}


def load_cv_results(rev, n_exp):
    """
    Get cv_results from a specific repetition
    """
    with dvc.api.open(
        f"data/train/models/cv_results_{n_exp}.pkl", rev=rev, mode="rb"
    ) as f:
        cv_results = joblib.load(f)

    return cv_results


# In-memory cache of loaded splits, keyed by rev. Module-level so it
# survives across cells/calls in an interactive (IPython) session --
# loading every CV split's model is the expensive step (DVC + joblib), so
# once it's done for a rev there's no reason to repeat it just because
# you're now exploring a different category or a different set of features.
_SPLITS_CACHE = {}


def load_all_splits(rev, n_repeats, n_folds, concept, force_reload=False):
    """
    Load every CV split's fitted model and cleaned feature scores for a
    rev, and cache the result in memory.

    Returns a list of (model_split, feature_scores_clean) tuples, one per
    split, ready to hand to plot_targeted_features / plot_category_raw --
    call this once per rev, then call either driver as many times as you
    like without touching disk again.

    Pass force_reload=True to bypass the cache (e.g. if the underlying
    data changed mid-session and you want a fresh read).
    """
    if rev in _SPLITS_CACHE and not force_reload:
        return _SPLITS_CACHE[rev]

    splits = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)

        for i_split in tqdm(
            np.arange(n_repeats * n_folds), desc=f"Loading splits ({rev})"
        ):
            cv_results = load_cv_results(rev, i_split)
            model_split = cv_results["estimator"]
            feature_scores_clean = clean_feature_names(
                get_feature_scores(model_split), concept
            )
            splits.append((model_split, feature_scores_clean))

    _SPLITS_CACHE[rev] = splits
    return splits


# -- Feature naming / lookup --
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
            # Identify and rename non chronic conditions
            .when(
                (
                    ~pl.col("preprocessor").str.contains("chronic")
                    & pl.col("preprocessor").str.contains("condition")
                )
            )
            .then(
                "non-chronic "
                + pl.col("original_feature").str.split("_").list.last()
                + " "
                + pl.col("original_feature")
                .str.split("_")
                .list.last()
                .str.replace_many(icd10_dict)
            )
            # Identify and rename chronic conditions
            .when((pl.col("preprocessor").str.contains("chronic")))
            .then(
                "chronic "
                + pl.col("original_feature").str.split("_").list.last()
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
            .when((pl.col("preprocessor").str.contains("chronic")))
            .then(pl.lit("chronic condition"))
            # Identify non chronic conditions
            .when(
                (
                    ~pl.col("preprocessor").str.contains("chronic")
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


def resolve_feature_row(feature_scores_clean, start_str):
    """
    Resolve a start_str (e.g. "median bilirubin") to exactly one feature
    row, plus its (stat, name) split. Handles the special-cased 'age'
    lookup, since age has no "stat" prefix.

    Used by the targeted plotting path, where each start_str must name
    exactly one feature.
    """
    if "age" in start_str.lower():
        row = feature_scores_clean.filter(pl.col("feature") == "Age at index (days)")
        if len(row) == 0:
            raise ValueError("No 'Age at index (days)' feature found.")
        return row, "", "age"

    row = find_feature(start_str, feature_scores_clean)

    # Try to ge the stat in fron of measurement
    if " " in start_str:
        stat, name = start_str.split(" ", maxsplit=1)
    else:
        stat = ""
        name = start_str

    return row, stat, name


def get_features_in_group(feature_scores_clean, group_value, group_col="category"):
    """
    Return every feature row belonging to a given group (by default, the
    cleaned "category" column, e.g. "measurement stats", "chronic
    condition"; pass group_col="preprocessor" for a finer-grained split).

    Used by the raw/exploratory plotting path, where we want *all*
    features in a group rather than one named feature.
    """
    matches = feature_scores_clean.filter(pl.col(group_col) == group_value)
    if len(matches) == 0:
        available = sorted(feature_scores_clean[group_col].unique().to_list())
        raise ValueError(
            f"No features found where {group_col}='{group_value}'. "
            f"Available values: {available}"
        )
    return matches.iter_rows(named=True)


# -- Feature curve extraction --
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


def resolve_feature_indices(feature_info, pipeline):
    """
    Given a feature_info dict (a row from feature_scores_clean, with at
    least "original_feature" and "preprocessor" keys) and a fitted sklearn
    pipeline, resolves the feature's index in the full pipeline output and
    in its specific scaler.
    """
    feature_name = feature_info["original_feature"]
    preprocessor_name = feature_info["preprocessor"]
    full_feature_name = f"{preprocessor_name}__{feature_name}"

    feature_idx = _resolve_pipeline_feature_index(full_feature_name, pipeline)

    scaler = pipeline["preprocessor"][preprocessor_name]["scaler"]
    feature_idx_scaler = _resolve_scaler_feature_index(
        feature_name, scaler, preprocessor_name
    )

    return feature_idx, feature_idx_scaler, scaler


def extract_curve(model_split, feature_info):
    """
    Pull one feature's raw EBM score curve out of one fitted model split
    (untransformed, unfiltered). Shared by both the targeted
    (config-driven) and raw/exploratory plotting paths.
    """
    feature_idx, feature_idx_scaler, scaler = resolve_feature_indices(
        feature_info, model_split
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)

        global_explanation = model_split[-1].explain_global()
        X_feature_transformed = global_explanation.data(key=feature_idx)["names"][:-1]
        y_feature = global_explanation.data(key=feature_idx)["scores"]
        X_feature = inverse_transform_single_feature(
            X_feature_transformed, scaler, feature_idx_scaler
        )

    return X_feature, y_feature


# -- Targeted-plot config --
def load_params(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_measurement_params(category, name, meas_config):
    """
    Look up the display/windowing config for one feature, scoped by
    category. Raises immediately with a clear message if either the
    category or the feature name isn't registered, instead of failing
    later on a missing key deep inside plotting code.
    """
    if category not in meas_config:
        raise KeyError(
            f"No config for category '{category}'. "
            f"Known categories: {sorted(meas_config)}"
        )
    if name not in meas_config[category]:
        raise KeyError(
            f"No config for '{name}' in category '{category}'. "
            f"Known names: {sorted(meas_config[category])}"
        )
    return meas_config[category][name]


def window_feature_curve(X_feature, y_feature, params):
    """
    Convert a feature curve to display units and clip it to the configured
    [min, max] window. Only used on the targeted (config-driven) path --
    raw/exploratory plots keep features exactly as they come out of the model.
    """
    X_feature = X_feature * params.get("conv_factor", 1)
    if params.get(min, False):
        X_feature = X_feature[X_feature <= params["min"]]
        y_feature = y_feature[X_feature <= params["min"]]
    if params.get(max, False):
        X_feature = X_feature[X_feature >= params["max"]]
        y_feature = y_feature[X_feature >= params["max"]]
    return X_feature, y_feature


# -- Cross-split aggregation --
def aggregate_curves(xp, yp, num_points):
    """
    Interpolate a list of (X_feature, y_feature) curves from different CV
    splits onto a shared x-grid and return the per-class mean/std.

    Handles both binary EBMs (y_feature is 1D) and multiclass EBMs
    (y_feature is 2D, one column per class) via an explicit ndim check.
    """
    class_names = {0: "Controls", 1: "HCC", 2: "Death"}

    common_x = np.linspace(
        np.concatenate(xp).min(), np.concatenate(xp).max(), num_points
    )

    ys_classes = {}
    is_multiclass = yp[0].ndim == 2
    if is_multiclass:
        n_classes = yp[0].shape[1]
        for class_idx in range(n_classes):
            ys_interp = np.array(
                [
                    np.interp(common_x, x_i, y_i[:, class_idx])
                    for x_i, y_i in zip(xp, yp)
                ]
            )
            ys_classes[class_names[class_idx]] = (
                ys_interp.mean(axis=0),
                ys_interp.std(axis=0),
            )
    else:
        ys_interp = np.array(
            [np.interp(common_x, x_i, y_i) for x_i, y_i in zip(xp, yp)]
        )
        ys_classes["HCC"] = (ys_interp.mean(axis=0), ys_interp.std(axis=0))

    return common_x, ys_classes


# -- Plotting --
def nice_limits(vmin, vmax):
    mag = 10 ** math.floor(math.log10(vmax - vmin))
    return math.floor(vmin / mag) * mag, math.ceil(vmax / mag) * mag


def round_up_one_unit(x):
    mag = 10 ** math.floor(math.log10(abs(x)))
    return math.ceil(x / mag) * mag


def plot_split_summary(
    common_x,
    ys_classes,
    x_orig,
    title,
    xlabel,
    params=None,
    y_ebm_lims=None,
    y_density_lims=None,
):
    """
    Build the two-panel (score function + population histogram) summary
    figure for one feature, aggregated across CV splits.

    If `params` is given (min/max/step from config), bins and axis limits
    are locked to it -- this is the targeted-plot behaviour. If `params`
    is None, bins (Freedman-Diaconis) and axis limits are derived straight
    from the data instead -- this is the raw/exploratory behaviour, where
    nothing should be pre-imposed.
    """
    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    fig.suptitle(title)

    y_min, y_max = None, None
    for class_name, (mean_y, std_y) in ys_classes.items():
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
        curve_min = (mean_y - std_y).min()
        curve_max = (mean_y + std_y).max()
        y_min = curve_min if y_min is None else min(y_min, curve_min)
        y_max = curve_max if y_max is None else max(y_max, curve_max)

    if params is not None:
        x_min = params.get("min", common_x.min())
        x_max = params.get("max", common_x.max())
        x_step = params.get("step", (x_max - x_min) / 10)

        bins = np.arange(x_min, x_max + 1, x_step / 2)
    else:
        bins = "doane"

    hist, _, _ = ax2.hist(x_orig, bins=bins, density=False)

    ax1.set_ylabel("Score")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=3, frameon=False)

    if y_ebm_lims is None:
        ax1.set_ylim(*nice_limits(y_min, y_max))
    else:
        ax1.set_ylim(y_ebm_lims)

    ax2.set_ylabel("Population")
    ax2.set_xlabel(xlabel)

    if y_density_lims is None:
        ax2.set_ylim(0, round_up_one_unit(hist.max()))
    else:
        ax2.set_ylim(y_density_lims)

    if params is not None:
        for ax in (ax1, ax2):
            ax.set_xticks(np.arange(0, x_max + 1, x_step))
            ax.set_xlim(x_min, x_max)
            ax.grid(True)
    else:
        for ax in (ax1, ax2):
            ax.set_xlim(common_x.min(), common_x.max())
            ax.grid(True)

    fig.tight_layout()
    return fig


# -- Drivers --
def plot_targeted_features(
    splits,
    rev,
    start_strs,
    meas_config,
    rev_data,
    save_dir=None,
    y_ebm_lims=None,
    y_density_lims=None,
):
    """
    Plot the score function for each start_str, aggregated across all CV
    splits, windowed and labelled according to meas_config.

    `splits` is the output of load_all_splits(rev, ...) -- pass it in
    rather than loading here, so repeated calls (e.g. after tweaking
    start_strs or meas_config) don't re-read every model from disk.
    """
    curves = {start_str: {"xp": [], "yp": []} for start_str in start_strs}
    feature_infos = {}

    for model_split, feature_scores_clean in tqdm(splits, desc="Extracting features"):
        for start_str in start_strs:
            row_df, stat, name = resolve_feature_row(feature_scores_clean, start_str)
            feature_info = row_df.row(0, named=True)
            params = get_measurement_params(feature_info["category"], name, meas_config)

            X_feature, y_feature = extract_curve(model_split, feature_info)
            X_feature, y_feature = window_feature_curve(X_feature, y_feature, params)

            curves[start_str]["xp"].append(X_feature)
            curves[start_str]["yp"].append(y_feature)
            feature_infos[start_str] = (feature_info, stat, name)

    for start_str in tqdm(start_strs, desc="Plotting targeted features"):
        xp, yp = curves[start_str]["xp"], curves[start_str]["yp"]
        feature_info, stat, name = feature_infos[start_str]
        params = get_measurement_params(feature_info["category"], name, meas_config)

        num_points = params.get("num_points", 1000)
        common_x, ys_classes = aggregate_curves(xp, yp, num_points)

        x_orig = rev_data["X"][
            feature_info["original_feature"]
        ].to_numpy() * params.get("conv_factor", 1)
        title = f"{stat} {params.get('title', feature_info['feature'])}\n{rev}"
        xlabel = params.get("xlabel", feature_info["feature"])

        fig = plot_split_summary(
            common_x,
            ys_classes,
            x_orig,
            title,
            xlabel,
            params,
            y_ebm_lims=y_ebm_lims,
            y_density_lims=y_density_lims,
        )
        if save_dir:
            fig.savefig(save_dir / f"{start_str.replace(' ', '_')}.png", dpi=300)
        plt.show()
        plt.close(fig)


def plot_category_raw(
    splits,
    group_value,
    rev,
    rev_data,
    save_dir=None,
    group_col="category",
    num_points=1000,
    y_ebm_lims=None,
    y_density_lims=None,
):
    """
    Plot every feature belonging to `group_value` (matched on `group_col`,
    default "category"), aggregated across CV splits, with no imposed
    min/max/step and no config required -- for a first look at everything
    in a group, to decide what's worth a targeted, windowed plot afterwards.
    Saved with a "_raw" suffix so these never collide with targeted plots.

    `splits` is the output of load_all_splits(rev, ...) -- pass it in
    rather than loading here, so exploring several categories in the same
    session only reads the models from disk once.
    """
    curves = {}
    feature_infos = {}

    for model_split, feature_scores_clean in tqdm(splits, desc="Extracting features"):
        for feature_info in get_features_in_group(
            feature_scores_clean, group_value, group_col
        ):
            # preprocessor + original_feature is unique even when two
            # features share the same cleaned display name
            feature_id = (
                f"{feature_info['preprocessor']}__{feature_info['original_feature']}"
            )

            X_feature, y_feature = extract_curve(model_split, feature_info)

            curves.setdefault(feature_id, {"xp": [], "yp": []})
            curves[feature_id]["xp"].append(X_feature)
            curves[feature_id]["yp"].append(y_feature)
            feature_infos[feature_id] = feature_info

    for feature_id, split_curves in tqdm(
        curves.items(), desc=f"Plotting '{group_value}' (raw)"
    ):
        feature_info = feature_infos[feature_id]
        xp, yp = split_curves["xp"], split_curves["yp"]

        common_x, ys_classes = aggregate_curves(xp, yp, num_points)

        x_orig = rev_data["X"][feature_info["original_feature"]].to_numpy()
        title = f"{feature_info['feature']}\n{rev} (raw)"

        fig = plot_split_summary(
            common_x,
            ys_classes,
            x_orig,
            title,
            feature_info["feature"],
            params=None,
            y_ebm_lims=y_ebm_lims,
            y_density_lims=y_density_lims,
        )
        if save_dir:
            fig.savefig(save_dir / f"{feature_id}_raw.png", dpi=300)
        plt.show()
        plt.close(fig)


# %%
# -- Shared setup --
# In an interactive session, run this cell once per rev. `splits` holds
# every CV split's fitted model + cleaned feature scores in memory, so
# both plot_targeted_features and plot_category_raw below can be called
# (and re-called, as many times as you like while you explore) without
# re-reading anything from disk.
rev = "ternary_365-1095_main-features"

params_path = Path("./scripts/Analysis/Plot_ebm_features_v2_params.yaml")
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


# # %%
# # -- Raw exploration: every feature in a category, no windowing --
# # Use this first to see everything in a category before deciding which
# # features deserve an entry in config/meas_params.yaml. Cheap to re-run
# # for a different category -- splits are already in memory.

# plot_category_raw(
#     splits,
#     "measurement stats",
#     rev,
#     rev_data,
#     save_dir,
#     y_ebm_lims=(-0.04, 0.04),
# )
# plot_category_raw(
#     splits,
#     "measurement slope",
#     rev,
#     rev_data,
#     save_dir,
#     y_ebm_lims=(-0.04, 0.04),
# )


# # %%
# # -- Targeted plotting: specific features, windowed per config --
# MEASUREMENT_NAMES = [
#     "bilirubin",
#     # "platelets",
#     # "platelet mean",
#     # "alanine",
#     # "albumin",
#     # "alpha-1",
#     # "aspartate",
#     # "prothrombin",
# ]
# STAT_NAMES = ["median"]

# start_strs = [
#     f"{stat} {measurement}" for measurement in MEASUREMENT_NAMES for stat in STAT_NAMES
# ]

# plot_targeted_features(splits, rev, start_strs, params_plot, rev_data, save_dir)

# plot_targeted_features(
#     splits,
#     rev,
#     ["median alpha-1"],
#     params_plot,
#     rev_data,
#     save_dir=None,
#     y_ebm_lims=(-0.3, 0.3),
# )

# plot_targeted_features(
#     splits,
#     rev,
#     ["proc_ICD10PCS_BW40"],
#     params_plot,
#     rev_data,
#     save_dir=None,
#     y_ebm_lims=(-0.3, 0.3),
# )


# plot_targeted_features(
#     splits,
#     rev,
#     ["slope Cholesterol in VLDL"],
#     params_plot,
#     rev_data,
#     save_dir=None,
#     y_ebm_lims=(-0.05, 0.05),
# )

# plot_targeted_features(
#     splits,
#     rev,
#     ["K74"],
#     params_plot,
#     rev_data,
#     save_dir=None,
#     # y_ebm_lims=(-0.03, 0.03),
# )


# %%
# Manual plotting for paper
start_str = "K74"

params_path = Path("./scripts/Analysis/Plot_ebm_features_v2_params.yaml")
params_plot = load_params(params_path)

curves = {"xp": [], "yp": []}

# Manual extraction
for model_split, feature_scores_clean in tqdm(splits, desc="Extracting features"):

    row_df, stat, name = resolve_feature_row(feature_scores_clean, start_str)
    feature_info = row_df.row(0, named=True)
    params = get_measurement_params(feature_info["category"], name, params_plot)

    X_feature, y_feature = extract_curve(model_split, feature_info)
    X_feature, y_feature = window_feature_curve(X_feature, y_feature, params)

    curves["xp"].append(X_feature)
    curves["yp"].append(y_feature)

# %%
feature_idx, feature_idx_scaler, scaler = resolve_feature_indices(
    feature_info, model_split
)
global_explanation = model_split[-1].explain_global()
X_feature_transformed = global_explanation.data(key=feature_idx)["names"][:-1]
y_feature = global_explanation.data(key=feature_idx)["scores"]
X_feature = inverse_transform_single_feature(
    X_feature_transformed, scaler, feature_idx_scaler
)
