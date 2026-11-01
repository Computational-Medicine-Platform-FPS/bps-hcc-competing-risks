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
def load_rev_data(rev, train_dir="data/train"):
    """
    Get data from an experiment (rev None: the workspace), its training
    outputs in train_dir
    """

    with dvc.api.open(f"{train_dir}/y.parquet", rev=rev, mode="rb") as f:
        y = pd.read_parquet(f)
    with dvc.api.open(f"{train_dir}/X.parquet", rev=rev, mode="rb") as f:
        X = pd.read_parquet(f)
    with dvc.api.open("data/history/outcome.parquet", rev=rev, mode="rb") as f:
        outcome = pd.read_parquet(f)
        outcome = outcome.rename({"outcome": "y_true"}, axis=1).set_index("person_id")

    return {"y": y, "X": X, "outcome": outcome}


def load_cv_results(rev, n_exp, train_dir="data/train"):
    """
    Get cv_results from a specific repetition
    """
    with dvc.api.open(
        f"{train_dir}/models/cv_results_{n_exp}.pkl", rev=rev, mode="rb"
    ) as f:
        cv_results = joblib.load(f)

    return cv_results


# In-memory cache of loaded splits, keyed by rev. Module-level so it
# survives across cells/calls in an interactive (IPython) session --
# loading every CV split's model is the expensive step (DVC + joblib), so
# once it's done for a rev there's no reason to repeat it just because
# you're now exploring a different category or a different set of features.
_SPLITS_CACHE = {}


def load_all_splits(
    rev, n_repeats, n_folds, concept, force_reload=False, train_dir="data/train"
):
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
    if (rev, train_dir) in _SPLITS_CACHE and not force_reload:
        return _SPLITS_CACHE[(rev, train_dir)]

    splits = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)

        for i_split in tqdm(
            np.arange(n_repeats * n_folds), desc=f"Loading splits ({rev})"
        ):
            cv_results = load_cv_results(rev, i_split, train_dir)
            model_split = cv_results["estimator"]
            feature_scores_clean = clean_feature_names(
                get_feature_scores(model_split), concept
            )
            splits.append((model_split, feature_scores_clean))

    _SPLITS_CACHE[(rev, train_dir)] = splits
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


def when_chain(cases: list[tuple[pl.Expr, pl.Expr]], otherwise: pl.Expr) -> pl.Expr:
    """Build a chained ``pl.when/.then`` expression from a list of cases.

    Parameters
    ----------
    cases : list of (pl.Expr, pl.Expr)
        Ordered list of (condition, value) pairs. The first condition that
        evaluates True determines the result, matching standard
        if/elif/elif... semantics.
    otherwise : pl.Expr
        Value to use when none of the conditions match.

    Returns
    -------
    pl.Expr
        A single expression equivalent to the full when/then/otherwise chain.
    """
    expr = pl.when(cases[0][0]).then(cases[0][1])
    for cond, val in cases[1:]:
        expr = expr.when(cond).then(val)
    return expr.otherwise(otherwise)


def split_name_parts(name_expr: pl.Expr) -> pl.Expr:
    """Split a single ``preprocessor__feature`` string into a struct.

    Parameters
    ----------
    name_expr : pl.Expr
        Expression yielding a string of the form ``"preprocessor__feature"``.

    Returns
    -------
    pl.Expr
        Struct expression with fields ``preprocessor`` and ``original_feature``.
    """
    return pl.struct(
        name_expr.str.split_exact("__", 1)
        .struct.field("field_0")
        .alias("preprocessor"),
        name_expr.str.split_exact("__", 1)
        .struct.field("field_1")
        .alias("original_feature"),
    )


def feature_category_exprs(
    preprocessor: pl.Expr, original_feature: pl.Expr, concept: pl.DataFrame
) -> pl.Expr:
    """Derive human-readable ``feature`` and ``category`` labels.

    Parameters
    ----------
    preprocessor : pl.Expr
        Expression yielding the preprocessor name (e.g. ``"count_num_chronic..."``).
    original_feature : pl.Expr
        Expression yielding the raw feature name (e.g. ``"chronic_K76"``).
    concept : pl.DataFrame
        OMOP CONCEPT table.

    Returns
    -------
    pl.Expr
        Struct expression with fields ``preprocessor``, ``original_feature``,
        ``feature``, and ``category``.
    """

    # -- Prepare transformation dicts for features --
    gender_dict = {8532: "Female", 8507: "Male"}

    measurement_dict = dict(
        concept.filter(pl.col("domain_id") == "Measurement")
        .select(pl.col("concept_id").cast(pl.String), "concept_name")
        .unique()
        .iter_rows()
    )

    icd10_dict = dict(
        concept.filter(
            (pl.col("domain_id") == "Condition")
            & (pl.col("vocabulary_id").str.contains("ICD10"))
            & (
                (pl.col("concept_class_id").str.contains("ICD10 SubChapter"))
                | (pl.col("concept_class_id").str.contains("ICD10 Hierarchy"))
            )
        )
        .select(["concept_code", "concept_name"])
        .iter_rows()
    )

    # Create a shortcut for splitting the last
    last = original_feature.str.split("_").list.last()

    # Named conditions, reused across both the feature and category chains
    is_sociodemo_cat = preprocessor.str.contains("sociodemo_cat")
    is_gender = preprocessor.str.contains("gender")
    is_age = preprocessor.str.contains("age")
    is_measurement_slope = preprocessor.str.contains("measurement_slope")
    is_measurement_stats = (
        preprocessor.str.contains("measurement") & ~is_measurement_slope
    )
    is_chronic = preprocessor.str.contains("chronic")
    is_non_chronic_condition = ~is_chronic & preprocessor.str.contains("condition")
    is_drug = preprocessor.str.contains("drug")
    is_procedure = preprocessor.str.contains("procedure")
    is_visit = preprocessor.str.contains("visit")

    feature_expr = when_chain(
        [
            (is_sociodemo_cat, last.replace(gender_dict)),
            (is_gender, last),
            (is_age, pl.lit("Age at index (days)")),
            (
                is_measurement_slope,
                original_feature.str.replace_many(measurement_dict).str.replace(
                    "_", " "
                ),
            ),
            (
                is_measurement_stats,
                original_feature.str.replace(r"^(\d+)_(\w+)$", "${2}_${1}")
                .str.replace_many(measurement_dict)
                .str.replace("_", " "),
            ),
            (
                is_non_chronic_condition,
                "non-chronic " + last + " " + last.replace(icd10_dict),
            ),
            (is_chronic, "chronic " + last + " " + last.replace(icd10_dict)),
        ],
        otherwise=original_feature,
    )

    category_expr = when_chain(
        [
            (is_sociodemo_cat, pl.lit("sociodemo")),
            (is_gender, pl.lit("sociodemo")),
            (is_age, pl.lit("sociodemo")),
            (is_measurement_slope, pl.lit("measurement slope")),
            (is_measurement_stats, pl.lit("measurement stats")),
            (is_chronic, pl.lit("chronic condition")),
            (is_non_chronic_condition, pl.lit("non-chronic condition")),
            (is_drug, pl.lit("drug")),
            (is_procedure, pl.lit("procedure")),
            (is_visit, pl.lit("visits")),
        ],
        otherwise=pl.lit(None),
    )

    return pl.struct(
        preprocessor.alias("preprocessor"),
        original_feature.alias("original_feature"),
        feature_expr.alias("feature"),
        category_expr.alias("category"),
    )


def clean_feature_names(feature_scores, concept):
    """
    Provides the feature dataframes with cleaner names and organization.

    Rows in ``names_long`` may contain multiple "&"-joined names (e.g.
    "prep__feat1 & prep__feat2"). Each name is split, labeled independently
    via feature_category_exprs, then rejoined with " & ". `preprocessor` and
    `category` might be deduplicated on rejoin since they are usually identical
    across parts of the same row; `original_feature` and `feature` are not
    deduplicated since they always differ.
    """

    # Clean the features info for output
    feature_scores_clean = (
        feature_scores.with_columns(
            pl.col("names_long")
            .str.split("&")
            .list.eval(pl.element().str.strip_chars())
            .alias("names_split")
        )
        .with_columns(
            pl.col("names_split")
            .list.eval(
                feature_category_exprs(
                    split_name_parts(pl.element()).struct.field("preprocessor"),
                    split_name_parts(pl.element()).struct.field("original_feature"),
                    concept,
                )
            )
            .alias("parts_processed")
        )
        .with_columns(
            pl.col("parts_processed")
            .list.eval(pl.element().struct.field("preprocessor"))
            .list.unique(maintain_order=True)
            .list.join(" & ")
            .alias("preprocessor"),
            pl.col("parts_processed")
            .list.eval(pl.element().struct.field("original_feature"))
            .list.join(" & ")
            .alias("original_feature"),
            pl.col("parts_processed")
            .list.eval(pl.element().struct.field("feature"))
            .list.join(" & ")
            .alias("feature"),
            pl.col("parts_processed")
            .list.eval(pl.element().struct.field("category"))
            .list.unique(maintain_order=True)
            .list.join(" & ")
            .alias("category"),
        )
        .select(
            "names_long",
            "preprocessor",
            "original_feature",
            "feature",
            "category",
            "score",
        )
        .sort("score", descending=True)
    )
    return feature_scores_clean


def find_feature(start_str, feature_scores_clean, exact=True):
    """
    Look up a single feature row from the cleaned feature scores by partial name match.

    If exact is True, looks for exactly start_str among the cleaned features names

    Else, tries to find a feature that contains start_str, raising ValueError if the
    match is absent or ambiguous.
    """
    target = start_str.lower()
    candidates = feature_scores_clean.with_columns(
        pl.col("feature").str.to_lowercase().alias("feature_lower")
    )
    if exact is True:
        matches = candidates.filter(pl.col("feature_lower") == target)
    else:
        matches = candidates.filter(
            pl.col("feature_lower").str.contains(target, literal=True)
        )

    return matches.drop("feature_lower")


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

    scaler = None
    feature_idx_scaler = None
    if "scaler" in pipeline["preprocessor"][preprocessor_name].named_steps:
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

    "scores" key stores the values for the ebm scores. It is a numpy array with
    1 column per class and one row per bin.

    "names" key stores the bin edges. It will always have one more entry than
    the number of bins.
    """
    feature_idx, feature_idx_scaler, scaler = resolve_feature_indices(
        feature_info, model_split
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)

        global_explanation = model_split[-1].explain_global()
        X_feature_transformed = global_explanation.data(key=feature_idx)["names"]
        y_feature = global_explanation.data(key=feature_idx)["scores"]
        if scaler:
            X_feature = inverse_transform_single_feature(
                X_feature_transformed, scaler, feature_idx_scaler
            )
        else:
            X_feature = np.array(X_feature_transformed)

    return X_feature, y_feature


# -- Targeted-plot config --
def load_params(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_feature_params(category, name, params):
    """
    Look up the display/windowing config for one feature, scoped by
    category. Raises immediately with a clear message if either the
    category or the feature name isn't registered, instead of failing
    later on a missing key deep inside plotting code.
    """
    if category not in params:
        raise KeyError(
            f"No config for category '{category}'. "
            f"Known categories: {sorted(params)}"
        )
    if name not in params[category]:
        raise KeyError(
            f"No config for '{name}' in category '{category}'. "
            f"Known names: {sorted(params[category])}"
        )
    return params[category][name]


def window_feature_curve(X_feature, y_feature, params):
    """
    Convert a feature curve to display units and clip it to the configured
    [min, max] window. Only used on the targeted (config-driven) path --
    raw/exploratory plots keep features exactly as they come out of the model.
    """
    X_feature = X_feature * float(params.get("conv_factor", 1))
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
    # TODO: This has to come from params.yaml
    class_names = {0: "Event-free", 1: "HCC", 2: "Death or transplant without HCC"}

    # xp are the bin_edges not the centers
    # Here we compute the centers of the bins so they have the same
    # dimensions that yp

    xp_centers = [(x_i[:-1] + x_i[1:]) / 2 for x_i in xp]
    common_x = np.linspace(
        np.concatenate(xp_centers).min(), np.concatenate(xp_centers).max(), num_points
    )

    ys_classes = {}
    is_multiclass = yp[0].ndim == 2
    if is_multiclass:
        n_classes = yp[0].shape[1]
        for class_idx in range(n_classes):
            ys_interp = np.array(
                [
                    np.interp(common_x, x_centers, y_i[:, class_idx])
                    for x_centers, y_i in zip(xp_centers, yp)
                ]
            )
            ys_classes[class_names[class_idx]] = (
                ys_interp.mean(axis=0),
                ys_interp.std(axis=0),
            )
    else:
        ys_interp = np.array(
            [
                np.interp(common_x, x_centers, y_i)
                for x_centers, y_i in zip(xp_centers, yp)
            ]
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


def plot_numeric_feature(
    x_plot,
    ys_classes,
    x_orig,
    xlabel,
    params=None,
    y_ebm_lims=None,
    y_density_lims=None,
):
    """
    Build the two-panel (score function + population histogram) summary
    figure for one feature, aggregated across CV splits for a numeric feature.

    If `params` is given (min/max/step from config), bins and axis limits
    are locked to it -- this is the targeted-plot behaviour. If `params`
    is None, bins (Freedman-Diaconis) and axis limits are derived straight
    from the data instead -- this is the raw/exploratory behaviour, where
    nothing should be pre-imposed.
    """
    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    y_min, y_max = None, None
    for class_name, (mean_y, std_y) in ys_classes.items():
        ax1.plot(
            x_plot, mean_y, ls=":", alpha=0.8, label=f"{class_name} All splits mean"
        )
        ax1.fill_between(
            x_plot,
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
        x_min = params.get("min", x_plot.min())
        x_max = params.get("max", x_plot.max())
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
            ax.set_xlim(x_plot.min(), x_plot.max())
            ax.grid(True)

    fig.tight_layout()
    return fig


def plot_binary_feature(
    x_plot,
    ys_classes,
    x_orig,
    xlabel,
    params=None,
    y_ebm_lims=None,
    y_density_lims=None,
):
    """
    Build the two-panel (score function + population histogram) summary
    figure for one feature, aggregated across CV splits for a binary feature.

    If `params` is given (min/max/step from config), bins and axis limits
    are locked to it -- this is the targeted-plot behaviour. If `params`
    is None, bins (Freedman-Diaconis) and axis limits are derived straight
    from the data instead -- this is the raw/exploratory behaviour, where
    nothing should be pre-imposed.
    """
    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # The plotting rationale assume the first binary point is rounded
    # to 0.25 and the second to 0.75
    x_plot[x_plot == x_plot[0]] = 0.25
    x_plot[x_plot == x_plot[1]] = 0.75

    y_min, y_max = None, None
    if len(ys_classes) == 3:
        bar_width = 0.5 / 3 * 0.95
        x_offset = np.array([0, 0.5 / 3, 0.5 / 3 * 2]) + 0.5 / 6 - 0.25
    else:
        bar_width = 0.4
        x_offset = np.array([0, 0, 0]) + 0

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
            width=bar_width,
            align="center",
            alpha=0.7,
            label=f"{class_name} All splits mean",
        )
        # Save for nicer limits later
        curve_min = (mean_y - std_y).min()
        curve_max = (mean_y + std_y).max()
        y_min = curve_min if y_min is None else min(y_min, curve_min)
        y_max = curve_max if y_max is None else max(y_max, curve_max)

    hist, _, _ = ax2.hist(x_orig.astype(float), bins=2, color="gray", density=False)

    ax1.set_ylabel("Score")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.3), ncol=3, frameon=False)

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

    ax2.set_xlim(-0.05, 1.05)
    x_ticks = np.concatenate([[x_plot[0] + x_offset], [x_plot[1] + x_offset]], axis=1)[
        0
    ]
    x_ticklabels = [0 if t == 0.25 else 1 if t == 0.75 else "" for t in x_ticks]
    ax2.set_xticks(x_ticks)
    ax2.set_xticklabels(x_ticklabels)
    ax2.grid(True)

    fig.tight_layout()
    return fig


# -- Drivers --
def plot_targeted_features(
    splits,
    rev,
    start_strs,
    plot_params,
    rev_data,
    save_dir=None,
    y_ebm_lims=None,
    y_density_lims=None,
):
    """
    Plot the score function for each start_str, aggregated across all CV
    splits, windowed and labelled according to plot_params.

    `splits` is the output of load_all_splits(rev, ...) -- pass it in
    rather than loading here, so repeated calls (e.g. after tweaking
    start_strs or plot_params) don't re-read every model from disk.
    """
    curves = {start_str: {"xp": [], "yp": []} for start_str in start_strs}
    feature_infos = {}

    for model_split, feature_scores_clean in tqdm(splits, desc="Extracting features"):
        for start_str in start_strs:
            row_df = find_feature(start_str, feature_scores_clean, exact=True)
            feature_info = row_df.row(0, named=True)
            params = get_feature_params(
                feature_info["category"], start_str, plot_params
            )

            X_feature, y_feature = extract_curve(model_split, feature_info)
            X_feature, y_feature = window_feature_curve(X_feature, y_feature, params)

            curves[start_str]["xp"].append(X_feature)
            curves[start_str]["yp"].append(y_feature)
            feature_infos[start_str] = (feature_info, start_str)

    for start_str in tqdm(start_strs, desc="Plotting targeted features"):
        xp, yp = curves[start_str]["xp"], curves[start_str]["yp"]
        feature_info, name = feature_infos[start_str]
        params = get_feature_params(feature_info["category"], name, plot_params)

        num_points = params.get("num_points", 1000)
        x_plot, ys_classes = aggregate_curves(xp, yp, num_points)

        x_orig = rev_data["X"][feature_info["original_feature"]].to_numpy() * float(
            params.get("conv_factor", 1)
        )
        title = f"{params.get('title', feature_info['feature'])}\n{rev}"
        xlabel = params.get("xlabel", feature_info["feature"])

        if params.get("type", "numeric") == "numeric":
            fig = plot_numeric_feature(
                x_plot,
                ys_classes,
                x_orig,
                xlabel,
                params,
                y_ebm_lims=y_ebm_lims,
                y_density_lims=y_density_lims,
            )

        elif params.get("type", None) == "binary":
            fig = plot_binary_feature(
                x_plot,
                ys_classes,
                x_orig,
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

        x_plot, ys_classes = aggregate_curves(xp, yp, num_points)

        x_orig = rev_data["X"][feature_info["original_feature"]].to_numpy()
        xlabel = f"{feature_info['feature']}\n{rev} (raw)"

        if num_points == 2:
            fig = plot_binary_feature(
                x_plot,
                ys_classes,
                x_orig,
                xlabel,
                params=None,
                y_ebm_lims=y_ebm_lims,
                y_density_lims=y_density_lims,
            )

        else:
            fig = plot_numeric_feature(
                x_plot,
                ys_classes,
                x_orig,
                xlabel,
                params=None,
                y_ebm_lims=y_ebm_lims,
                y_density_lims=y_density_lims,
            )

        if save_dir:
            fig.savefig(save_dir / f"{feature_id}_raw.png", dpi=300)

        plt.show()
        plt.close(fig)


# %%
