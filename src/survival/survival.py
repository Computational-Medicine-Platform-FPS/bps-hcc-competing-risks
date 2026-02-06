"""
Code to compute scores from the literature in the pipeline.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from lifelines import AalenJohansenFitter, KaplanMeierFitter, NelsonAalenFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import multivariate_logrank_test
from seaborn import set_palette, set_style

set_style("whitegrid")
set_palette("tab10")


def set_segmentation(scores, score_segmentation):
    """
    Add segment group columns to a DataFrame based on score ranges.

    Parameters
    ----------
    scores : pl.DataFrame
        Input DataFrame containing score columns.
    score_segmentation : dict
        Nested dictionary mapping score names to segment definitions.
        Format: {score_name: {segment_name: (low_lim, high_lim), ...}, ...}
        Ranges are half-open intervals [low_lim, high_lim).

    Returns
    -------
    pl.DataFrame
        DataFrame with added columns named '{score}_group' containing
        segment names for each score.
    """

    for score, segments in score_segmentation.items():
        when_then_expr = None

        if score not in scores.columns:
            raise ValueError(f"Score column '{score}' not found in DataFrame")

        for segment_name, (low_lim, high_lim) in segments.items():
            # Define the segment condition
            condition = (float(low_lim) <= pl.col(score)) & (
                pl.col(score) < float(high_lim)
            )

            # Build the when/then chain
            if when_then_expr is None:
                when_then_expr = pl.when(condition).then(pl.lit(segment_name))
            else:
                when_then_expr = when_then_expr.when(condition).then(
                    pl.lit(segment_name)
                )

        # Apply the segmentation for this score
        if when_then_expr is not None:
            scores = scores.with_columns(
                when_then_expr.otherwise(pl.lit(None)).alias(f"{score}_group")
            )

    return scores


def compute_multivariate_log_rank_test(
    data_survival, score, ax, duration_col, max_duration, pos_y="high"
):

    df = data_survival.to_pandas()
    # Perform statistic test by segment
    for time_lim in list(range(max_duration, 12 - 1, -12)):
        results = multivariate_logrank_test(
            df[duration_col],
            df[f"{score}_group"],
            df["outcome"],
            alpha=0.95,
            t_0=time_lim,
        )

        ax.axvline(time_lim, ls="--", color="k", alpha=0.5)
        txt = (
            f"={np.round(results.p_value,3):.3f}"
            if results.p_value >= 0.001
            else "<0.001"
        )
        if pos_y == "high":
            y_pos = ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.9
        elif pos_y == "low":
            y_pos = ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.1
        ax.text(time_lim - 6.5, y_pos, f"p{txt}")

    return ax


def fit_Kaplan_Meier(data_survival, score_segmentation, surv_params):

    duration_col = surv_params["duration_col"]
    max_duration = surv_params["max_duration"]

    score, groups = next(iter(score_segmentation.items()))

    # Set the height of the plot
    if len(groups) == 2:
        height = 6
    elif len(groups) == 3:
        height = 6.7
    else:
        height = 6.4

    fig, ax = plt.subplots(1, 1, figsize=(8, height))

    # Start the fitting and plotting
    fitters_dict = {}
    for group in groups:
        data_group = data_survival.filter(pl.col(f"{score}_group") == group)

        # Make sure there is someone in the group
        assert data_group.shape[0] != 0, f"Group {group} is empty. Check segmentation"

        fitter = KaplanMeierFitter().fit(
            data_group.get_column(duration_col),
            data_group.get_column("outcome"),
            label=group,
        )
        fitter.plot_survival_function(ax=ax)
        fitters_dict[group] = fitter

    # Make the plot nicer
    ax.set_title(f"{score} - Survival function")
    ax.set_xlabel(duration_col.capitalize().replace("_", " "))
    ax.set_xticks(range(0, max_duration + 1, 12))
    ax.set_xlim([0, max_duration + 6])
    ax.set_ylabel("Survival probability")
    ax.set_yticks(np.arange(0.0, 1.1, 0.02))
    ax.set_ylim([0.74, 1.0])

    # Add risk_counts
    add_at_risk_counts(
        *[kmf for _, kmf in fitters_dict.items()],
        ax=ax,
        xticks=range(0, max_duration + 1, 12),
    )
    ax = compute_multivariate_log_rank_test(
        data_survival, score, ax, duration_col, max_duration, pos_y="low"
    )

    plt.tight_layout()

    return fig


def fit_Nelson_Aalen(data_survival, score_segmentation, surv_params):

    duration_col = surv_params["duration_col"]
    max_duration = surv_params["max_duration"]

    score, groups = next(iter(score_segmentation.items()))

    # Set the height of the plot
    if len(groups) == 2:
        height = 6
    elif len(groups) == 3:
        height = 6.7
    else:
        height = 6.4

    fig, ax = plt.subplots(1, 1, figsize=(8, height))

    # Start the fitting and plotting
    fitters_dict = {}
    for group in groups:
        data_group = data_survival.filter(pl.col(f"{score}_group") == group)

        # Make sure there is someone in the group
        assert data_group.shape[0] != 0, f"Group {group} is empty. Check segmentation"

        fitter = NelsonAalenFitter().fit(
            data_group.get_column(duration_col),
            data_group.get_column("outcome"),
            label=group,
        )
        fitter.plot_cumulative_hazard(ax=ax)
        fitters_dict[group] = fitter

    # Make the plot nicer
    ax.set_title(f"{score} - Cumulative hazard")
    ax.set_xlabel(duration_col.capitalize().replace("_", " "))
    ax.set_xticks(range(0, max_duration + 1, 12))
    ax.set_xlim([0, max_duration + 6])
    ax.set_ylabel("Cumulative incidence")
    ax.set_yticks(np.arange(0.0, 0.19, 0.01))
    ax.set_ylim([0.0, 0.18])

    # add risk counts
    add_at_risk_counts(
        *[naf for _, naf in fitters_dict.items()],
        ax=ax,
        xticks=range(0, max_duration + 1, 12),
    )
    # ax = compute_multivariate_log_rank_test(
    #     data_survival, score, ax, max_months, pos_y="high"
    # )

    plt.tight_layout()

    return fig


def fit_Aalen_Johansen(data_survival, score_segmentation, surv_params):

    duration_col = surv_params["duration_col"]
    max_duration = surv_params["max_duration"]

    score, groups = next(iter(score_segmentation.items()))

    # Set the height of the plot
    if len(groups) == 2:
        height = 6
    elif len(groups) == 3:
        height = 6.7
    else:
        height = 6.4

    fig, ax = plt.subplots(1, 1, figsize=(8, height))

    # Start the fitting and plotting
    fitters_dict = {}
    for group in groups:
        data_group = data_survival.filter(pl.col(f"{score}_group") == group)

        # Make sure there is someone in the group
        assert data_group.shape[0] != 0, f"Group {group} is empty. Check segmentation"

        fitter = AalenJohansenFitter(calculate_variance=True).fit(
            data_group.get_column(duration_col),
            data_group.get_column("event"),
            event_of_interest=1,
            label=group,
        )
        fitter.plot_cumulative_density(ax=ax)
        fitters_dict[group] = fitter

    # Make the plot nicer
    ax.set_title(f"{score} - Competing risks cumulative incidence function")
    ax.set_xlabel(duration_col.capitalize().replace("_", " "))
    ax.set_xticks(range(0, max_duration + 1, 12))
    ax.set_xlim([0, max_duration + 6])
    ax.set_ylabel("Cumulative density")
    ax.set_yticks(np.arange(0.0, 0.19, 0.01))
    ax.set_ylim([0.0, 0.18])

    # add risk_counts
    add_at_risk_counts(
        *[naf for _, naf in fitters_dict.items()],
        ax=ax,
        xticks=range(0, max_duration + 1, 12),
    )

    plt.tight_layout()

    return fig
