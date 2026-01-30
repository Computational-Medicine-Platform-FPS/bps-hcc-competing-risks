"""
Code to compute scores from the literature in the pipeline.
"""

# %%
import argparse
import os
import pathlib
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from lifelines import AalenJohansenFitter, KaplanMeierFitter, NelsonAalenFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import multivariate_logrank_test
from seaborn import set_palette, set_style

set_style("whitegrid")
set_palette("tab10")

from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params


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


def process_survival_data(data_survival):
    # Select the subset of data
    return (
        data_survival.with_columns(
            (pl.col("end_date") - pl.col("index_date"))
            .dt.total_days()
            .alias("time_to_end_date")
        )
        .with_columns(
            (pl.col("time_to_end_date") / 30).alias("time_to_end_date (months)")
        )
        .filter(pl.col("time_to_end_date (months)") > 0)
        .sort("person_id", "index_date")
        .group_by(
            ["person_id"],
            maintain_order=True,
        )
        .first()
    )


def compute_multivariate_log_rank_test(
    data_survival, score, ax, max_months, pos_y="high"
):

    df = data_survival.to_pandas()
    # Perform statistic test by segment
    for time_lim in list(range(max_months, 12 - 1, -12)):
        results = multivariate_logrank_test(
            df["time_to_end_date (months)"],
            df[f"{score}_group"],
            df["event"],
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


def fit_Kaplan_Meier(data_survival, score_segmentation, max_months):

    score, groups = next(iter(score_segmentation.items()))

    # Set the height of the plot
    if len(groups) == 2:
        height = 6
    elif len(groups) == 3:
        height = 6.7
    fig, ax = plt.subplots(1, 1, figsize=(8, height))

    # Start the fitting and plotting
    fitters_dict = {}
    for group in groups:
        data_group = data_survival.filter(pl.col(f"{score}_group") == group)
        fitter = KaplanMeierFitter().fit(
            data_group.get_column("time_to_end_date (months)"),
            data_group.get_column("outcome"),
            label=group,
        )
        fitter.plot_survival_function(ax=ax)
        fitters_dict[group] = fitter

    # Make the plot nicer
    ax.set_title(f"{score} - Survival function")
    ax.set_xlabel("Months since first measurement")
    ax.set_xticks(range(0, max_months + 1, 12))
    ax.set_xlim([0, max_months + 6])
    ax.set_ylabel("Survival probability")
    ax.set_yticks(np.arange(0.0, 1.1, 0.02))
    ax.set_ylim([0.74, 1.0])

    # Add risk_counts
    add_at_risk_counts(
        *[kmf for _, kmf in fitters_dict.items()],
        ax=ax,
        xticks=range(0, max_months + 1, 12),
    )
    ax = compute_multivariate_log_rank_test(
        data_survival, score, ax, max_months, pos_y="low"
    )

    plt.tight_layout()

    return fig


def fit_Nelson_Aalen(data_survival, score_segmentation, max_months):

    score, groups = next(iter(score_segmentation.items()))

    # Set the height of the plot
    if len(groups) == 2:
        height = 6
    elif len(groups) == 3:
        height = 6.7
    fig, ax = plt.subplots(1, 1, figsize=(8, height))

    # Start the fitting and plotting
    fitters_dict = {}
    for group in groups:
        data_group = data_survival.filter(pl.col(f"{score}_group") == group)
        fitter = NelsonAalenFitter().fit(
            data_group.get_column("time_to_end_date (months)"),
            data_group.get_column("outcome"),
            label=group,
        )
        fitter.plot_cumulative_hazard(ax=ax)
        fitters_dict[group] = fitter

    # Make the plot nicer
    ax.set_title(f"{score} - Cumulative hazard")
    ax.set_xlabel("Months since first measurement")
    ax.set_xticks(range(0, max_months + 1, 12))
    ax.set_xlim([0, max_months + 6])
    ax.set_ylabel("Cumulative incidence")
    ax.set_yticks(np.arange(0.0, 0.19, 0.01))
    ax.set_ylim([0.0, 0.18])

    # add risk counts
    add_at_risk_counts(
        *[naf for _, naf in fitters_dict.items()],
        ax=ax,
        xticks=range(0, max_months + 1, 12),
    )
    # ax = compute_multivariate_log_rank_test(
    #     data_survival, score, ax, max_months, pos_y="high"
    # )

    plt.tight_layout()

    return fig


def fit_Aalen_Johansen(data_survival, score_segmentation, max_months):

    score, groups = next(iter(score_segmentation.items()))

    # Set the height of the plot
    if len(groups) == 2:
        height = 6
    elif len(groups) == 3:
        height = 6.7
    fig, ax = plt.subplots(1, 1, figsize=(8, height))

    # Start the fitting and plotting
    fitters_dict = {}
    for group in groups:
        data_group = data_survival.filter(pl.col(f"{score}_group") == group)
        fitter = AalenJohansenFitter(calculate_variance=True).fit(
            data_group.get_column("time_to_end_date (months)"),
            data_group.get_column("event"),
            event_of_interest=1,
            label=group,
        )
        fitter.plot_cumulative_density(ax=ax)
        fitters_dict[group] = fitter

    # Make the plot nicer
    ax.set_title(f"{score} - Competing risks cumulative incidence function")
    ax.set_xlabel("Months since first measurement")
    ax.set_xticks(range(0, max_months + 1, 12))
    ax.set_xlim([0, max_months + 6])
    ax.set_ylabel("Cumulative density")
    ax.set_yticks(np.arange(0.0, 0.19, 0.01))
    ax.set_ylim([0.0, 0.18])

    # add risk_counts
    add_at_risk_counts(
        *[naf for _, naf in fitters_dict.items()],
        ax=ax,
        xticks=range(0, max_months + 1, 12),
    )

    plt.tight_layout()

    return fig


# %%
def main(
    params_file: str = "./params.yaml",
    params_segment_file: str = "./params_segmentation.yaml",
):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    segmentation_params = read_params(params_segment_file)
    gen_params = params["general_params"]
    surv_params = params["survival_analysis_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "scores_restricted/"
    output_dir = repo_data_folder / "survival_analysis/"
    os.makedirs(output_dir, exist_ok=True)

    # %%
    print("Params used:", flush=True)
    for pname, pvalue in surv_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in segmentation_params.items():
        print_params(pname, pvalue)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # %%
    # -- load relevant tables -----------------------------------------
    for set_score in segmentation_params["score_segmentation"]:
        print(f"Loading {set_score} data", flush=True)
        score_df = pl.read_parquet(input_dir / f"restricted_{set_score}.parquet")

        # %%
        print(" Setting segmentation... ", flush=True)
        segmentation = segmentation_params["score_segmentation"]
        score_segmentation = {
            key: value for key, value in segmentation.items() if key == set_score
        }
        data_survival = set_segmentation(score_df, score_segmentation)

        data_survival = process_survival_data(data_survival)

        # %%
        print(" Fitting the estimators... ", flush=True)

        print("  Kaplan Meier... ", flush=True, end="")
        fig = fit_Kaplan_Meier(
            data_survival, score_segmentation, surv_params["max_months"]
        )
        fig.savefig(output_dir / f"Kaplan_Meier_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Kaplan_Meier_{set_score}.pdf", dpi=300)
        print("Done!")

        print("  Nelson Aalen... ", flush=True, end="")
        fig = fit_Nelson_Aalen(
            data_survival, score_segmentation, surv_params["max_months"]
        )
        fig.savefig(output_dir / f"Nelson_Aalen_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Nelson_Aalen_{set_score}.pdf", dpi=300)
        print("Done!")

        print("  Aalen Johansen... ", flush=True)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "once", message=".*Tied event times were detected.*"
            )
            fig = fit_Aalen_Johansen(
                data_survival, score_segmentation, surv_params["max_months"]
            )
        fig.savefig(output_dir / f"Aalen_Johansen_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Aalen_Johansen_{set_score}.pdf", dpi=300)
        print("Done!")

    # %%
    # -- Restore original stdout and close file -----------------------
    print("Done!", flush=True)
    sys.stdout = original_stdout
    tee.close()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Performs survial analysis")
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    parser.add_argument(
        "--parameters_file_segmentation",
        type=str,
        help="Score segmentation parameters file",
        default="./params_segmentation.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file, args.parameters_file_segmentation)

    # %%
