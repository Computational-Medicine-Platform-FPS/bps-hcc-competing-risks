import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.utils import resample
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
)
from sksurv.util import Surv
from tqdm import tqdm


def bootstrap_time_dependent_auc(
    time, event, scores, time_points, n_bootstrap=1000, random_state=42
):
    """
    Calculate time-dependent AUROC with bootstrap confidence intervals

    Parameters:
    -----------
    time : array-like
        Observed times
    event : array-like
        Event indicators (True/False or 1/0)
    scores : array-like
        Risk scores from your equation
    time_points : array-like
        Time horizons to evaluate AUROC
    n_bootstrap : int
        Number of bootstrap iterations
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    results : dict
        Dictionary with 'time_points', 'auc_observed', 'auc_mean',
        'ci_lower', 'ci_upper', 'auc_bootstrap' (full bootstrap samples)
    """

    np.random.seed(random_state)

    # Create survival structure
    y = Surv.from_arrays(event=event, time=time)
    n_samples = len(y)

    # Calculate observed AUC on full dataset
    auc_observed, mean_auc_observed = cumulative_dynamic_auc(
        survival_train=y, survival_test=y, estimate=scores, times=time_points
    )

    # Bootstrap
    auc_bootstrap = []

    for i in tqdm(range(n_bootstrap), desc=" Performing bootstrapping..."):

        # Resample with replacement
        idx = resample(
            np.arange(n_samples), replace=True, random_state=random_state + i
        )

        y_boot = y[idx]
        scores_boot = scores[idx]

        # Use a try in case a bootstrap does not have enough events or controls
        try:
            auc_boot, _ = cumulative_dynamic_auc(
                survival_train=y_boot,
                survival_test=y_boot,
                estimate=scores_boot,
                times=time_points,
            )
            auc_bootstrap.append(auc_boot)
        except Exception as e:
            continue

    auc_bootstrap = np.array(auc_bootstrap)

    # Calculate statistics
    auc_mean = np.mean(auc_bootstrap, axis=0)
    ci_lower = np.percentile(auc_bootstrap, 2.5, axis=0)
    ci_upper = np.percentile(auc_bootstrap, 97.5, axis=0)

    results = {
        "time_points": time_points,
        "auc_observed": auc_observed,
        "auc_mean": auc_mean,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "auc_bootstrap": auc_bootstrap,
        "mean_auc_observed": mean_auc_observed,
    }

    return results


def bootstrap_concordance_index_ipcw(
    time, event, scores, tau, n_bootstrap=1000, random_state=42
):
    """
    Calculate c-index with bootstrap confidence intervals

    Parameters:
    -----------
    time : array-like
        Observed times
    event : array-like
        Event indicators (True/False or 1/0)
    scores : array-like
        Risk scores from your equation
    tau : int
        Truncation time.
    n_bootstrap : int
        Number of bootstrap iterations
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    results : dict
        Dictionary with 'time_points', 'auc_observed', 'auc_mean',
        'ci_lower', 'ci_upper', 'auc_bootstrap' (full bootstrap samples)
    """

    np.random.seed(random_state)

    # Create survival structure
    y = Surv.from_arrays(event=event, time=time)
    n_samples = len(y)

    # Compute c-index on full population
    results = concordance_index_ipcw(
        survival_train=y, survival_test=y, estimate=scores, tau=tau
    )
    cindex_observed = results[0]

    # Bootstrap
    cindex_bootstrap = []

    for i in tqdm(range(n_bootstrap), desc=" Performing bootstrapping..."):

        # Resample with replacement
        idx = resample(
            np.arange(n_samples), replace=True, random_state=random_state + i
        )

        y_boot = y[idx]
        scores_boot = scores[idx]

        # Use a try in case a bootstrap does not have enough events or controls
        try:
            results = concordance_index_ipcw(
                survival_train=y_boot,
                survival_test=y_boot,
                estimate=scores_boot,
                tau=tau,
            )

            cindex_bootstrap.append(results[0])

        except Exception as e:
            continue

    cindex_bootstrap = np.array(cindex_bootstrap)

    # Calculate statistics
    cindex_mean = np.mean(cindex_bootstrap, axis=0)
    ci_lower = np.percentile(cindex_bootstrap, 2.5, axis=0)
    ci_upper = np.percentile(cindex_bootstrap, 97.5, axis=0)

    results = {
        "tau": tau,
        "cindex_observed": cindex_observed,
        "cindex_mean": cindex_mean,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "cindex_bootstrap": cindex_bootstrap,
    }

    return results


def bootstrap_concordance_index_censored(
    time, event, scores, tau, n_bootstrap=1000, random_state=42
):
    """
    Calculate Harrel's c-index with bootstrap confidence intervals

    Parameters:
    -----------
    time : array-like
        Observed times
    event : array-like
        Event indicators (True/False or 1/0)
    scores : array-like
        Risk scores from your equation
    tau : int
        Truncation time.
    n_bootstrap : int
        Number of bootstrap iterations
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    results : dict
        Dictionary with 'time_points', 'auc_observed', 'auc_mean',
        'ci_lower', 'ci_upper', 'auc_bootstrap' (full bootstrap samples)
    """

    np.random.seed(random_state)

    n_samples = len(event)

    results = concordance_index_censored(
        event_indicator=event,
        event_time=time,
        estimate=scores,
    )
    cindex_observed = results[0]

    # Bootstrap
    cindex_bootstrap = []

    for i in tqdm(range(n_bootstrap), desc=" Performing bootstrapping..."):

        # Resample with replacement
        idx = resample(
            np.arange(n_samples), replace=True, random_state=random_state + i
        )

        time_boot = time[idx]
        event_boot = event[idx]
        scores_boot = scores[idx]

        # Use a try in case a bootstrap does not have enough events or controls
        try:
            results_boot = concordance_index_censored(
                event_indicator=event_boot,
                event_time=time_boot,
                estimate=scores_boot,
            )

            cindex_bootstrap.append(results_boot[0])

        except Exception as e:
            continue

    cindex_bootstrap = np.array(cindex_bootstrap)

    # Calculate statistics
    cindex_mean = np.mean(cindex_bootstrap, axis=0)
    ci_lower = np.percentile(cindex_bootstrap, 2.5, axis=0)
    ci_upper = np.percentile(cindex_bootstrap, 97.5, axis=0)

    results = {
        "tau": tau,
        "cindex_observed": cindex_observed,
        "cindex_mean": cindex_mean,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "cindex_bootstrap": cindex_bootstrap,
    }

    return results


def plot_auc_with_ci(
    results,
    title="Time-dependent AUROC with 95% CI",
    xlabel="Time (months)",
    ylabel="AUROC",
    figsize=(10, 6),
    save_path=None,
    formatting=False,
    ax=None,
):
    """
    Plot time-dependent AUROC with confidence intervals

    Parameters:
    -----------
    results : dict
        Output from bootstrap_time_dependent_auc()
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure
    formatting : bool, optional
        True to format axes with labels and such
    ax : axes, optional
        Axes to plot the figure on to
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    time_points = results["time_points"]
    auc_observed = results["auc_observed"]
    ci_lower = results["ci_lower"]
    ci_upper = results["ci_upper"]

    # Plot observed AUC
    ax.plot(
        time_points,
        auc_observed,
        "o-",
        linewidth=2.5,
        markersize=8,
        label="Observed AUROC",
        color="#2E86AB",
    )

    # Plot confidence interval
    ax.fill_between(
        time_points, ci_lower, ci_upper, alpha=0.3, color="#2E86AB", label="95% CI"
    )

    # Formatting
    if formatting:
        ax.set_xlabel(xlabel, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=12, fontweight="bold")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
        ax.legend(loc="best", fontsize=10)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_ylim(0.5, 1.0)

        # Add text with mean AUC
        mean_auc = results["mean_auc_observed"]
        ax.text(
            0.02,
            0.98,
            f"Mean AUROC: {mean_auc:.3f}",
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    # plt.show()

    return ax


def plot_auc_distribution(results, time_idx=0, figsize=(10, 6)):
    """
    Plot distribution of bootstrap AUC values for a specific time point

    Parameters:
    -----------
    results : dict
        Output from bootstrap_time_dependent_auc()
    time_idx : int
        Index of time point to visualize
    """

    fig, ax = plt.subplots(figsize=figsize)

    time_point = results["time_points"][time_idx]
    auc_boot = results["auc_bootstrap"][:, time_idx]
    auc_obs = results["auc_observed"][time_idx]
    ci_low = results["ci_lower"][time_idx]
    ci_up = results["ci_upper"][time_idx]

    # Histogram
    ax.hist(
        auc_boot,
        bins=50,
        density=True,
        alpha=0.7,
        color="#2E86AB",
        edgecolor="black",
        linewidth=0.5,
    )

    # Observed AUC
    ax.axvline(
        auc_obs,
        color="red",
        linestyle="-",
        linewidth=2.5,
        label=f"Observed: {auc_obs:.3f}",
    )

    # Confidence intervals
    ax.axvline(
        ci_low,
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f"95% CI: [{ci_low:.3f}, {ci_up:.3f}]",
    )
    ax.axvline(ci_up, color="orange", linestyle="--", linewidth=2)

    ax.set_xlabel("AUROC", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Bootstrap Distribution of AUROC at t={time_point}",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    # plt.show()

    return fig, ax


def create_summary_table(results):
    """
    Create a summary table with AUROC and confidence intervals

    Parameters:
    -----------
    results : dict
        Output from bootstrap_time_dependent_auc()

    Returns:
    --------
    df : DataFrame
        Summary table
    """

    df = pd.DataFrame(
        {
            "Time": results["time_points"],
            "AUROC": results["auc_observed"],
            "CI_Lower": results["ci_lower"],
            "CI_Upper": results["ci_upper"],
            "CI_Width": results["ci_upper"] - results["ci_lower"],
        }
    )

    df["CI_95%"] = df.apply(
        lambda row: f"[{row['CI_Lower']:.3f}, {row['CI_Upper']:.3f}]", axis=1
    )

    return df[["Time", "AUROC", "CI_95%", "CI_Width"]]
