"""
Utility model to print and plot metrics.
"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve


def calculate_confusion_matrix_metrics(cm):
    """
    Calculate comprehensive performance metrics from a confusion matrix.

    Parameters:
    -----------
    cm : array-like, shape = [2, 2]
        Confusion matrix from scikit-learn in the format:
        [[TN, FP],
         [FN, TP]]

    Returns:
    --------
    dict : Dictionary containing all calculated metrics
    """
    # Extract values from confusion matrix
    tn, fp, fn, tp = cm.ravel()

    # Asses predictions
    TNR = tn / (tn + fp)
    TPR = tp / (tp + fn)
    NPV = tn / (tn + fn)
    PPV = tp / (tp + fp)
    FPR = fp / (tn + fp)
    FNR = fn / (tp + fn)

    # Asses performance
    PV = (tp + fn) / (tp + fn + tn + fp)
    ACC = (tp + tn) / (tp + fn + tn + fp)
    BA = (TPR + TNR) / 2
    F1 = 2 * (PPV * TPR) / (PPV + TPR) if (PPV + TPR) > 0 else 0
    J = TPR + TNR - 1
    MCC_num = (tp * tn) - (fp * fn)
    MCC_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if MCC_den == 0:
        MCC = 0
    else:
        MCC = MCC_num / MCC_den

    # Asses the diagnostic tests
    LR_plus = TPR / FPR if FPR > 0 else float("inf")
    LR_minus = FNR / TNR if TNR > 0 else float("inf")
    DOR = LR_plus / LR_minus if LR_minus > 0 else float("inf")

    # Return metrics as dictionary
    return {
        "TNR": TNR,
        "TPR": TPR,
        "NPV": NPV,
        "PPV": PPV,
        "FPR": FPR,
        "FNR": FNR,
        "PV": PV,
        "ACC": ACC,
        "BA_ACC": BA,
        "F1": F1,
        "J": J,
        "MCC": MCC,
        "LR_plus": LR_plus,
        "LR_minus": LR_minus,
        "DOR": DOR,
    }


def print_confusion_matrix_metrics(metrics):
    """
    Print comprehensive performance metrics in a formatted table.

    Parameters:
    -----------
    metrics : dict
        Dictionary containing calculated metrics (from calculate_confusion_matrix_metrics)
    """
    print(f"\nConfusion Matrix Breakdown: \n{'-'*72}")
    print(f"{'True Positives (TP)':<33}:  {metrics['TP']:>6} ")
    print(f"{'True Negatives (TN)':<33}:  {metrics['TN']:>6} ")
    print(f"{'False Positives (FP)':<33}:  {metrics['FP']:>6} (Type I Error)")
    print(f"{'False Negatives (FN)':<33}:  {metrics['FN']:>6} (Type II Error)")
    print(f"{'-'*72}")
    print(f"{'True Negative Rate (TNR)':<33}: {metrics['TNR']:>7.4f} (Specificity)")
    print(
        f"{'True Positive Rate (TPR)':<33}: {metrics['TPR']:>7.4f} (Recall, Sensitivity)"
    )
    print(f"{'Negative Predictive Value (NPV)':<33}: {metrics['NPV']:>7.4f} ")
    print(
        f"{'Positive Predictive Value (PPV)':<33}: {metrics['PPV']:>7.4f} (Precision)"
    )
    print(
        f"{'False Positive Rate (FPR)':<33}: {metrics['FPR']:>7.4f} (Fall-out, Type I Error)"
    )
    print(
        f"{'False Negative Rate (FNR)':<33}: {metrics['FNR']:>7.4f} (Miss Rate, Type II Error)"
    )
    print(f"{'-'*72}")
    print(f"{'Prevalence':<33}: {metrics['PV']:>7.4f}")
    print(f"{'Accuracy':<33}: {metrics['ACC']:>7.4f}")
    print(f"{'Balanced accuracy':<33}: {metrics['BA_ACC']:>7.4f}")
    print(f"{'F1-Score ':<33}: {metrics['F1']:>7.4f}")
    print(f"{'Informedness:':<33}: {metrics['J']:>7.4f} (Youden's J Statistic)")
    print(f"{'MCC - Phi Coefficient':<33}: {metrics['MCC']:>7.4f} ")
    print(f"{'-'*72}")
    print(f"{'Positive likelihood ratio (LR+)':<33}: {metrics['LR_plus']:>7.1f}")
    print(f"{'Negative likelihood ratio (LR-)':<33}: {metrics['LR_minus']:>7.1f}")
    print(f"{'Diagnostic odds ratio (DOR) ':<33}: {metrics['DOR']:>7.1f} ")
    print(f"{'-'*72}\n")


def confusion_matrix_breakdown(cm):
    """
    Analyze a confusion matrix and print comprehensive performance metrics.

    This is a convenience function that combines calculate_confusion_matrix_metrics
    and print_confusion_matrix_metrics.

    Parameters:
    -----------
    cm : array-like, shape = [2, 2]
        Confusion matrix from scikit-learn in the format:
        [[TN, FP],
         [FN, TP]]

    Returns:
    --------
    dict : Dictionary containing all calculated metrics
    """
    # Compute metrics
    metrics = calculate_confusion_matrix_metrics(cm)
    # Append values from confusion matrix
    tn, fp, fn, tp = cm.ravel()
    metrics.update({"TP": tp, "TN": tn, "FP": fp, "FN": fn})
    # Call to print
    print_confusion_matrix_metrics(metrics)
    return metrics


def compute_metrics_summary(cv_results):
    """
    Compute summary statistics for cross-validation metrics.

    Parameters
    ----------
    cv_results : dict
        Dictionary containing cross-validation results with keys in the format
        '{prefix}_{metric}' (e.g., 'train_accuracy', 'test_rmse') and values
        as arrays of metric values across folds.

    Returns
    -------
    polars.DataFrame
        DataFrame with columns ['metric', 'prefix', 'len', 'mean', 'std', 'max',
        'p90', 'p75', 'p50', 'p25', 'p10', 'min'] containing summary statistics
        for each metric and data split (train/calib/test), sorted by prefix and
        metric name.
    """
    metrics_list = [
        m for m in cv_results if m.split("_")[0] in ["train", "calib", "test"]
    ]
    metrics_names = {
        m.removeprefix("train_").removeprefix("calib_").removeprefix("test_")
        for m in metrics_list
    }
    metrics_names = list(metrics_names)
    # Convert from the cv_results to a polars dataframe
    rows = []
    for key, value in cv_results.items():
        # Skip not metrics items
        if key not in metrics_list:
            continue
        # Split prefix and metric
        parts = key.split("_", 1)
        prefix = parts[0]
        metric = parts[1]

        # Convert to numpy
        values = np.array(value)

        for idx, val in enumerate(values):
            rows.append({"fold": idx, "prefix": prefix, "metric": metric, "value": val})

    metrics_df = pl.DataFrame(rows)

    # Convert splits and mtrics to enum for easy sorting
    metrics_df = metrics_df.with_columns(
        pl.col("metric").cast(pl.Enum(metrics_names)).alias("metric"),
        pl.col("prefix").cast(pl.Enum(["train", "calib", "test"])).alias("prefix"),
    )

    # Now compute stats and print it nicely formatted
    metrics_summary = (
        metrics_df.group_by(["metric", "prefix"])
        .agg(
            [
                pl.col("value").count().alias("len"),
                pl.col("value").mean().round(2).alias("mean"),
                pl.col("value").std().round(2).alias("std"),
                pl.col("value").max().round(2).alias("max"),
                pl.col("value").quantile(0.90).round(2).alias("p90"),
                pl.col("value").quantile(0.75).round(2).alias("p75"),
                pl.col("value").median().round(2).alias("p50"),
                pl.col("value").quantile(0.25).round(2).alias("p25"),
                pl.col("value").quantile(0.10).round(2).alias("p10"),
                pl.col("value").min().round(2).alias("min"),
            ]
        )
        .sort(["prefix", "metric"], descending=False)
    )
    return metrics_summary


def print_metrics_summary(df: pl.DataFrame, splits=("test",)):
    """
    Print a formatted summary of metrics from the DataFrame produced by
    compute_metrics_summary().

    Parameters
    ----------
    df : pl.DataFrame
        Polars DataFrame with columns: split, class, metric, mean, std.
    splits : tuple of str, optional
        The dataset splits to summarise. Defaults to ``("test",)``.

    Returns
    -------
    list of str
        Metric keys in the order they are printed.
    """

    def get(split, cls, metric):
        values = (
            df.filter(
                (pl.col("split") == split)
                & (pl.col("class") == cls)
                & (pl.col("metric") == metric)
            )
            .get_column("value")
            .to_numpy()
        )
        return values.mean(), values.std()

    metric_order = [
        "TNR",
        "TPR",
        "NPV",
        "PPV",
        "FPR",
        "FNR",
        "PV",
        "ACC",
        "BA_ACC",
        "auroc",
        "auprc",
        "brier_score",
        "log_loss",
        "F1",
        "J",
        "MCC",
        "LR_plus",
        "LR_minus",
        "DOR",
    ]

    classes = df["class"].unique(maintain_order=True).to_list()
    n_folds = df["fold"].max() + 1

    for split in splits:
        for cls in classes:
            print(f"\nSplit: {split.upper()}  |  Class: {cls}  |  N Folds: {n_folds}")
            print(f"\nConfusion Matrix Breakdown: \n{'-'*72}")
            m, s = get(split, cls, "TNR")
            print(
                f"{'True Negative Rate (TNR)':<33}: {m:>7.4f} ± {s:.4f} (Specificity)"
            )
            m, s = get(split, cls, "TPR")
            print(
                f"{'True Positive Rate (TPR)':<33}: {m:>7.4f} ± {s:.4f} (Recall, Sensitivity)"
            )
            m, s = get(split, cls, "NPV")
            print(f"{'Negative Predictive Value (NPV)':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "PPV")
            print(
                f"{'Positive Predictive Value (PPV)':<33}: {m:>7.4f} ± {s:.4f} (Precision)"
            )
            m, s = get(split, cls, "FPR")
            print(
                f"{'False Positive Rate (FPR)':<33}: {m:>7.4f} ± {s:.4f} (Fall-out, Type I Error)"
            )
            m, s = get(split, cls, "FNR")
            print(
                f"{'False Negative Rate (FNR)':<33}: {m:>7.4f} ± {s:.4f} (Miss Rate, Type II Error)"
            )
            print(f"{'-'*72}")
            m, s = get(split, cls, "PV")
            print(f"{'Prevalence':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "ACC")
            print(f"{'Accuracy':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "BA_ACC")
            print(f"{'Balanced Accuracy':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "auroc")
            print(f"{'AUC-ROC':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "auprc")
            print(f"{'AUC-PR':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "brier_score")
            print(f"{'Brier Score':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "log_loss")
            print(f"{'Log Loss':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "F1")
            print(f"{'F1-Score':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "J")
            print(f"{'Informedness':<33}: {m:>7.4f} ± {s:.4f} (Youden's J Statistic)")
            m, s = get(split, cls, "MCC")
            print(f"{'MCC - Phi Coefficient':<33}: {m:>7.4f} ± {s:.4f}")
            print(f"{'-'*72}")
            m, s = get(split, cls, "LR_plus")
            print(f"{'Positive Likelihood Ratio (LR+)':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "LR_minus")
            print(f"{'Negative Likelihood Ratio (LR-)':<33}: {m:>7.4f} ± {s:.4f}")
            m, s = get(split, cls, "DOR")
            print(f"{'Diagnostic Odds Ratio (DOR)':<33}: {m:>7.4f} ± {s:.4f}")
            print(f"{'-'*72}\n")

    return metric_order


def get_splits(cv_results, X, y):
    """
    Get the data for all splits (train, validate, test)
    """
    # Get data splits
    train_idx = cv_results["indices"]["train"]
    validate_idx = cv_results["indices"]["validate"]
    test_idx = cv_results["indices"]["test"]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_validate, y_validate = X.iloc[validate_idx], y.iloc[validate_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    # Get person_id
    X_train = X_train.reset_index().rename({"index": "person_id"}, axis=1)
    y_train = y_train.reset_index().rename({"index": "person_id"}, axis=1)
    X_validate = X_validate.reset_index().rename({"index": "person_id"}, axis=1)
    y_validate = y_validate.reset_index().rename({"index": "person_id"}, axis=1)
    X_test = X_test.reset_index().rename({"index": "person_id"}, axis=1)
    y_test = y_test.reset_index().rename({"index": "person_id"}, axis=1)

    return {
        "train": (
            X_train.drop("person_id", axis=1),
            y_train["outcome"],
        ),
        "validate": (
            X_validate.drop("person_id", axis=1),
            y_validate["outcome"],
        ),
        "test": (
            X_test.drop("person_id", axis=1),
            y_test["outcome"],
        ),
    }


def find_threshold_for_fpr_binary(y_true, y_proba, fpr_target=0.01, verbose=0):
    """
    Finds the probability threshold that achieves a target False Positive Rate (FPR).

    Args:
        y_true (array-like): True binary labels.
        y_proba (array-like): Probabilities of the positive class.
        fpr_target (float): The desired maximum False Positive Rate. Defaults to 0.01 (1%).
        verbose (int): Level of verbosity.
    Returns:
        float: The probability threshold that results in an FPR at or just below the target,
               while maximizing the TPR. Returns 1.0 if no threshold meets the criteria.
    """
    # Calculate the ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)

    # Find the indices of the thresholds that satisfy the FPR constraint
    valid_indices = np.where(fpr <= fpr_target)[0]

    # If no threshold meets the criteria, we can't do better than the strictest one
    if len(valid_indices) == 0:
        if verbose > 0:
            print(
                f"Warning: No threshold found for FPR <= {fpr_target}. "
                f"The minimum FPR achieved is {np.min(fpr):.4f}."
            )
        # In this case, we return the threshold corresponding to the lowest FPR
        return thresholds[np.argmin(fpr)]

    # From the valid thresholds, find the one that maximizes the True Positive Rate
    best_index = valid_indices[np.argmax(tpr[valid_indices])]
    optimal_threshold = thresholds[best_index]

    actual_fpr = fpr[best_index]
    actual_tpr = tpr[best_index]

    if verbose > 0:
        print(f"Target FPR: <= {fpr_target:.4f}")
        print(f"Optimal Threshold: {optimal_threshold:.4f}")
        print(f" -> Achieved FPR: {actual_fpr:.4f}")
        print(f" -> Corresponding TPR: {actual_tpr:.4f}")

    return optimal_threshold


def find_threshold_for_fpr(y_true, y_proba, fpr_target=0.01, target_class=1, verbose=0):
    """
    Finds the probability threshold for a specific class in a multiclass setting
    that achieves a target False Positive Rate (FPR) using a One-vs-Rest approach.

    Args:
        y_true (array-like): True labels (e.g., [0, 1, 2, 0, 1, ...]).
        y_proba (array-like): Predicted probabilities, shape (n_samples, n_classes).
        fpr_target (float): The desired maximum False Positive Rate. Defaults to 0.01 (1%).
        target_class (int): The class index to optimize the threshold for. Defaults to None.
        verbose (int): Level of verbosity.

    Returns:
        float: The probability threshold for the target class.
    """
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)

    y_true = (y_true == target_class).astype(int)
    y_proba = y_proba[:, target_class]

    # Reuse the original binary logic
    return find_threshold_for_fpr_binary(
        y_true,
        y_proba,
        fpr_target=fpr_target,
        verbose=verbose,
    )


def compute_classification_metrics(y_true, y_proba):
    """
    Compute AUC and related metrics for binary classification.

    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_proba : array-like
        Predicted probabilities for positive class

    Returns:
    --------
    dict : Dictionary containing all computed metrics
    """
    from lifelines.utils import concordance_index
    from sklearn.metrics import (
        auc,
        average_precision_score,
        brier_score_loss,
        log_loss,
        precision_recall_curve,
        roc_curve,
    )

    # Compute ROC curve and AUC
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_proba)
    auc_value = auc(fpr_curve, tpr_curve)

    # Compute precision-recall curve and AUPRC
    auprc = average_precision_score(y_true, y_proba)

    # Compute calibration metrics
    brier_score = brier_score_loss(y_true, y_proba)
    log_loss_value = log_loss(y_true, y_proba)

    # Compute ranking metric
    concordance_idx = concordance_index(y_true, y_proba)

    return {
        # Discrimination
        "auroc": auc_value,
        "auprc": auprc,
        # Calibration
        "brier_score": brier_score,
        "log_loss": log_loss_value,
        # Ranking
        "concordance_index": concordance_idx,
    }


def plot_roc_pr_curves(folds_aucs_points, metrics_df, classes_to_loop, CLASS_COLORS):
    """
    Plot ROC and Precision-Recall curves for train/validate/test splits across folds.

    Args:
        folds_aucs_points: List of dicts containing curve points per fold/split/class.
        metrics_df:        Polars dataframe with all metrics per fold/split/class.
        classes_to_loop:   Dict mapping class index to class name.
        CLASS_COLORS:      Dict mapping class index to plot color.

    Returns:
        fig: Matplotlib figure with 3x2 grid of ROC and PR curve subplots.
    """
    # Define axes
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    axes_dict = {
        "train": (axes[0, 0], axes[0, 1]),
        "validate": (axes[1, 0], axes[1, 1]),
        "test": (axes[2, 0], axes[2, 1]),
    }
    common_plot_params = {"alpha": 0.4, "linewidth": 1.5}

    for split_name, (ax_roc, ax_pr) in axes_dict.items():
        for fold_idx, _ in enumerate(folds_aucs_points):
            for i_class, class_name in classes_to_loop.items():

                tmp_points = folds_aucs_points[fold_idx][split_name][class_name]
                ax_roc.plot(
                    tmp_points["fpr_roc"],
                    tmp_points["tpr_roc"],
                    color=CLASS_COLORS[i_class],
                    **common_plot_params,
                )
                ax_pr.plot(
                    tmp_points["tpr_pr"],
                    tmp_points["ppv_pr"],
                    color=CLASS_COLORS[i_class],
                    **common_plot_params,
                )

        # Chance line, titles, labels
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1)
        ax_roc.set_title(f"ROC - {split_name.capitalize()}")
        ax_pr.set_title(f"PR - {split_name.capitalize()}")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")

        # Legend with mean ± std AUC
        auc_df = (
            metrics_df.filter(pl.col("metric").is_in(["auroc", "auprc"]))
            .group_by("split", "class", "metric")
            .agg(
                [
                    pl.col("value").mean().alias("mean"),
                    pl.col("value").std().alias("std"),
                ]
            )
        )
        for i_class, class_name in classes_to_loop.items():
            class_df = auc_df.filter(
                (pl.col("split") == split_name) & (pl.col("class") == class_name)
            )
            mean_roc = (
                class_df.filter(pl.col("metric") == "auroc").get_column("mean").item()
            )
            mean_pr = (
                class_df.filter(pl.col("metric") == "auprc").get_column("mean").item()
            )
            std_roc = (
                class_df.filter(pl.col("metric") == "auroc").get_column("std").item()
            )
            std_pr = (
                class_df.filter(pl.col("metric") == "auprc").get_column("std").item()
            )
            ax_roc.plot(
                [0],
                [0],
                color=CLASS_COLORS[i_class],
                label=f"{class_name} mean AUC = {mean_roc:.3f}±{std_roc:.3f}",
                **common_plot_params,
            )
            ax_pr.plot(
                [0],
                [0],
                color=CLASS_COLORS[i_class],
                label=f"{class_name} mean AUC = {mean_pr:.3f}±{std_pr:.3f}",
                **common_plot_params,
            )
        ax_roc.legend()
        ax_pr.legend()

        # Grid ticks
        for ax in (ax_roc, ax_pr):
            ax.set_xticks(np.arange(0, 1.05, 0.1))
            ax.set_yticks(np.arange(0, 1.05, 0.1))
            ax.set_xticks(np.arange(0.05, 1.05, 0.1), minor=True)
            ax.set_yticks(np.arange(0.05, 1.05, 0.1), minor=True)

    plt.tight_layout()
    return fig
