# %%
# -- Imports --
import dvc.api
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import (
    auc,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.utils.files import read_params
from src.utils.metrics import (
    calculate_confusion_matrix_metrics,
    find_threshold_for_fpr,
    plot_cv_aucs,
)
from src.utils.TeeOutput import print_params

# %%
# -- Constant definitions --
CLASSES = [
    0,
    1,
    2,
]
CLASS_NAMES = {
    0: "controls",
    1: "cases",
    2: "deaths",
}
CLASS_COLORS = {0: "#4C72B0", 1: "#DD8452", 2: "#55A868"}


# %%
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


def compute_multiclass_metrics(y_true, y_proba, classes=CLASSES):
    """
    y_true  : 1D array of true labels (0, 1, 2)
    y_proba : 2D array of predicted probabilities, shape (n_samples, n_classes)
    """
    metrics = {}

    # --- Predicted labels (argmax, no threshold) ---
    y_pred = np.argmax(y_proba, axis=1)

    # --- Binarize for per-class metrics ---
    y_bin = label_binarize(y_true, classes=classes)

    # ------------------------------------------------------------------ #
    # 1. Accuracy & Balanced Accuracy
    # ------------------------------------------------------------------ #
    metrics["accuracy"] = np.mean(y_pred == y_true)
    # Balanced accuracy accounts for class imbalance (averages recall per class)
    metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)

    # ------------------------------------------------------------------ #
    # 2. Per-class Precision, Recall, F1  +  macro / weighted averages
    # ------------------------------------------------------------------ #
    report = classification_report(
        y_true,
        y_pred,
        target_names=[CLASS_NAMES[c] for c in classes],
        output_dict=True,
        zero_division=0,
    )

    for class_name in CLASS_NAMES.values():
        for metric in ("precision", "recall", "f1-score"):
            key = f"{class_name}_{metric.replace('-', '_')}"
            metrics[key] = report[class_name][metric]

    for avg in ("macro avg", "weighted avg"):
        for metric in ("precision", "recall", "f1-score"):
            key = f"{avg.replace(' ', '_')}_{metric.replace('-', '_')}"
            metrics[key] = report[avg][metric]

    # ------------------------------------------------------------------ #
    # 3. Confusion Matrix
    # ------------------------------------------------------------------ #
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    metrics["confusion_matrix"] = cm

    # ------------------------------------------------------------------ #
    # 4. AUROC
    #    - per class (OvR)
    #    - macro and weighted average
    # ------------------------------------------------------------------ #
    # Per-class
    for i, class_name in CLASS_NAMES.items():
        metrics[f"{class_name}_auroc"] = roc_auc_score(y_bin[:, i], y_proba[:, i])

    # Aggregated
    metrics["macro_auroc"] = roc_auc_score(
        y_true, y_proba, multi_class="ovr", average="macro"
    )
    metrics["weighted_auroc"] = roc_auc_score(
        y_true, y_proba, multi_class="ovr", average="weighted"
    )

    # ------------------------------------------------------------------ #
    # 5. AUPRC (Average Precision)
    #    - per class (OvR, using binarized labels)
    #    - macro and weighted average
    # ------------------------------------------------------------------ #
    # Per-class
    per_class_auprc = []
    for i, class_name in CLASS_NAMES.items():
        ap = average_precision_score(y_bin[:, i], y_proba[:, i])
        metrics[f"{class_name}_auprc"] = ap
        per_class_auprc.append(ap)

    # Macro (simple mean across classes)
    metrics["macro_auprc"] = average_precision_score(y_bin, y_proba, average="macro")
    # Weighted (weighted by class support)
    metrics["weighted_auprc"] = average_precision_score(
        y_bin, y_proba, average="weighted"
    )

    return metrics


def print_metrics(metrics):
    cm = metrics.pop("confusion_matrix")

    print("=" * 50)
    print("CONFUSION MATRIX")
    print(f"{'':>12}", "  ".join(f"{CLASS_NAMES[c]:>10}" for c in CLASSES))
    for i, row in enumerate(cm):
        print(f"{CLASS_NAMES[i]:>12}", "  ".join(f"{v:>10}" for v in row))

    print("\n" + "=" * 50)
    print("OVERALL")
    for key in (
        "accuracy",
        "balanced_accuracy",
        "macro_auroc",
        "weighted_auroc",
        "macro_auprc",
        "weighted_auprc",
    ):
        print(f"  {key:<30} {metrics[key]:.4f}")

    print("\n" + "=" * 50)
    print("PER CLASS")
    for class_name in CLASS_NAMES.values():
        print(f"\n  [{class_name}]")
        for metric in ("precision", "recall", "f1_score", "auroc", "auprc"):
            key = f"{class_name}_{metric}"
            print(f"    {metric:<20} {metrics[key]:.4f}")

    # Put it back in case caller still needs it
    metrics["confusion_matrix"] = cm


def plot_auroc(y_proba, y_bin, classes=CLASSES, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    for i in range(y_bin.shape[1]):
        class_name = CLASS_NAMES[i]
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        class_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            color=CLASS_COLORS[i],
            lw=2,
            label=f"{class_name} (AUC = {class_auc:.3f})",
        )

    # Macro average curve
    # Aggregate all FPR points, then interpolate each class TPR onto them
    all_fpr = np.unique(
        np.concatenate(
            [roc_curve(y_bin[:, i], y_proba[:, i])[0] for i in range(y_bin.shape[1])]
        )
    )
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(y_bin.shape[1]):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= y_bin.shape[1]
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(
        all_fpr,
        mean_tpr,
        color="black",
        lw=2,
        linestyle="--",
        label=f"macro average (AUC = {macro_auc:.3f})",
    )

    ax.plot([0, 1], [0, 1], "k:", lw=1, label="random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    return ax


def plot_auprc(y_proba, y_bin, classes=CLASSES, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    for i in range(y_bin.shape[1]):
        class_name = CLASS_NAMES[i]
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
        ap = average_precision_score(y_bin[:, i], y_proba[:, i])
        # Compute class prevalence for the random baseline
        prevalence = y_bin[:, i].mean()
        ax.plot(
            recall,
            precision,
            color=CLASS_COLORS[i],
            lw=2,
            label=f"{class_name} (AP = {ap:.3f}, baseline = {prevalence:.3f})",
        )
        # Per-class random baseline (dashed, same color, thin)
        ax.axhline(prevalence, color=CLASS_COLORS[i], lw=1, linestyle=":")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (One-vs-Rest)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    return ax


# %%
if __name__ == "__main__":

    # %%
    # Load data
    # rev = "roman-zips"  # Last one normal
    rev = "gulfy-slob"  # 3 classes one
    idx_split = 0

    # Get data and model
    rev_data = load_rev_data(rev)
    data_split = get_split_data(rev_data, idx_split)
    model_split = rev_data["cv_results"]["estimator"][idx_split]

    # Get train params
    params = read_params()
    train_params = params["train_params"]
    print_params("initial_clean_params", params["initial_clean_params"])

    # %%
    # Get test
    X_split_test = data_split["X_test"].drop("person_id", axis=1)
    y_true = data_split["y_test"]["outcome"].to_numpy()

    # Save the data
    splits_dict = {
        "train": (
            data_split["X_train"].drop("person_id", axis=1),
            data_split["y_train"]["outcome"],
        ),
        "calib": (
            data_split["X_calib"].drop("person_id", axis=1),
            data_split["y_calib"]["outcome"],
        ),
        "test": (
            data_split["X_test"].drop("person_id", axis=1),
            data_split["y_test"]["outcome"],
        ),
    }

    # %%
    if len(set(y_true)) == 2:

        fig = plot_cv_aucs(rev_data["cv_results"], rev_data["X"], rev_data["y"])

        # Get calibration data
        X_split_calib = data_split["X_calib"].drop("person_id", axis=1)
        y_calib = data_split["y_calib"]["outcome"].to_numpy()
        # Compute optimal threshold
        y_calib_proba = model_split.predict_proba(X_split_calib)[:, 1]
        optimal_threshold = find_threshold_for_fpr(
            y_calib,
            y_calib_proba,
            fpr_target=train_params["fpr_target"],
        )

        # Compute fold metrics
        metrics_fold = {}
        for i, (split, (X_split, y_split)) in enumerate(splits_dict.items()):
            # Compute confusion matrix
            y_proba = model_split.predict_proba(X_split)[:, 1]
            y_pred = (y_proba >= optimal_threshold).astype(int)
            cm_split = confusion_matrix(y_split, y_pred)
            metrics_split = calculate_confusion_matrix_metrics(cm_split)
            # Save metrics from confusion matrix
            metrics_fold.update(
                {f"{split}_{key}": value for key, value in metrics_split.items()}
            )
            # Add the area under the curves
            split_roc_auc = roc_auc_score(y_split, y_proba)
            split_pr_auc = average_precision_score(y_split, y_proba)
            metrics_fold.update(
                {f"{split}_AUROC": split_roc_auc, f"{split}_AVG_PREC": split_pr_auc}
            )

    elif len(set(y_true)) > 2:
        # Get predictions
        y_proba = model_split.predict_proba(X_split_test)
        metrics = compute_multiclass_metrics(y_true, y_proba)
        print_metrics(metrics)

        fig, axes = plt.subplots(3, 2, figsize=(13, 11))
        for i, (split, (X_split, y_split)) in enumerate(splits_dict.items()):

            # identify the axes
            ax1, ax2 = axes[i]

            # Get data
            y_bin = label_binarize(y_split, classes=CLASSES)
            y_proba = model_split.predict_proba(X_split)

            ax1 = plot_auroc(y_proba, y_bin, classes=CLASSES, ax=ax1)
            ax2 = plot_auprc(y_proba, y_bin, classes=CLASSES, ax=ax2)

            ax1.set_title(f"{split} {ax1.get_title()}")
            ax2.set_title(f"{split} {ax2.get_title()}")

            fig.tight_layout()

    # %%
