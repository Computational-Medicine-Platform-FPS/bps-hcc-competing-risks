from typing import Tuple

import numpy as np
from sklearn.metrics import confusion_matrix


def find_optimal_threshold(
    maximize_score: str,
    score_values: np.ndarray,
    y_true: np.ndarray,
    n_thresholds: int = 100,
) -> Tuple[float, float, dict]:
    """
    Find the threshold that maximizes the provided score.

    For now it only works with metrics where higher is better.

    Parameters
    ----------
    maximize_score : str
        Name of the metric to maximize.
    scores : np.ndarray
        Array of diagnostic scores for each patient
    y_true : np.ndarray
        Array of true binary labels (0 = negative, 1 = positive)
    n_thresholds : int, optional
        Number of threshold values to evaluate (default: 100)

    Returns
    -------
    optimal_threshold : float
        The threshold value that maximizes the score
    max_score : float
        The maximum value achieved

    """
    score_values = np.asarray(score_values)
    y_true = np.asarray(y_true)

    # Validate inputs
    if len(score_values) != len(y_true):
        raise ValueError("scores and labels must have the same length")

    if not np.all((y_true == 0) | (y_true == 1)):
        raise ValueError("labels must be binary (0 or 1)")

    # Generate threshold values to test
    thresholds = np.linspace(score_values.min(), score_values.max(), n_thresholds)

    best_score = -np.inf
    optimal_threshold = None

    assert (
        maximize_score in metrics_dict.keys()
    ), f"{maximize_score} not available. Options are:\n{list(metrics_dict.keys())}"
    metric_func = metrics_dict[maximize_score]

    for threshold in thresholds:
        # Make predictions
        y_pred = (score_values >= threshold).astype(int)

        score = metric_func(y_true, y_pred)

        # Update best threshold
        if score > best_score:
            best_score = score
            optimal_threshold = threshold

    return optimal_threshold, best_score


def compute_DOR(y_true, y_pred):

    # Compute and extract values from confusion matrix
    TN, FP, FN, TP = confusion_matrix(y_true, y_pred).ravel()

    # Calculate DOR, handling edge cases
    # Add small constant to avoid division by zero
    epsilon = 1e-10
    dor = (TP * TN) / (FP * FN + epsilon)

    return dor


def compute_LRpos(y_true, y_pred):

    # Compute and extract values from confusion matrix
    TN, FP, FN, TP = confusion_matrix(y_true, y_pred).ravel()

    # Calculate LR+, handling edge cases
    TPR = TP / (TP + FN)
    FPR = FP / (TN + FP)
    LRpos = TPR / FPR if FPR > 0 else float("inf")

    return LRpos


def compute_LRneg(y_true, y_pred):

    # Compute and extract values from confusion matrix
    TN, FP, FN, TP = confusion_matrix(y_true, y_pred).ravel()

    # Calculate LR+, handling edge cases
    TNR = TN / (TN + FP)

    FNR = FN / (TP + FN)
    LRneg = FNR / TNR if TNR > 0 else float("inf")

    return LRneg


def compute_MCC(y_true, y_pred):

    # Compute and extract values from confusion matrix
    TN, FP, FN, TP = confusion_matrix(y_true, y_pred).ravel()

    # Calculate MCC, handling edge cases
    MCC_num = (TP * TN) - (FP * FN)
    MCC_den = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    if MCC_den == 0:
        MCC = 0
    else:
        MCC = MCC_num / MCC_den

    return MCC


metrics_dict = {
    "DOR": compute_DOR,
    "LR+": compute_LRpos,
    "LR-": compute_LRneg,
    "MCC": compute_MCC,
}
