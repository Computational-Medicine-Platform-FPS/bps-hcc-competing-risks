from typing import Tuple

import numpy as np


def find_optimal_threshold_dor(
    scores: np.ndarray, labels: np.ndarray, n_thresholds: int = 100
) -> Tuple[float, float, dict]:
    """
    Find the threshold that maximizes the Diagnostic Odds Ratio (DOR).

    The Diagnostic Odds Ratio is defined as:
    DOR = (TP * TN) / (FP * FN)

    Where:
    - TP = True Positives
    - TN = True Negatives
    - FP = False Positives
    - FN = False Negatives

    Parameters
    ----------
    scores : np.ndarray
        Array of diagnostic scores/metrics for each patient
    labels : np.ndarray
        Array of true binary labels (0 = negative, 1 = positive)
    n_thresholds : int, optional
        Number of threshold values to evaluate (default: 100)

    Returns
    -------
    optimal_threshold : float
        The threshold value that maximizes DOR
    max_dor : float
        The maximum DOR value achieved

    Example
    -------
    >>> scores = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.2, 0.7, 0.6])
    >>> labels = np.array([0, 0, 1, 1, 1, 0, 1, 1])
    >>> threshold, dor = find_optimal_threshold_dor(scores, labels)
    >>> print(f"Optimal threshold: {threshold:.3f}")
    >>> print(f"Maximum DOR: {dor:.3f}")
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels)

    # Validate inputs
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")

    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must be binary (0 or 1)")

    # Generate threshold values to test
    thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)

    best_dor = -np.inf
    optimal_threshold = None

    for threshold in thresholds:
        # Make predictions
        predictions = (scores >= threshold).astype(int)

        # Calculate confusion matrix elements
        TP = np.sum((predictions == 1) & (labels == 1))
        TN = np.sum((predictions == 0) & (labels == 0))
        FP = np.sum((predictions == 1) & (labels == 0))
        FN = np.sum((predictions == 0) & (labels == 1))

        # Calculate DOR, handling edge cases
        # Add small constant to avoid division by zero
        epsilon = 1e-10
        dor = (TP * TN) / (FP * FN + epsilon)

        # Skip if we have zero in denominator (perfect or terrible classifier)
        if FP == 0 or FN == 0:
            if FP == 0 and FN == 0:
                # Perfect classifier
                dor = np.inf
            else:
                continue

        # Update best threshold
        if dor > best_dor:
            best_dor = dor
            optimal_threshold = threshold

    return optimal_threshold, best_dor


def find_optimal_threshold_LRpos(
    scores: np.ndarray, labels: np.ndarray, n_thresholds: int = 100
) -> Tuple[float, float, dict]:
    """
    Find the threshold that maximizes the Positive Likelihood Ratio (LR+).

    The Positive Likelihood Ratio (LR+) is defined as:
    LR+ = TPR / FPR

    Where:
    - TPR = True Positive Rate
    - FPR = False Positive Ratio

    Parameters
    ----------
    scores : np.ndarray
        Array of diagnostic scores/metrics for each patient
    labels : np.ndarray
        Array of true binary labels (0 = negative, 1 = positive)
    n_thresholds : int, optional
        Number of threshold values to evaluate (default: 100)

    Returns
    -------
    optimal_threshold : float
        The threshold value that maximizes LR+
    max_LRpos : float
        The maximum LR+ value achieved

    Example
    -------
    >>> scores = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.2, 0.7, 0.6])
    >>> labels = np.array([0, 0, 1, 1, 1, 0, 1, 1])
    >>> threshold, LRpos = find_optimal_threshold_dor(scores, labels)
    >>> print(f"Optimal threshold: {threshold:.3f}")
    >>> print(f"Maximum LR+: {LRpos:.3f}")
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels)

    # Validate inputs
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")

    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must be binary (0 or 1)")

    # Generate threshold values to test
    thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)

    best_LRpos = -np.inf
    optimal_threshold = None

    for threshold in thresholds:
        # Make predictions
        predictions = (scores >= threshold).astype(int)

        # Calculate confusion matrix elements
        TP = np.sum((predictions == 1) & (labels == 1))
        TN = np.sum((predictions == 0) & (labels == 0))
        FP = np.sum((predictions == 1) & (labels == 0))
        FN = np.sum((predictions == 0) & (labels == 1))

        # Calculate LR+, handling edge cases
        TPR = TP / (TP + FN)
        FPR = FP / (TN + FP)
        LRpos = TPR / FPR if FPR > 0 else float("inf")

        # Update best threshold
        if LRpos > best_LRpos:
            best_LRpos = LRpos
            optimal_threshold = threshold

    return optimal_threshold, best_LRpos
