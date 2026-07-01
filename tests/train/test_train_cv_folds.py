"""
Test suite for train_cv_folds.

Assumes train_cv_folds is importable from the module where you defined it.
Adjust the import below to match your actual module path.
"""

from collections import Counter
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.train import train_cv_folds

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def classification_data():
    """Small but balanced-enough classification dataset with a
    non-trivial (non-default) index to catch positional vs label bugs."""
    rng = np.random.RandomState(0)
    n_samples = 100
    n_features = 5

    X = pd.DataFrame(
        rng.randn(n_samples, n_features),
        columns=[f"feat_{i}" for i in range(n_features)],
    )
    y = pd.Series(
        rng.choice([0, 1], size=n_samples, p=[0.7, 0.3]),
        name="outcome",
    )

    # Use a non-default, non-contiguous index to make sure the function
    # relies on positional indexing internally and not on index labels.
    custom_index = [f"person_{i:03d}" for i in range(n_samples)]
    X.index = custom_index
    y.index = custom_index

    return X, y


@pytest.fixture
def simple_pipeline():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )


@pytest.fixture
def train_params():
    return {
        "n_repeats": 2,
        "n_splits": 5,
        "validate_size": 0.2,
        "train_with_class_weight": False,
    }


@pytest.fixture
def gen_params():
    return {"random_state": 42}


# ---------------------------------------------------------------------------
# Structural tests
# ---------------------------------------------------------------------------


class TestOutputStructure:
    def test_returns_list(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        assert isinstance(results, list)

    def test_correct_number_of_results(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        expected = train_params["n_repeats"] * train_params["n_splits"]
        assert len(results) == expected

    def test_each_result_has_expected_keys(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        for res in results:
            assert set(["indices", "estimator", "repeat", "fold"]).issubset(res.keys())
            assert set(["train", "validate", "test"]).issubset(res["indices"].keys())

    def test_repeat_and_fold_labels_are_consistent(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)

        n_repeats = train_params["n_repeats"]
        n_splits = train_params["n_splits"]

        seen = set()
        for res in results:
            assert 0 <= res["repeat"] < n_repeats
            assert 0 <= res["fold"] < n_splits
            seen.add((res["repeat"], res["fold"]))

        # Every (repeat, fold) combination should appear exactly once
        assert len(seen) == n_repeats * n_splits

    def test_estimator_is_fitted_pipeline(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        for res in results:
            estimator = res["estimator"]
            assert isinstance(estimator, Pipeline)
            # A fitted LogisticRegression should have coef_
            assert hasattr(estimator.named_steps["classifier"], "coef_")

    def test_original_pipeline_not_mutated(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        """clone() should prevent the input pipeline from being fitted in-place."""
        X, y = classification_data
        train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        assert not hasattr(simple_pipeline.named_steps["classifier"], "coef_")


# ---------------------------------------------------------------------------
# Index correctness / leakage tests
# ---------------------------------------------------------------------------


class TestIndexIntegrity:
    def test_indices_are_within_bounds(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        n = len(X)
        for res in results:
            for split_name in ("train", "validate", "test"):
                idx = res["indices"][split_name]
                assert idx.min() >= 0
                assert idx.max() < n

    def test_no_overlap_between_splits(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        for res in results:
            train_set = set(res["indices"]["train"])
            validate_set = set(res["indices"]["validate"])
            test_set = set(res["indices"]["test"])

            assert train_set.isdisjoint(validate_set)
            assert train_set.isdisjoint(test_set)
            assert validate_set.isdisjoint(test_set)

    def test_splits_cover_all_samples_per_fold(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        """train + validate + test indices should reconstruct the full dataset
        for each individual fold."""
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        n = len(X)
        for res in results:
            all_idx = np.concatenate(
                [
                    res["indices"]["train"],
                    res["indices"]["validate"],
                    res["indices"]["test"],
                ]
            )
            assert len(all_idx) == n
            assert set(all_idx) == set(range(n))

    def test_each_sample_in_test_exactly_once_per_repeat(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        """Core guarantee of StratifiedKFold: within a single repetition,
        every sample appears in the test fold exactly once."""
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        n = len(X)

        by_repeat: Dict[int, list] = {}
        for res in results:
            by_repeat.setdefault(res["repeat"], []).extend(
                res["indices"]["test"].tolist()
            )

        for repeat_idx, test_indices in by_repeat.items():
            counts = Counter(test_indices)
            assert (
                len(counts) == n
            ), f"Repeat {repeat_idx}: not all samples appeared in test"
            assert all(
                c == 1 for c in counts.values()
            ), f"Repeat {repeat_idx}: some samples appeared in test more than once"

    def test_validate_size_respected_approximately(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        for res in results:
            n_train = len(res["indices"]["train"])
            n_validate = len(res["indices"]["validate"])
            observed_frac = n_validate / (n_train + n_validate)
            assert abs(observed_frac - train_params["validate_size"]) < 0.05


# ---------------------------------------------------------------------------
# Stratification tests
# ---------------------------------------------------------------------------


class TestStratification:
    def test_test_fold_class_balance_reasonably_preserved(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        overall_pos_rate = y.mean()

        for res in results:
            test_idx = res["indices"]["test"]
            fold_pos_rate = y.iloc[test_idx].mean()
            # Stratification should keep class balance close to overall rate
            assert abs(fold_pos_rate - overall_pos_rate) < 0.15


# ---------------------------------------------------------------------------
# Reproducibility tests
# ---------------------------------------------------------------------------


class TestReproducibility:
    def test_same_random_state_gives_same_splits(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        X, y = classification_data
        results_a = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        results_b = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)

        for res_a, res_b in zip(results_a, results_b):
            for split_name in ("train", "validate", "test"):
                np.testing.assert_array_equal(
                    res_a["indices"][split_name], res_b["indices"][split_name]
                )

    def test_different_random_state_gives_different_splits(
        self, simple_pipeline, classification_data, train_params
    ):
        X, y = classification_data
        results_a = train_cv_folds(
            simple_pipeline, X, y, train_params, {"random_state": 1}
        )
        results_b = train_cv_folds(
            simple_pipeline, X, y, train_params, {"random_state": 2}
        )

        # At least one fold's test indices should differ
        differs = any(
            not np.array_equal(res_a["indices"]["test"], res_b["indices"]["test"])
            for res_a, res_b in zip(results_a, results_b)
        )
        assert differs

    def test_different_repeats_give_different_folds(
        self, simple_pipeline, classification_data, train_params, gen_params
    ):
        """Different repeats should (almost certainly) produce different
        fold partitions since shuffle=True with a different seed per repeat."""
        X, y = classification_data
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)

        n_splits = train_params["n_splits"]
        repeat_0_test_sets = [
            frozenset(res["indices"]["test"]) for res in results if res["repeat"] == 0
        ]
        repeat_1_test_sets = [
            frozenset(res["indices"]["test"]) for res in results if res["repeat"] == 1
        ]

        assert len(repeat_0_test_sets) == n_splits
        assert len(repeat_1_test_sets) == n_splits
        # The partitions as a whole shouldn't be identical across repeats
        assert set(repeat_0_test_sets) != set(repeat_1_test_sets)


# ---------------------------------------------------------------------------
# fit_params / class weight tests
# ---------------------------------------------------------------------------


class RecordingClassifier(BaseEstimator, ClassifierMixin):
    """Dummy classifier that records whether sample_weight was passed to fit,
    to test the fit_params plumbing without depending on LogisticRegression
    internals."""

    def __init__(self):
        self.received_sample_weight = None
        self.classes_ = None

    def fit(self, X, y, sample_weight=None):
        self.received_sample_weight = sample_weight
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


class TestFitParams:
    def test_class_weight_passed_when_enabled(self, classification_data, gen_params):
        X, y = classification_data
        pipeline = Pipeline(
            [("scaler", StandardScaler()), ("classifier", RecordingClassifier())]
        )
        params = {
            "n_repeats": 1,
            "n_splits": 3,
            "validate_size": 0.2,
            "train_with_class_weight": True,
        }
        results = train_cv_folds(pipeline, X, y, params, gen_params)
        for res in results:
            weights = res["estimator"].named_steps["classifier"].received_sample_weight
            assert weights is not None
            assert len(weights) == len(res["indices"]["train"])

    def test_class_weight_not_passed_when_disabled(
        self, classification_data, gen_params
    ):
        X, y = classification_data
        pipeline = Pipeline(
            [("scaler", StandardScaler()), ("classifier", RecordingClassifier())]
        )
        params = {
            "n_repeats": 1,
            "n_splits": 3,
            "validate_size": 0.2,
            "train_with_class_weight": False,
        }
        results = train_cv_folds(pipeline, X, y, params, gen_params)
        for res in results:
            weights = res["estimator"].named_steps["classifier"].received_sample_weight
            assert weights is None


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_single_repeat(self, simple_pipeline, classification_data, gen_params):
        X, y = classification_data
        params = {
            "n_repeats": 1,
            "n_splits": 5,
            "validate_size": 0.2,
            "train_with_class_weight": False,
        }
        results = train_cv_folds(simple_pipeline, X, y, params, gen_params)
        assert len(results) == 5

    def test_two_splits(self, simple_pipeline, classification_data, gen_params):
        """n_splits=2 is the minimum for StratifiedKFold and should still work."""
        X, y = classification_data
        params = {
            "n_repeats": 1,
            "n_splits": 2,
            "validate_size": 0.2,
            "train_with_class_weight": False,
        }
        results = train_cv_folds(simple_pipeline, X, y, params, gen_params)
        assert len(results) == 2

    def test_works_with_default_integer_index(
        self, simple_pipeline, train_params, gen_params
    ):
        """Sanity check with a plain default RangeIndex, in case downstream
        code assumes X.index == range(len(X))."""
        rng = np.random.RandomState(1)
        X = pd.DataFrame(rng.randn(80, 4), columns=list("abcd"))
        y = pd.Series(rng.choice([0, 1], size=80, p=[0.6, 0.4]))
        results = train_cv_folds(simple_pipeline, X, y, train_params, gen_params)
        assert len(results) == train_params["n_repeats"] * train_params["n_splits"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
