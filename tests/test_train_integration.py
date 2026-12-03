import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.train import main
from src.utils.files import read_params


@pytest.mark.integration
def test_full_processing(
    test_data_dir,
    sample_params_file,
    sample_outcome,
    sample_sociodemo_age,
    sample_sociodemo_gender,
):
    """A small end-to-end run of train.py: one fitted pipeline per fold, and in
    each repeat the test folds partition the patients without touching the
    fold's own train and validate rows."""
    params = read_params(sample_params_file)["train_params"]
    main(sample_params_file)

    X = pd.read_parquet(test_data_dir / "train" / "X.parquet")
    y = pd.read_parquet(test_data_dir / "train" / "y.parquet")
    assert len(X) == len(y) > 0

    n_models = params["n_repeats"] * params["n_folds"]
    folds = [
        joblib.load(test_data_dir / "train" / "models" / f"cv_results_{i}.pkl")
        for i in range(n_models)
    ]
    assert all(isinstance(f["estimator"], Pipeline) for f in folds)

    for repeat in range(params["n_repeats"]):
        own = [f for f in folds if f["repeat"] == repeat]
        tests = np.concatenate([f["indices"]["test"] for f in own])
        assert sorted(tests) == list(range(len(X)))
        for f in own:
            idx = f["indices"]
            assert not set(idx["test"]) & (set(idx["train"]) | set(idx["validate"]))
            assert not set(idx["train"]) & set(idx["validate"])
