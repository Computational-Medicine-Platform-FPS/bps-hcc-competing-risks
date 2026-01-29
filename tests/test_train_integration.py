# %%
import datetime
import os
import pathlib

import joblib
import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.train import main
from src.utils.files import read_params

# %%
# Create a random generator with a seed
rng = np.random.default_rng(42)
# Parameters
N_PATIENTS = 50
START_DATE_OUTCOME = datetime.datetime(2023, 1, 1)
END_DATE_OUTCOME = datetime.datetime(2024, 12, 31)


# %%
@pytest.fixture
def test_data_dir(tmp_path):
    """Create a temporary directory structure for testing."""
    for folder in ["population_clean", "features", "train"]:
        foder_dir = tmp_path / folder
        foder_dir.mkdir()
    return tmp_path


# %%
@pytest.fixture
def sample_params_file(test_data_dir):
    """Create a sample parameters file."""
    params = {
        "general_params": {
            "remote_raw_data_folders": "remote_raw_data_folders",
            "remote_raw_bps_data_folders": "remote_raw_bps_data_folders",
            "repo_data_folder": f"{test_data_dir}/",
            "random_state": 42,
        },
        "set_history_params": {
            "horizon": 180,
            "history": 365,
        },
        "train_params": {
            "fpr_target": 0.1,
            "n_repeats": 1,
            "test_size": 0.2,
            "calib_size": 0.2,
            "features_to_use": {
                "sociodemo_age": "sociodemo_age_prep",
                "sociodemo_cat": "sociodemo_cat_prep",
            },
            "feature_selection": {},
            "model": {
                "name": "lrcv",
                "params": {},
            },
        },
    }

    params_file = test_data_dir / "params.yaml"
    with open(params_file, "w", encoding="utf-8") as f:
        yaml.dump(params, f)

    return params_file


# %%
@pytest.fixture
def sample_outcome(test_data_dir):
    """Create sample outcome.parquet file."""

    # Generate person_id
    person_id = pl.arange(0, N_PATIENTS, eager=True)

    # Generate random dates
    start_date = np.datetime64(START_DATE_OUTCOME)
    date_range = (END_DATE_OUTCOME - START_DATE_OUTCOME).days

    # Generate random dates entirely in numpy
    random_days = rng.integers(0, date_range, size=N_PATIENTS)
    random_dates = start_date + random_days.astype("timedelta64[D]")

    # Generate outcome column (20% ones, 80% zeros)
    outcome = [1 if rng.random() < 0.20 else 0 for _ in range(N_PATIENTS)]

    # Create DataFrame
    df = pl.DataFrame(
        {"person_id": person_id, "index_date": random_dates, "outcome": outcome}
    )

    file_path = test_data_dir / "population_clean" / "outcome.parquet"
    df.write_parquet(file_path)
    return file_path


# %%
@pytest.fixture
def sample_sociodemo_age(test_data_dir):
    """Create sample input parquet file with numeric values."""

    # Generate person_id
    person_id = pl.arange(0, N_PATIENTS, eager=True)
    mean = 20000
    std_dev = 5000

    # Generate random age_at_index_days
    df = pl.DataFrame(
        {
            "person_id": person_id,
            "age_at_index_days": pl.Series(rng.normal(mean, std_dev, N_PATIENTS)),
        }
    )

    file_path = test_data_dir / "features" / "sociodemo_age.parquet"
    df.write_parquet(file_path)
    return file_path


# %%
@pytest.fixture
def sample_sociodemo_cat(test_data_dir):
    """Create sample input parquet file with numeric values."""

    # Generate person_id
    person_id = pl.arange(0, N_PATIENTS, eager=True)

    # Generate gender column (50% 8507, 50% 8532)
    gender = [8532 if rng.random() < 0.50 else 8507 for _ in range(N_PATIENTS)]

    # Generate a random location
    location = rng.choice(
        ["DI_Sevilla", "DI_Granada", "DI_Huelva", "DI_Cordoba"], size=N_PATIENTS
    )

    # Generate random age_at_index_days
    df = pl.DataFrame(
        {
            "person_id": person_id,
            "gender_concept_id": gender,
            "location_source_value": location,
        }
    )

    file_path = test_data_dir / "features" / "sociodemo_cat.parquet"
    df.write_parquet(file_path)
    return file_path


# %%
@pytest.mark.integration
def test_full_processing(
    test_data_dir,
    sample_params_file,
    sample_outcome,
    sample_sociodemo_age,
    sample_sociodemo_cat,
):
    """Test a 'simple' run of train.py"""
    # Create params
    params = read_params(sample_params_file)

    # Create output
    main(sample_params_file)
    outcome = pd.read_parquet(test_data_dir / "population_clean" / "outcome.parquet")
    data_table = pd.read_parquet(test_data_dir / "train" / "data.parquet")
    cv_results = joblib.load(test_data_dir / "train" / "cv_results.pkl")

    # General verifications
    assert data_table is not None
    assert len(data_table) > 0
    assert cv_results is not None

    # Check the estimator
    assert "estimator" in cv_results
    assert len(cv_results["estimator"]) == params["train_params"]["n_repeats"]
    assert all(isinstance(est, Pipeline) for est in cv_results["estimator"])

    # Check the indices
    assert all(
        [key in ["train", "calib", "test"] for key in cv_results["indices"].keys()]
    )

    # == Test the population ==
    # -- Retrieve the data after training --
    # Build full train data
    full_data = pd.merge(
        data_table,
        outcome[["outcome"]],
        left_index=True,
        right_index=True,
        how="inner",
    )
    y = full_data.reset_index().loc[:, ["outcome"]]
    X = full_data.reset_index().drop(["person_id", "outcome"], axis=1)

    # Define split number
    idx_split = 0

    # Get data splits
    train_idx = cv_results["indices"]["train"][idx_split]
    calib_idx = cv_results["indices"]["calib"][idx_split]
    test_idx = cv_results["indices"]["test"][idx_split]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_calib, y_calib = X.iloc[calib_idx], y.iloc[calib_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    # Get person_id
    X_train_f = X_train.reset_index().rename({"index": "person_id"}, axis=1)
    y_train_f = y_train.reset_index().rename({"index": "person_id"}, axis=1)
    X_calib_f = X_calib.reset_index().rename({"index": "person_id"}, axis=1)
    y_calib_f = y_calib.reset_index().rename({"index": "person_id"}, axis=1)
    X_test_f = X_test.reset_index().rename({"index": "person_id"}, axis=1)
    y_test_f = y_test.reset_index().rename({"index": "person_id"}, axis=1)

    # -- Recreate the data training --
    for fold_idx in range(params["train_params"]["n_repeats"]):
        # Split into train+calibration vs test
        train_calib_idx, test_idx = train_test_split(
            range(len(X)),
            test_size=params["train_params"]["test_size"],
            stratify=y,
            random_state=params["general_params"]["random_state"] + fold_idx,
        )
        X_train_calib, X_test = X.iloc[train_calib_idx], X.iloc[test_idx]
        y_train_calib, y_test = y.iloc[train_calib_idx], y.iloc[test_idx]

        # Further split train_calib into train and calibration
        # Use stratified split to maintain class balance
        train_idx, calib_idx = train_test_split(
            range(len(X_train_calib)),
            test_size=params["train_params"]["calib_size"],
            stratify=y_train_calib,
            random_state=params["general_params"]["random_state"] + fold_idx,
        )
        X_train, X_calib = X_train_calib.iloc[train_idx], X_train_calib.iloc[calib_idx]
        y_train, y_calib = y_train_calib.iloc[train_idx], y_train_calib.iloc[calib_idx]

        # Map calib and train indices back to original X
        original_calib_idx = [train_calib_idx[i] for i in calib_idx]
        original_train_idx = [train_calib_idx[i] for i in train_idx]

    # Get person_id
    X_train_i = X_train.reset_index().rename({"index": "person_id"}, axis=1)
    y_train_i = y_train.reset_index().rename({"index": "person_id"}, axis=1)
    X_calib_i = X_calib.reset_index().rename({"index": "person_id"}, axis=1)
    y_calib_i = y_calib.reset_index().rename({"index": "person_id"}, axis=1)
    X_test_i = X_test.reset_index().rename({"index": "person_id"}, axis=1)
    y_test_i = y_test.reset_index().rename({"index": "person_id"}, axis=1)

    pd.testing.assert_frame_equal(X_train_i, X_train_f)
    pd.testing.assert_frame_equal(y_train_i, y_train_f)
    pd.testing.assert_frame_equal(X_calib_i, X_calib_f)
    pd.testing.assert_frame_equal(y_calib_i, y_calib_f)
    pd.testing.assert_frame_equal(X_test_i, X_test_f)
    pd.testing.assert_frame_equal(y_test_i, y_test_f)
