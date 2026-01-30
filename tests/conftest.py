# %%
import datetime

import numpy as np
import polars as pl
import pytest
import yaml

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
