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
    for folder in ["history", "features", "train"]:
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
            "repo_data_folder": f"{test_data_dir}/",
            "random_state": 42,
        },
        "set_history_params": {
            "horizon": 180,
            "history": 365,
        },
        "train_params": {
            "n_repeats": 2,
            "n_folds": 2,
            "validate_size": 0.2,
            "train_with_class_weight": True,
            "features_to_use": {
                "sociodemo_age": "sociodemo_age_prep",
                "sociodemo_gender": "sociodemo_gender_prep",
            },
            "feature_selection": {},
            "model": {
                "name": "ebm",
                "params": {"interactions": 0, "outer_bags": 2, "max_rounds": 50},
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

    file_path = test_data_dir / "history" / "outcome.parquet"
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
def sample_sociodemo_gender(test_data_dir):
    """Create sample sociodemo_gender.parquet: the Male flag, half the patients."""
    person_id = pl.arange(0, N_PATIENTS, eager=True)
    male = (rng.random(N_PATIENTS) < 0.50).astype(int)
    df = pl.DataFrame({"person_id": person_id, "Male": male})

    file_path = test_data_dir / "features" / "sociodemo_gender.parquet"
    df.write_parquet(file_path)
    return file_path
