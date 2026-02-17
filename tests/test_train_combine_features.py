# tests/test_combine_features.py
import os
import pathlib
from typing import Any, Dict, List, Tuple
from unittest.mock import Mock, patch

import pandas as pd
import pytest

# Import the function to test
from src.train import combine_features
from src.utils.files import read_params


def test_combine_features_single_table(test_data_dir, sample_sociodemo_age):
    """Test combining features from a single table."""
    # Mock data
    gen_params = {"repo_data_folder": f"{test_data_dir}/"}
    train_params = {"features_to_use": {"sociodemo_age": "sociodemo_age_prep"}}

    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_features = repo_data_folder / "features/"

    # Mock the Path.exists method to return True
    with patch.object(pathlib.Path, "exists", return_value=True):
        df, transformers = combine_features(input_dir_features, train_params)

    # Check result - Verify that the returned value is a DataFrame
    assert isinstance(df, pd.DataFrame)
    # Check result - Verify that the DataFrame has person_id as index
    assert df.index.name == "person_id"
    # Check result - Verify that we have 50 rows
    assert len(df) == 50
    # Check result - Verify that features column exists in the DataFrame
    assert "age_at_index_days" in df.columns
    # Check result - Verify that we have exactly 2 transformer entry
    assert len(transformers) == 1


def test_combine_features_multiple_tables(
    test_data_dir, sample_sociodemo_age, sample_sociodemo_cat
):
    """Test combining features from multiple tables."""
    # Mock data
    gen_params = {"repo_data_folder": f"{test_data_dir}/"}
    train_params = {
        "features_to_use": {
            "sociodemo_age": "sociodemo_age_prep",
            "sociodemo_cat": "sociodemo_cat_prep",
        }
    }

    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_features = repo_data_folder / "features/"

    df, transformers = combine_features(input_dir_features, train_params)

    # Check result - Verify that the returned value is a DataFrame
    assert isinstance(df, pd.DataFrame)
    # Check result - Verify that the DataFrame has person_id as index
    assert df.index.name == "person_id"
    # Check result - Verify that we have 50 rows
    assert len(df) == 50
    # Check result - Verify that features column exists in the DataFrame
    assert "age_at_index_days" in df.columns
    assert "gender_concept_id" in df.columns
    assert "location_source_value" in df.columns
    # Check result - Verify that we have exactly 2 transformer entry
    assert len(transformers) == 2


def test_combine_features_duplicate_person_id():
    """Test that function raises error for duplicate person_id values."""
    gen_params = {"repo_data_folder": pathlib.Path("/mock/path")}
    train_params = {"features_to_use": {"table1": "preproc1"}}

    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_features = repo_data_folder / "features/"

    # Mock data with duplicates
    mock_df = pd.DataFrame({"person_id": [1, 1, 2], "feature1": [10, 20, 30]})

    with patch("src.train.pd.read_parquet", return_value=mock_df):
        # Mock the Path.exists method to return True
        with patch.object(pathlib.Path, "exists", return_value=True):
            with pytest.raises(AssertionError, match="has duplicated person_id values"):
                combine_features(input_dir_features, train_params)


def test_combine_features_file_not_found():
    """Test that function raises FileNotFoundError for missing files."""
    gen_params = {"repo_data_folder": pathlib.Path("/mock/path")}
    train_params = {"features_to_use": {"table1": "preproc1"}}

    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_features = repo_data_folder / "features/"

    # Mock the Path.exists method to return True
    with patch.object(pathlib.Path, "exists", return_value=True):
        # Check result - Verify that FileNotFoundError is raised for missing file
        with pytest.raises(FileNotFoundError):
            combine_features(input_dir_features, train_params)


def test_combine_features_no_files():
    """Test that function raises ValueError for empty features_to_use."""
    gen_params = {"repo_data_folder": pathlib.Path("/mock/path")}
    train_params = {"features_to_use": {}}

    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_features = repo_data_folder / "features/"

    # Check result - Verify that ValueError is raised for empty features list
    with pytest.raises(ValueError):
        combine_features(input_dir_features, train_params)
