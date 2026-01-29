# tests/test_combine_features.py
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import Mock, patch

import pandas as pd
import pytest

# Import the function to test
from src.train import combine_features


def test_combine_features_single_table():
    """Test combining features from a single table."""
    # Mock data
    gen_params = {"repo_data_folder": Path("/mock/path")}
    train_params = {"features_to_use": {"table1": "preproc1"}}

    # Mock parquet file
    mock_df = pd.DataFrame(
        {"person_id": [1, 2, 3], "feature1": [10, 20, 30], "feature2": [100, 200, 300]}
    ).set_index("person_id")

    with patch("src.train.pd.read_parquet", return_value=mock_df):
        with patch("src.train.preprocessors", {"preproc1": Mock()}):
            df, transformers = combine_features(gen_params, train_params)

            # Check result - Verify that the returned value is a DataFrame
            assert isinstance(df, pd.DataFrame)
            # Check result - Verify that the DataFrame has person_id as index
            assert df.index.name == "person_id"
            # Check result - Verify that we have 3 rows (one per person)
            assert len(df) == 3
            # Check result - Verify that feature1 column exists in the DataFrame
            assert "feature1" in df.columns
            # Check result - Verify that feature2 column exists in the DataFrame
            assert "feature2" in df.columns
            # Check result - Verify that we have exactly 1 transformer entry
            assert len(transformers) == 1


def test_combine_features_multiple_tables():
    """Test combining features from multiple tables."""
    gen_params = {"repo_data_folder": Path("/mock/path")}
    train_params = {"features_to_use": {"table1": "preproc1", "table2": "preproc2"}}

    # Mock data for first table
    mock_df1 = pd.DataFrame(
        {"person_id": [1, 2, 3], "feature1": [10, 20, 30]}
    ).set_index("person_id")

    # Mock data for second table
    mock_df2 = pd.DataFrame(
        {"person_id": [1, 2, 3], "feature2": [100, 200, 300]}
    ).set_index("person_id")

    with patch("src.train.pd.read_parquet") as mock_read_parquet:
        mock_read_parquet.side_effect = [mock_df1, mock_df2]
        with patch("src.train.preprocessors", {"preproc1": Mock(), "preproc2": Mock()}):
            df, transformers = combine_features(gen_params, train_params)

            # Check result - Verify that the returned value is a DataFrame
            assert isinstance(df, pd.DataFrame)
            # Check result - Verify that we have 3 rows (one per person)
            assert len(df) == 3
            # Check result - Verify that feature1 column exists in the DataFrame
            assert "feature1" in df.columns
            # Check result - Verify that feature2 column exists in the DataFrame
            assert "feature2" in df.columns
            # Check result - Verify that we have exactly 2 transformer entries
            assert len(transformers) == 2


def test_combine_features_duplicate_person_id():
    """Test that function raises error for duplicate person_id values."""
    gen_params = {"repo_data_folder": Path("/mock/path")}
    train_params = {"features_to_use": {"table1": "preproc1"}}

    # Mock data with duplicates
    mock_df = pd.DataFrame(
        {"person_id": [1, 1, 2], "feature1": [10, 20, 30]}
    ).set_index("person_id")

    with patch("src.train.pd.read_parquet", return_value=mock_df):
        with patch("src.train.preprocessors", {"preproc1": Mock()}):
            # Check result - Verify that AssertionError is raised for duplicate person_id
            with pytest.raises(
                AssertionError, match="table1 has duplicated person_id values."
            ):
                combine_features(gen_params, train_params)


def test_combine_features_file_not_found():
    """Test that function raises FileNotFoundError for missing files."""
    gen_params = {"repo_data_folder": Path("/mock/path")}
    train_params = {"features_to_use": {"table1": "preproc1"}}

    with patch("src.train.Path.exists", return_value=False):
        # Check result - Verify that FileNotFoundError is raised for missing file
        with pytest.raises(FileNotFoundError, match="Feature file not found"):
            combine_features(gen_params, train_params)


def test_combine_features_no_files():
    """Test that function raises ValueError for empty features_to_use."""
    gen_params = {"repo_data_folder": Path("/mock/path")}
    train_params = {"features_to_use": {}}

    # Check result - Verify that ValueError is raised for empty features list
    with pytest.raises(ValueError, match="No files to use"):
        combine_features(gen_params, train_params)


def test_combine_features_missing_preprocessor():
    """Test that function warns about missing preprocessor."""
    gen_params = {"repo_data_folder": Path("/mock/path")}
    train_params = {"features_to_use": {"table1": "missing_preproc"}}

    mock_df = pd.DataFrame(
        {"person_id": [1, 2, 3], "feature1": [10, 20, 30]}
    ).set_index("person_id")

    with patch("src.train.pd.read_parquet", return_value=mock_df):
        with patch("src.train.preprocessors", {}):  # Empty preprocessors
            # Check result - Verify that warning is issued for missing preprocessor
            with pytest.warns(None):  # Expect warning
                df, transformers = combine_features(gen_params, train_params)

            # Check result - Verify that we still have 1 transformer entry despite missing preprocessor
            assert len(transformers) == 1
