from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from src.initial_clean import get_patients_with_hcc_without_cirrhosis


# This should point to where to mock function is USED, not defined
@patch("src.initial_clean.read_raw_table")
def test_returns_patients_with_hcc_but_no_cirrhosis(mock_read_table):
    """Test that function returns patients who have HCC but no cirrhosis."""
    # Mock data: patient 1 has HCC only, patient 2 has both, patient 3 has cirrhosis only
    mock_data = pl.DataFrame(
        {
            "person_id": [1, 1, 2, 2, 3],
            "condition_source_value": ["C22.0", "Z99.9", "C22.0", "K74.0", "K74.0"],
        }
    )
    mock_read_table.return_value = mock_data

    codes_to_remove = get_patients_with_hcc_without_cirrhosis()

    assert codes_to_remove[0] == [1]  # Only patient 1 has HCC without cirrhosis


@patch("src.initial_clean.read_raw_table")
def test_returns_empty_when_all_hcc_patients_have_cirrhosis(mock_read_table):
    """Test that function returns empty list when all HCC patients also have cirrhosis."""
    mock_data = pl.DataFrame(
        {
            "person_id": [1, 1, 2, 2],
            "condition_source_value": ["C22.0", "K74.0", "C22.0", "K70.30"],
        }
    )
    mock_read_table.return_value = mock_data

    codes_to_remove = get_patients_with_hcc_without_cirrhosis()

    assert codes_to_remove[0] == []


@patch("src.initial_clean.read_raw_table")
def test_returns_empty_when_no_hcc_patients(mock_read_table):
    """Test that function returns empty list when no patients have HCC."""
    mock_data = pl.DataFrame(
        {"person_id": [1, 2, 3], "condition_source_value": ["K74.0", "K70.31", "Z99.9"]}
    )
    mock_read_table.return_value = mock_data

    codes_to_remove = get_patients_with_hcc_without_cirrhosis()

    assert codes_to_remove[0] == []


@patch("src.initial_clean.read_raw_table")
def test_handles_multiple_patients_with_hcc_without_cirrhosis(mock_read_table):
    """Test that function correctly identifies multiple patients with HCC but no cirrhosis."""
    mock_data = pl.DataFrame(
        {
            "person_id": [1, 2, 3, 3, 4, 4],
            "condition_source_value": [
                "C22.0",
                "C22.0",
                "C22.0",
                "K74.0",
                "C22.0",
                "Z99.9",
            ],
        }
    )
    mock_read_table.return_value = mock_data

    codes_to_remove = get_patients_with_hcc_without_cirrhosis()

    assert sorted(codes_to_remove[0]) == [
        1,
        2,
        4,
    ]  # Patients 1, 2, and 4 have HCC without cirrhosis
