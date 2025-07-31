import polars as pl
import pytest

# Import your actual functions - adjust the import path as needed
from src.utils.tables import (
    get_date_columns,
    getfilter_between_years,
    getfilter_type_concept,
)


def test_get_date_columns_omop_format():
    """Test get_date_columns function with OMOP format (start/end date columns)"""
    # Create test data
    df = pl.DataFrame(
        {
            "person_id": [1, 2, 3],
            "condition_start_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
            "condition_end_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
            "condition_type_concept_id": [1, 1, 1],
        }
    )

    start_col, end_col = get_date_columns(df)

    assert start_col == "condition_start_date"
    assert end_col == "condition_end_date"


def test_get_date_columns_no_date_columns():
    """Test get_date_columns raises error when no date columns found"""
    df = pl.DataFrame(
        {
            "person_id": [1, 2, 3],
            "condition_type_concept_id": [1, 1, 1],
        }
    )

    with pytest.raises(IndexError, match="Date columns not found"):
        get_date_columns(df)


def test_get_date_cond_year_boundary_logic():
    """Test the exact year boundary logic in get_date_cond"""
    df = pl.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "condition_start_date": [
                "2020-01-01",
                "2021-12-30",
                "2019-12-31",
                "2021-12-31",
            ],
            "condition_end_date": [
                "2020-01-02",
                "2021-12-31",
                "2020-01-01",
                "2022-01-01",
            ],
            "condition_type_concept_id": [1, 1, 1, 1],
        }
    ).select(
        pl.col("person_id"),
        pl.col("condition_start_date").str.to_datetime("%Y-%m-%d"),
        pl.col("condition_end_date").str.to_datetime("%Y-%m-%d"),
        pl.col("condition_type_concept_id"),
    )

    condition = getfilter_between_years(df, "2020", "2021")

    # Only ids 2 and 3 verify start_date and end_date
    assert df.filter(condition)["person_id"].to_list() == [1, 2]


def test_get_type_concept_cond_function():
    """Test get_type_concept_cond function works correctly"""
    df = pl.DataFrame(
        {
            "person_id": [1, 2, 3],
            "condition_start_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
            "condition_end_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
            "condition_type_concept_id": [1, 2, 2],
        }
    )

    protected_ids = [1]
    condition = getfilter_type_concept(df, protected_ids)

    # Should match records with drug_type_concept_id 100 or 300
    expected_matching_persons = [1]

    assert df.filter(condition)["person_id"].to_list() == expected_matching_persons


def test_get_type_concept_raise_error():
    """Test get_type_concept_cond function raises error when no type_concept column is found"""
    df = pl.DataFrame(
        {
            "person_id": [1, 2, 3],
            "condition_start_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
            "condition_end_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
        }
    )

    protected_ids = [1]

    with pytest.raises(IndexError, match="`type_concept_id` column not found."):
        getfilter_type_concept(df, protected_ids)
