import pandas as pd
import polars as pl
import pytest

from src.set_population import filter_population


def test_removing_before_start_year():
    """
    Test if records before start_year are removed.
    """
    # Create test data
    df = pl.DataFrame(
        {
            "person_id": [1, 2],
            "condition_start_date": ["2020-01-01", "2021-01-01"],
            "condition_end_date": ["2020-01-01", "2021-01-01"],
            "condition_type_concept_id": [1, 1],
        }
    ).select(
        pl.col("person_id"),
        pl.col("condition_start_date").str.to_datetime("%Y-%m-%d"),
        pl.col("condition_end_date").str.to_datetime("%Y-%m-%d"),
        pl.col("condition_type_concept_id"),
    )

    start_year = "2021"  # As str because it comes from a yaml
    end_year = "2022"  # As str because it comes from a yaml

    result = filter_population(df, start_year, end_year, [])

    # Only person 2 has a valid record
    expected_person_id = [2]
    assert sorted(result["person_id"].to_list()) == expected_person_id


def test_removing_after_end_year():
    """
    Test if records after end_year are removed.
    """
    # Create test data
    df = pl.DataFrame(
        {
            "person_id": [1, 2],
            "condition_start_date": ["2020-01-01", "2021-01-01"],
            "condition_end_date": ["2020-01-01", "2021-01-01"],
            "condition_type_concept_id": [1, 1],
        }
    ).select(
        pl.col("person_id"),
        pl.col("condition_start_date").str.to_datetime("%Y-%m-%d"),
        pl.col("condition_end_date").str.to_datetime("%Y-%m-%d"),
        pl.col("condition_type_concept_id"),
    )

    start_year = "2019"  # As str because it comes from a yaml
    end_year = "2020"  # As str because it comes from a yaml

    result = filter_population(df, start_year, end_year, [])

    # Only person 1 has a valid record
    expected_person_id = [1]
    assert sorted(result["person_id"].to_list()) == expected_person_id


def test_static_type_concepts_preserved():
    """
    Test that static type concepts are kept correctly.
    They should be eliminated after end_year but kept before start_year
    """
    # Create test data
    df = pl.DataFrame(
        {
            "person_id": [1, 2, 3],
            "condition_start_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
            "condition_end_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
            "condition_type_concept_id": [1, 1, 1],
        }
    ).select(
        pl.col("person_id"),
        pl.col("condition_start_date").str.to_datetime("%Y-%m-%d"),
        pl.col("condition_end_date").str.to_datetime("%Y-%m-%d"),
        pl.col("condition_type_concept_id"),
    )

    start_year = "2020"  # As str because it comes from a yaml
    end_year = "2020"  # As str because it comes from a yaml
    static_type_concept = [1]

    result = filter_population(df, start_year, end_year, static_type_concept)

    # Only person 1 (before but static) and person 2 (within history) have a valid records
    expected_person_id = [1, 2]
    assert sorted(result["person_id"].to_list()) == expected_person_id


def test_empty_dataframe():
    """Test with empty dataframe"""
    df = pl.DataFrame(
        {
            "person_id": [],
            "condition_start_date": [],
            "condition_end_date": [],
            "condition_type_concept_id": [],
        }
    )

    start_year = "2020"  # As str because it comes from a yaml
    end_year = "2020"  # As str because it comes from a yaml
    static_type_concept = []

    result = filter_population(df, start_year, end_year, static_type_concept)

    assert len(result) == 0


def test_edge_case_exact_boundaries():
    """Test records exactly at end of start of start_year or end of end_year"""
    # Create test data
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

    start_year = "2020"  # As str because it comes from a yaml
    end_year = "2021"  # As str because it comes from a yaml
    static_type_concept = []

    result = filter_population(df, start_year, end_year, static_type_concept)

    # Person 1 and person 2 are stricly inside
    # Person 3 has end_date inside, but the start_date is outside. Discarded
    # Person 4 has start_date inside, but the end_date is outside. Discarded
    expected_person_id = [1, 2]
    assert sorted(result["person_id"].to_list()) == expected_person_id
