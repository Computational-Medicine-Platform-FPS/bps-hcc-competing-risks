import pandas as pd
import polars as pl
import pytest

from src.set_history import filter_history


def test_basic_filtering():
    """
    Test if records after horizon or before history are
    actually removed.
    """
    # Create test data
    df = pl.DataFrame(
        {
            "days_to_index": [-50, -10, -5, 0, 5, 10, 50],
            "person_id": [1, 1, 1, 1, 1, 1, 1],
            "type_concept_id": [1, 1, 1, 1, 1, 1, 1],
        }
    )

    horizon = 4
    history = 30

    result = filter_history(df, horizon, history, [])

    expected_days = [5, 10]
    assert sorted(result["days_to_index"].to_list()) == expected_days


def test_static_type_concepts_preserved():
    """
    Test that static type concepts are kept correctly.
    They should be eliminated after horizon but kept before history
    """
    df = pl.DataFrame(
        {
            "days_to_index": [-50, -10, -5, 0, 5, 10, 50, 100],
            "person_id": [1, 1, 1, 1, 1, 1, 1, 1],
            "type_concept_id": [2, 1, 1, 1, 1, 1, 1, 2],
        }
    )

    horizon = 4
    history = 30
    static_types = [2]

    result = filter_history(df, horizon, history, static_types)

    # At time -50 there's a static record, but it is after horizon, discarded
    # At time 100 there's a static recods, since it is before history, it is kept
    expected_days = [5, 10, 100]
    assert sorted(result["days_to_index"].to_list()) == expected_days


def test_empty_dataframe():
    """Test with empty dataframe"""
    df = pl.DataFrame(
        {
            "days_to_index": [],
            "person_id": [],
            "type_concept_id": [],
        }
    )

    result = filter_history(df, 4, 30, [])

    assert len(result) == 0


def test_missing_days_to_index_column():
    """Test assertion error when days_to_index column is missing"""
    df = pl.DataFrame(
        {
            "person_id": [],
            "type_concept_id": [],
        }
    )

    with pytest.raises(AssertionError):
        filter_history(df, 4, 30, [])


def test_edge_case_exact_boundaries():
    """Test records exactly at horizon and history boundaries"""
    df = pl.DataFrame(
        {
            "days_to_index": [-5, 0, 5],
            "person_id": [1, 1, 1],
            "type_concept_id": [1, 1, 1],
        }
    )

    horizon = 0
    history = 5

    result = filter_history(df, horizon, history, [])

    # Should keep 0 (at boundary) and 5 (at horizon)
    expected_days = [0, 5]
    assert sorted(result["days_to_index"].to_list()) == expected_days
