import pandas as pd
import polars as pl
import pytest

# Import your actual functions - adjust the import path as needed
from src.utils.tables import (
    add_concept_name_column,
    get_date_columns,
    getfilter_between_start_end,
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

    condition = getfilter_between_start_end(df, "2020-01-01", "2021-12-31")

    # Person 1 and person 2 are stricly inside
    # Person 3 has end_date inside, but the start_date is outside. Discarded
    # Person 4 has start_date inside, but the end_date is outside. Inside
    assert df.filter(condition)["person_id"].to_list() == [1, 2, 4]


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


def test_add_concept_name_basic_functionality():
    """Test basic functionality with pandas input and output."""
    # Sample data
    df = pd.DataFrame(
        {
            "patient_id": [1, 2, 3],
            "condition_concept_id": [101, 102, 101],
            "visit_date": ["2023-01-01", "2023-01-02", "2023-01-03"],
        }
    )

    concept = pd.DataFrame(
        {
            "concept_id": [101, 102, 103],
            "concept_name": ["Hypertension", "Diabetes", "Asthma"],
        }
    )

    result = add_concept_name_column(df, "condition_concept_id", concept)

    # Assertions
    assert isinstance(result, pd.DataFrame)
    assert "condition_concept_name" in result.columns
    assert len(result) == 3
    assert result["condition_concept_name"].tolist() == [
        "Hypertension",
        "Diabetes",
        "Hypertension",
    ]

    # Check that original columns are preserved
    assert "patient_id" in result.columns
    assert "condition_concept_id" in result.columns
    assert "visit_date" in result.columns


def test_mixed_dataframe_types_and_output_formats():
    """Test different combinations of input types and output formats."""
    # Polars input data
    df = pl.DataFrame({"drug_concept_id": [201, 202, 203], "dosage": [10, 20, 15]})

    # Pandas concept data
    concept = pd.DataFrame(
        {
            "concept_id": [201, 202, 203, 204],
            "concept_name": ["Aspirin", "Ibuprofen", "Acetaminophen", "Warfarin"],
        }
    )

    # Test polars output
    result_polars = add_concept_name_column(
        df, "drug_concept_id", concept, output_frame="polars"
    )
    assert isinstance(result_polars, pl.DataFrame)
    assert "drug_concept_name" in result_polars.columns
    assert result_polars["drug_concept_name"].to_list() == [
        "Aspirin",
        "Ibuprofen",
        "Acetaminophen",
    ]

    # Test pandas output (default)
    result_pandas = add_concept_name_column(df, "drug_concept_id", concept)
    assert isinstance(result_pandas, pd.DataFrame)
    assert "drug_concept_name" in result_pandas.columns


def test_error_cases_and_edge_cases():
    """Test error handling and edge cases."""
    df = pd.DataFrame(
        {
            "patient_id": [1, 2],
            "measurement_concept_id": [301, 999],  # 999 won't have a match
        }
    )

    concept = pd.DataFrame(
        {"concept_id": [301, 302], "concept_name": ["Weight", "Height"]}
    )

    # Test invalid concept_id column name
    with pytest.raises(ValueError, match="is not a valid concept_id column"):
        add_concept_name_column(df, "invalid_column", concept)

    # Test invalid output_frame
    with pytest.raises(ValueError, match="not supported"):
        add_concept_name_column(
            df, "measurement_concept_id", concept, output_frame="invalid"
        )

    # Test left join behavior (missing concept should result in null)
    result = add_concept_name_column(df, "measurement_concept_id", concept)
    assert result["measurement_concept_name"].isna().sum() == 1  # One missing match
    assert result.loc[0, "measurement_concept_name"] == "Weight"
    assert pd.isna(
        result.loc[1, "measurement_concept_name"]
    )  # Missing match should be NaN


def test_realistic_scenario():
    """Test with more realistic healthcare data scenario."""
    # Patient conditions data
    patient_data = pd.DataFrame(
        {
            "patient_id": [1001, 1001, 1002, 1003],
            "condition_concept_id": [4329847, 201826, 4329847, 316866],
            "condition_start_date": [
                "2023-01-15",
                "2023-02-10",
                "2023-01-20",
                "2023-03-05",
            ],
        }
    )

    # OMOP concept reference
    omop_concepts = pd.DataFrame(
        {
            "concept_id": [4329847, 201826, 316866, 140168],
            "concept_name": [
                "Myocardial infarction",
                "Type 2 diabetes mellitus",
                "Hypertensive disorder",
                "Pneumonia",
            ],
        }
    )

    result = add_concept_name_column(
        patient_data, "condition_concept_id", omop_concepts
    )

    # Verify results
    expected_names = [
        "Myocardial infarction",
        "Type 2 diabetes mellitus",
        "Myocardial infarction",
        "Hypertensive disorder",
    ]
    assert result["condition_concept_name"].tolist() == expected_names
    assert len(result) == 4
