from unittest.mock import patch

import pandas as pd
import polars as pl
import pytest

from src.featurization.condition import flag_icd10cm_groups

# --- Fixtures ---


@pytest.fixture
def mock_conditions():
    return pl.DataFrame(
        {
            "person_id": [1, 1, 2, 3],
            "source_condition_concept_id": ["I10", "J45", "I10", "E11"],
            "condition_type_concept_id": [32020, 32020, 38000245, 32020],
        }
    )


@pytest.fixture
def mock_concept():
    return pl.DataFrame({"concept_id": [], "concept_name": []})


@pytest.fixture
def mock_mapped_conditions():
    """Post-mapping DataFrame with icd10_group column."""
    return pl.DataFrame(
        {
            "person_id": [1, 1, 2, 3],
            "icd10_group": ["IX", "X", "IX", "IV"],
        }
    )


# --- Helpers ---


def run_function(mock_cond, mock_mapped, **kwargs):
    with (
        patch(
            "src.featurization.condition._load_icd10cm_conditions",
            return_value=mock_cond,
        ),
        patch(
            "src.featurization.condition._map_icd10cm_to_group",
            return_value=mock_mapped,
        ),
        patch("polars.read_parquet", return_value=pl.DataFrame()),
    ):
        return flag_icd10cm_groups(**kwargs)


# --- Tests ---


def test_returns_dataframe(mock_conditions, mock_mapped_conditions):
    result = run_function(mock_conditions, mock_mapped_conditions)
    assert isinstance(result, pd.DataFrame)


def test_person_id_is_index_or_column(mock_conditions, mock_mapped_conditions):
    result = run_function(mock_conditions, mock_mapped_conditions)
    assert "person_id" in result.columns or result.index.name == "person_id"


def test_wide_format_presence_flags(mock_conditions, mock_mapped_conditions):
    result = run_function(mock_conditions, mock_mapped_conditions)
    # ICD group codes become columns
    assert "IX" in result.columns
    assert "X" in result.columns


def test_flag_values_are_binary(mock_conditions, mock_mapped_conditions):
    result = run_function(mock_conditions, mock_mapped_conditions)
    flag_cols = [c for c in result.columns if c != "person_id"]
    assert set(result[flag_cols].values.flatten()).issubset({0, 1})


def test_absent_group_filled_with_zero(mock_conditions, mock_mapped_conditions):
    result = run_function(mock_conditions, mock_mapped_conditions)
    # person_id=3 has only group IV, so IX should be 0
    row = result[result["person_id"] == 3]
    assert row["IX"].values[0] == 0


def test_prefix_applied_to_columns(mock_conditions, mock_mapped_conditions):
    result = run_function(mock_conditions, mock_mapped_conditions, prefix="dx_")
    flag_cols = [c for c in result.columns if c != "person_id"]
    assert all(c.startswith("dx_") for c in flag_cols)


def test_prefix_not_applied_to_person_id(mock_conditions, mock_mapped_conditions):
    result = run_function(mock_conditions, mock_mapped_conditions, prefix="dx_")
    assert "person_id" in result.columns
    assert "dx_person_id" not in result.columns


def test_no_duplicate_person_group_pairs(mock_conditions, mock_mapped_conditions):
    # person_id=1 appears twice with IX — should still be flagged once (value=1)
    result = run_function(mock_conditions, mock_mapped_conditions)
    row = result[result["person_id"] == 1]
    assert row["IX"].values[0] == 1


def test_excluded_type_concepts_passed_through(mock_conditions, mock_mapped_conditions):
    with (
        patch(
            "src.featurization.condition._load_icd10cm_conditions",
            return_value=mock_conditions,
        ) as mock_load,
        patch(
            "src.featurization.condition._map_icd10cm_to_group",
            return_value=mock_mapped_conditions,
        ),
        patch("polars.read_parquet", return_value=pl.DataFrame()),
    ):
        flag_icd10cm_groups(excluded_type_concepts=[32020])
        mock_load.assert_called_once_with("data/history/", [32020], None)


def test_included_type_concepts_passed_through(mock_conditions, mock_mapped_conditions):
    with (
        patch(
            "src.featurization.condition._load_icd10cm_conditions",
            return_value=mock_conditions,
        ) as mock_load,
        patch(
            "src.featurization.condition._map_icd10cm_to_group",
            return_value=mock_mapped_conditions,
        ),
        patch("polars.read_parquet", return_value=pl.DataFrame()),
    ):
        flag_icd10cm_groups(included_type_concepts=[38000245])
        mock_load.assert_called_once_with("data/history/", None, [38000245])


def test_empty_conditions_returns_empty_dataframe():
    empty = pl.DataFrame({"person_id": [], "icd10_group": []})
    with (
        patch(
            "src.featurization.condition._load_icd10cm_conditions", return_value=empty
        ),
        patch("src.featurization.condition._map_icd10cm_to_group", return_value=empty),
        patch("polars.read_parquet", return_value=pl.DataFrame()),
    ):
        result = flag_icd10cm_groups()
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


def test_groups_to_keep_drops_columns_but_keeps_patients(
    mock_conditions, mock_mapped_conditions
):
    result = run_function(
        mock_conditions, mock_mapped_conditions, groups_to_keep=["IX", "XX"]
    )
    # Patient 3 has only group IV: kept as 0, not dropped; XX is absent.
    assert sorted(result.columns) == ["IX", "person_id"]
    assert result.set_index("person_id")["IX"].to_dict() == {1: 1, 2: 1, 3: 0}


def test_cm_only_categories_get_the_who_block_of_the_same_condition():
    from src.featurization.condition import _map_icd10cm_to_group

    class WhoBlocks:
        """What icdmappings 0.5.0 (the pipeline's) returns: WHO blocks, no
        block for an ICD-10-CM-only category."""

        def map(self, codes, source, target):
            who = {"E11.9": "E10-E14", "K70.30": "K70-K77"}
            return [who.get(c) for c in codes]

    cond = pl.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "condition_source_value": ["E08.9", "E11.9", "Z68.41", "K70.30"],
        }
    )
    out = _map_icd10cm_to_group(
        cond, groups_to_separate=["K70-K77"], mapper=WhoBlocks()
    )
    assert out["icd10_group"].to_list() == ["E10-E14", "E10-E14", None, "K70"]
