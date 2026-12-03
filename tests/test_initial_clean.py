from unittest.mock import patch

import polars as pl
import pytest

from src.initial_clean import get_patients_with_hcc_without_cirrhosis

ICD9_CONCEPT = 900


def tables(person_id, codes, icd9=None):
    """read_raw_table stand-in: the conditions, with the records flagged in
    icd9 coded in ICD-9-CM, and a CONCEPT table naming that vocabulary."""
    icd9 = icd9 or [False] * len(codes)
    data = {
        "CONDITION_OCCURRENCE": pl.DataFrame(
            {
                "person_id": person_id,
                "condition_source_value": codes,
                "condition_source_concept_id": [ICD9_CONCEPT if i else 1 for i in icd9],
            }
        ),
        "CONCEPT": pl.DataFrame(
            {"concept_id": [ICD9_CONCEPT, 1], "vocabulary_id": ["ICD9CM", "ICD10CM"]}
        ),
    }
    return lambda name, output_frame="polars": data[name]


@pytest.mark.parametrize(
    "person_id, codes, expected",
    [
        # 1 has HCC only, 2 both, 3 cirrhosis only
        ([1, 1, 2, 2, 3], ["C22.0", "Z99.9", "C22.0", "K74.0", "K74.0"], [1]),
        ([1, 1, 2, 2], ["C22.0", "K74.0", "C22.0", "K70.30"], []),
        ([1, 2, 3], ["K74.0", "K70.31", "Z99.9"], []),
        (
            [1, 2, 3, 3, 4, 4],
            ["C22.0", "C22.0", "C22.0", "K74.0", "C22.0", "Z99.9"],
            [1, 2, 4],
        ),
    ],
)
def test_hcc_without_cirrhosis(person_id, codes, expected):
    with patch("src.initial_clean.read_raw_table", tables(person_id, codes)):
        patients, column, _ = get_patients_with_hcc_without_cirrhosis()
    assert sorted(patients) == expected
    assert column == "person_id"


def test_icd9_cirrhosis_counts():
    """A cirrhosis coded in ICD-9-CM (571.2, alcoholic cirrhosis) keeps an HCC
    patient in the cohort."""
    reader = tables([1, 1, 2], ["C22.0", "5712", "C22.0"], icd9=[False, True, False])
    with patch("src.initial_clean.read_raw_table", reader):
        patients, _, _ = get_patients_with_hcc_without_cirrhosis()
    assert patients == [2]
