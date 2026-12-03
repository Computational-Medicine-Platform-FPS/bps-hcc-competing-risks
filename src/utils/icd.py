"""
ICD-9-CM, in which BPS coded diagnoses until 2016, read as ICD-10-CM.

The OMOP export keeps those codes as condition_source_value, with source
concepts in the ICD9CM vocabulary, while every rule of the pipeline (cirrhosis,
previous cancer, THRI etiology, the condition features) matches ICD-10-CM
codes. Translated with the CMS General Equivalence Mappings, the ICD-9-CM
records pass through those rules unchanged.
"""

import polars as pl
from icdmappings import Mapper

# Cirrhosis, for the cohort (initial_clean, set_population) and the scores.
CIRRHOSIS_CODES = [
    "K70.30",
    "K70.31",
    "K71.7",
    "K74.0",
    "K74.00",
    "K74.01",
    "K74.02",
    "K74.1",
    "K74.2",
    "K74.3",
    "K74.4",
    "K74.5",
    "K74.60",
    "K74.69",
]


def translate_icd9(cond: pl.DataFrame, concept: pl.DataFrame) -> pl.DataFrame:
    """Condition records with each ICD-9-CM source value replaced by its
    ICD-10-CM equivalent (CMS General Equivalence Mappings, via icd-mappings),
    written as the ICD-10-CM records are, with a dot after the third character.
    ICD-9-CM records without an equivalent are dropped; all others are kept as
    they are."""
    icd9 = concept.filter(pl.col("vocabulary_id") == "ICD9CM")["concept_id"]
    is_icd9 = pl.col("condition_source_concept_id").is_in(icd9.implode())
    codes = (
        cond.filter(is_icd9)["condition_source_value"].drop_nulls().unique().to_list()
    )
    if not codes:
        return cond
    mapping = {
        code: icd10 if len(icd10) <= 3 else f"{icd10[:3]}.{icd10[3:]}"
        for code, icd10 in zip(
            codes, Mapper().map(codes, source="icd9", target="icd10"), strict=True
        )
        if icd10
    }
    return cond.with_columns(
        pl.when(is_icd9)
        .then(
            pl.col("condition_source_value").replace_strict(
                mapping, default=None, return_dtype=pl.String
            )
        )
        .otherwise(pl.col("condition_source_value"))
        .alias("condition_source_value")
    ).filter(~is_icd9 | pl.col("condition_source_value").is_not_null())


def cirrhosis_dates(cond: pl.DataFrame, concept: pl.DataFrame) -> pl.DataFrame:
    """The first cirrhosis record of each patient (CIRRHOSIS_CODES), ICD-9-CM
    included."""
    return (
        translate_icd9(cond, concept)
        .filter(pl.col("condition_source_value").is_in(CIRRHOSIS_CODES))
        .group_by("person_id")
        .agg(pl.col("condition_start_date").min().alias("cirrhosis_date"))
    )
