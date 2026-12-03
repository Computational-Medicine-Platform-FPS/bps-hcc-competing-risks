"""
Procedure counts (full-feature variant).
"""

import pandas as pd
import polars as pl

from src.utils.files import root_folder


def count_sliced_icd10pcs_source_codes(
    n_char: int,
    excluded_type_concepts=None,
    included_type_concepts=None,
    prefix=None,
    input_dir: str = "data/history/",
) -> pd.DataFrame:
    """Procedures per patient by ICD-10-PCS code cut to n_char characters, one
    column per code (ICD10PCS_<code>, after prefix); 0 when absent. Only
    records with an ICD-10-PCS source concept count, optionally restricted
    by procedure_type_concept_id."""
    proc = pl.read_parquet(root_folder / input_dir / "PROCEDURE_OCCURRENCE.parquet")
    concept = pl.read_parquet(root_folder / input_dir / "CONCEPT.parquet")

    if excluded_type_concepts:
        proc = proc.filter(
            ~(pl.col("procedure_type_concept_id").is_in(excluded_type_concepts))
        )
    if included_type_concepts:
        proc = proc.filter(
            (pl.col("procedure_type_concept_id").is_in(included_type_concepts))
        )

    proc = proc.join(
        concept["concept_id", "vocabulary_id"],
        left_on="procedure_source_concept_id",
        right_on="concept_id",
    ).filter(pl.col("vocabulary_id") == "ICD10PCS")

    proc = (
        proc.with_columns(
            pl.concat_str(
                [
                    pl.lit("ICD10PCS_"),
                    pl.col("procedure_source_value").str.slice(0, n_char),
                ]
            ).alias("icd10_slice")
        )
        .group_by(["person_id", "icd10_slice"])
        .len()
        .pivot(on="icd10_slice", index="person_id", values="len", sort_columns=True)
        .fill_null(0)
    )

    if prefix:
        proc = proc.rename(
            {col: f"{prefix}{col}" for col in proc.columns if col != "person_id"}
        )

    return proc.to_pandas()
