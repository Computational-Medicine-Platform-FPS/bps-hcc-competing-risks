"""
Functions to create features from OMOP table PROCEDURE_OCCURRENCE
"""

# %%
import pandas as pd
import polars as pl

from src.utils.files import root_folder


# %%
def count_sliced_icd10pcs_source_codes(
    n_char: int,
    excluded_type_concepts=None,
    included_type_concepts=None,
    prefix=None,
    input_dir: str = "data/history/",
) -> pd.DataFrame:
    """
    Count occurrences of sliced ICD10 codes by patient.

    Retrieves only records whose source_procedure_concept_ids are from
    ICD10CM vocabulary, slices them to specified length, and returns
    patient-level counts in wide format.

    Parameters
    ----------
    n_char : int
        Number of characters to slice from ICD10CM codes (e.g., 3 for category level).
    excluded_type_concepts : list, optional. By default None
        List of procedure_type_concept_ids to exclude from analysis. (ie. Black list)
    included_type_concepts : list, optional. By default None
        List of procedure_type_concept_ids to include from analysis. (ie. White list)
    prefix : str, optional. By default None
        Prefix to append to column names. Useful to avoid column names conflicts.
    input_dir : str, default = "data/history/"
        Path to the data directory. Path is relative from git main directory.

    Returns
    -------
    pd.DataFrame
        Wide format DataFrame with person_id as index and sliced ICD10CM codes
        as columns containing occurrence counts. Missing combinations are filled with 0.

    Examples
    --------
    >>> # Count 3-character ICD10 categories, excluding certain procedure types
    >>> result = count_sliced_icd10_codes(n_char=3, excluded_type_concepts=[32020])
    >>> result.head()
         person_id  ICD10CM_A00  ICD10CM_B15  ICD10CM_I25  ...
    0         1001           0           2           1   ...
    1         1002           1           0           0   ...
    """
    # -- LOAD --
    proc = pl.read_parquet(root_folder / input_dir / "PROCEDURE_OCCURRENCE.parquet")
    concept = pl.read_parquet(root_folder / input_dir / "CONCEPT.parquet")

    # -- CLEAN --
    # Remove or keep instances of procedure_type_concept_id
    if excluded_type_concepts:
        proc = proc.filter(
            ~(pl.col("procedure_type_concept_id").is_in(excluded_type_concepts))
        )
    if included_type_concepts:
        proc = proc.filter(
            (pl.col("procedure_type_concept_id").is_in(included_type_concepts))
        )

    # Retrieve only ICD10PCS codes
    proc = proc.join(
        concept["concept_id", "vocabulary_id"],
        left_on="procedure_source_concept_id",
        right_on="concept_id",
    ).filter(pl.col("vocabulary_id") == "ICD10PCS")

    # -- COMPUTE --
    # Count occurrences by patient and specified column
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
        # Pivot to wide format
        .pivot(on="icd10_slice", index="person_id", values="len")
        # Fill NaN values with 0 since these represent no events
        .fill_null(0)
    )

    if prefix:
        proc = proc.rename(
            {col: f"{prefix}{col}" for col in proc.columns if col != "person_id"}
        )

    return proc.to_pandas()
