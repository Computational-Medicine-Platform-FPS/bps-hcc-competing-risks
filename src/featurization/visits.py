"""
Featurization submodule for visit_occurrence and visit_detail table.
"""

# %%
import pandas as pd
import polars as pl

from src.utils.files import read_history_table
from src.utils.tables import add_concept_name_column


# %%
def count_visit_concepts(
    excluded_type_concepts=None,
    included_type_concepts=None,
    prefix=None,
) -> pd.DataFrame:
    """
    Count occurrences of sliced ICD10CM codes by patient.

    Maps standard condition_concept_ids to ICD10CM codes, slices them to specified
    length, and returns patient-level counts in wide format.

    Parameters
    ----------
    excluded_type_concepts : list, optional. By default None
        List of condition_type_concept_ids to exclude from analysis. (ie. Black list)
    included_type_concepts : list, optional. By default None
        List of condition_type_concept_ids to include from analysis. (ie. White list)
    prefix : str, optional. By default None
        Prefix to append to column names. Useful to avoid column names conflicts.

    Returns
    -------
    pd.DataFrame
        Wide format DataFrame with person_id as index and sliced ICD10CM codes
        as columns containing occurrence counts. Missing combinations are filled with 0.
    """
    # -- LOAD --
    df: pl.DataFrame = read_history_table(
        "VISIT_OCCURRENCE",
        output_frame="polars",
    )
    concept: pl.DataFrame = read_history_table(
        "CONCEPT",
        output_frame="polars",
    )
    concept_rel: pl.DataFrame = read_history_table(
        "CONCEPT_RELATIONSHIP",
        output_frame="polars",
    )

    # -- Clean CONDITION OCCURRENCE --
    # Remove or keep instances of condition_type_concept_id
    if excluded_type_concepts:
        df = df.filter(
            ~(pl.col("condition_type_concept_id").is_in(excluded_type_concepts))
        )
    if included_type_concepts:
        df = df.filter(
            (pl.col("condition_type_concept_id").is_in(included_type_concepts))
        )

    df = add_concept_name_column(df, "visit_concept_id", concept, output_frame="polars")

    # -- Compute counting and return --
    # Count visit_concept_names by patient
    df = (
        df.group_by(["person_id", "visit_concept_name"]).len()
        # Pivot to wide format
        .pivot(on="visit_concept_name", index="person_id", values="len")
        # Fill NaN values with 0 since these represent no events
        .fill_null(0)
    )

    if prefix:
        df = df.rename(
            {col: f"{prefix}{col}" for col in df.columns if col != "person_id"}
        )

    return df.to_pandas()
