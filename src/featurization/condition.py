"""
Diagnosis flags from ICD-10-CM codes (ICD-9-CM translated first): grouped by
block or chapter (the reference model) or cut to n characters (full-feature
variant).
"""

import pandas as pd
import polars as pl
from icdmappings import Mapper

from src.utils.files import root_folder
from src.utils.icd import translate_icd9


def _load_icd10cm_conditions(
    input_dir: str,
    excluded_type_concepts: list | None,
    included_type_concepts: list | None,
) -> pl.DataFrame:
    """
    Load and filter condition occurrences to ICD10CM records only.

    Reads CONDITION_OCCURRENCE and CONCEPT parquets, optionally filters by
    condition type concepts, and keeps only rows whose source concept belongs
    to the ICD10CM vocabulary, or to ICD9CM (BPS until 2016) with the code
    translated to ICD-10-CM (src/utils/icd.py).

    Parameters
    ----------
    input_dir : str
        Path to the data directory, relative to the git root.
    excluded_type_concepts : list, optional
        condition_type_concept_ids to exclude (blacklist).
    included_type_concepts : list, optional
        condition_type_concept_ids to keep (whitelist).

    Returns
    -------
    pl.DataFrame
        Filtered DataFrame containing only ICD-10-CM condition occurrences.
    """
    cond = pl.read_parquet(root_folder / input_dir / "CONDITION_OCCURRENCE.parquet")
    concept = pl.read_parquet(root_folder / input_dir / "CONCEPT.parquet")

    if excluded_type_concepts:
        cond = cond.filter(
            ~pl.col("condition_type_concept_id").is_in(excluded_type_concepts)
        )
    if included_type_concepts:
        cond = cond.filter(
            pl.col("condition_type_concept_id").is_in(included_type_concepts)
        )

    return (
        translate_icd9(cond, concept)
        .join(
            concept["concept_id", "vocabulary_id"],
            left_on="condition_source_concept_id",
            right_on="concept_id",
        )
        .filter(pl.col("vocabulary_id").is_in(["ICD10CM", "ICD9CM"]))
    )


def flag_sliced_icd10cm_source_codes(
    n_char: int,
    excluded_type_concepts=None,
    included_type_concepts=None,
    prefix=None,
    input_dir: str = "data/history/",
) -> pd.DataFrame:
    """
    Flag presence of sliced ICD10CM codes by patient.

    Retrieves only records whose source_condition_concept_ids are from
    ICD10CM vocabulary, slices them to specified length, and returns
    patient-level presence flags in wide format.

    Parameters
    ----------
    n_char : int
        Number of characters to slice from ICD10CM codes (e.g., 3 for category level).
    excluded_type_concepts : list, optional. By default None
        List of condition_type_concept_ids to exclude from analysis. (ie. Black list)
    included_type_concepts : list, optional. By default None
        List of condition_type_concept_ids to include from analysis. (ie. White list)
    prefix : str, optional. By default None
        Prefix to append to column names. Useful to avoid column names conflicts.
    input_dir : str, default = "data/history/"
        Path to the data directory. Path is relative from git main directory.

    Returns
    -------
    pd.DataFrame
        Wide format DataFrame with person_id as index and sliced ICD10CM codes
        as columns containing presence flags (1 if present, 0 otherwise).

    Examples
    --------
    >>> # Flag 3-character ICD10 categories, excluding certain condition types
    >>> result = flag_sliced_icd10cm_source_codes(n_char=3, excluded_type_concepts=[32020])
    >>> result.head()
         person_id  ICD10CM_A00  ICD10CM_B15  ICD10CM_I25  ...
    0         1001           0           1           1   ...
    1         1002           1           0           0   ...
    """
    # -- LOAD --
    cond = _load_icd10cm_conditions(
        input_dir, excluded_type_concepts, included_type_concepts
    )

    # -- COMPUTE --
    # Flag presence by patient and specified column
    cond = (
        cond.with_columns(
            pl.concat_str(
                [
                    pl.lit("ICD10CM_"),
                    pl.col("condition_source_value").str.slice(0, n_char),
                ]
            ).alias("icd10_slice")
        )
        .unique(subset=["person_id", "icd10_slice"])
        .with_columns(pl.lit(1).alias("present"))
        .pivot(on="icd10_slice", index="person_id", values="present")
        # Fill NaN values with 0 since these represent absence
        .fill_null(0)
    )

    if prefix:
        cond = cond.rename(
            {col: f"{prefix}{col}" for col in cond.columns if col != "person_id"}
        )

    return cond.to_pandas()


def _map_icd10cm_to_group(
    condition_occurrence: pl.DataFrame,
    source: str = "icd10",
    target: str = "block",
    groups_to_separate: list | None = None,
    mapper: Mapper | None = None,
) -> pl.DataFrame:
    """
    Map ICD10CM source values to a higher-level grouping.

    Uses a Mapper to convert individual ICD10CM codes in a condition occurrence
    DataFrame to a coarser grouping level (e.g. block, chapter, category),
    storing the result in a new column ``icd10_group``.

    Parameters
    ----------
    condition_occurrence : pl.DataFrame
        Polars DataFrame containing at least a ``condition_source_value`` column
        with raw ICD10CM codes.
    source : str, default "icd10"
        Coding scheme of the input codes.
    target : str, default "block"
        Grouping level to map to (e.g. ``"block"``, ``"chapter"``, ``"category"``).
    groups_to_separate :  list, default None
        Groups that will not be grouped. They will be mapped to their ICD10 category.
        i.e. the first 3 characters
    mapper: Mapper from icd-mappings
        Mapper to convert to broad category. Here to help debug.

    Returns
    -------
    pl.DataFrame
        Input DataFrame with an additional ``icd10_group`` column containing
        the mapped grouping codes.

    Examples
    --------
    >>> mapped = _map_icd10cm_to_group(condition_occurrence, source="icd10", target="chapter")
    >>> mapped.select(["person_id", "condition_source_value", "icd10_group"]).head()
    shape: (3, 3)
    ┌───────────┬────────────────────────┬─────────────┐
    │ person_id ┆ condition_source_value ┆ icd10_group │
    │ ---       ┆ ---                    ┆ ---         │
    │ i64       ┆ str                    ┆ str         │
    ╞═══════════╪════════════════════════╪═════════════╡
    │ 1001      ┆ I25.1                  ┆ IX          │
    │ 1002      ┆ A00.0                  ┆ I           │
    │ 1003      ┆ B15.0                  ┆ III         │
    └───────────┴────────────────────────┴─────────────┘
    """
    if mapper is None:
        mapper = Mapper()

    unique_codes = list(condition_occurrence["condition_source_value"].unique())
    block_codes = mapper.map(unique_codes, source=source, target=target)
    mapping_dict_raw = dict(zip(unique_codes, block_codes))

    # Focus specified groups to category (ICD10 3 characters)
    if groups_to_separate:
        mapping_dict = {
            k: k[:3] if v in groups_to_separate else v
            for k, v in mapping_dict_raw.items()
        }
    else:
        mapping_dict = mapping_dict_raw

    return condition_occurrence.with_columns(
        pl.col("condition_source_value").replace(mapping_dict).alias("icd10_group")
    )


def flag_icd10cm_groups(
    source: str = "icd10",
    target: str = "block",
    groups_to_separate: list | None = None,
    excluded_type_concepts: list | None = None,
    included_type_concepts: list | None = None,
    prefix: str | None = None,
    input_dir: str = "data/history/",
) -> pd.DataFrame:
    """
    Flag presence of ICD10CM group codes by patient.

    Retrieves only records whose source_condition_concept_ids are from the
    ICD10CM vocabulary, maps them to the requested grouping level, and returns
    patient-level presence flags in wide format.

    Parameters
    ----------
    source : str, default "icd10"
        Coding scheme of the input codes passed to the Mapper.
    target : str, default "block"
        Grouping level to map to (e.g. ``"block"``, ``"chapter"``, ``"category"``).
    groups_to_separate :  list, default None
        Groups that will not be grouped. They will be mapped to their ICD10 category.
        i.e. the first 3 characters
    excluded_type_concepts : list, optional. By default None
        List of condition_type_concept_ids to exclude from analysis. (ie. Black list)
    included_type_concepts : list, optional. By default None
        List of condition_type_concept_ids to include from analysis. (ie. White list)
    prefix : str, optional. By default None
        Prefix to append to column names. Useful to avoid column name conflicts.
    input_dir : str, default "data/history/"
        Path to the data directory. Path is relative from git main directory.

    Returns
    -------
    pd.DataFrame
        Wide format DataFrame with person_id as index and ICD10CM group codes
        as columns containing presence flags (1 if present, 0 otherwise).

    Examples
    --------
    >>> result = flag_icd10cm_groups(target="chapter", excluded_type_concepts=[32020])
    >>> result.head()
       person_id  IX  I  III  ...
    0       1001   1  0    0  ...
    1       1002   0  1    1  ...
    """
    # -- LOAD --
    cond = _load_icd10cm_conditions(
        input_dir, excluded_type_concepts, included_type_concepts
    )

    # -- COMPUTE --
    # Map raw codes to the requested grouping level
    cond = _map_icd10cm_to_group(
        cond, source=source, target=target, groups_to_separate=groups_to_separate
    )

    # Flag presence by patient and group
    cond_features = (
        cond.unique(subset=["person_id", "icd10_group"])
        .with_columns(pl.lit(1).alias("present"))
        .pivot(on="icd10_group", index="person_id", values="present")
        .fill_null(0)
    )

    if prefix:
        cond_features = cond_features.rename(
            {
                col: f"{prefix}{col}"
                for col in cond_features.columns
                if col != "person_id"
            }
        )

    return cond_features.to_pandas()
