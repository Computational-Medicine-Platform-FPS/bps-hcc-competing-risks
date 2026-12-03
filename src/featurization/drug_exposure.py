"""
Drug counts by active ingredient (full-feature variant).
"""

import numpy as np
import pandas as pd
import polars as pl

from src.utils.files import root_folder


def join_next_concept(
    df: pl.DataFrame,
    concept_rel: pl.DataFrame,
    concept: pl.DataFrame,
    from_level: int,
    to_level: int,
    relationship_ids: list[str],
) -> pl.DataFrame:
    """
    Join with concept_relationship to retrieve the relationships to a
    dataframe of concepts, then join with concept to get details of the
    retrieved concepts.

    The function can be used sequentially to go deeper in the concept map.

    Parameters
    ----------
    df : polars.DataFrame
        Current dataframe containing concept IDs to map.
    concept_rel : polars.DataFrame
        Concept relationship dataframe.
    concept : polars.DataFrame
        Concept dataframe.
    from_level : int
        Current concept level (e.g., 1 for concept_id_1).
    to_level : int
        Next concept level to join (e.g., 2 for concept_id_2).
    relationship_ids : list of str
        List of relationship IDs to filter on when joining
        `concept_rel`.

    Returns
    -------
    polars.DataFrame
        DataFrame with the new concept level columns joined.
    """
    # Rename concept_rel columns to match the target levels
    rel_renamed = (
        concept_rel.filter(pl.col("relationship_id").is_in(relationship_ids))
        .rename(
            {
                "concept_id_2": f"concept_id_{to_level}",
            }
        )
        .rename(
            {
                "concept_id_1": f"concept_id_{from_level}",
                "relationship_id": f"relationship_id_{from_level}",
            }
        )
        .select(
            [
                f"concept_id_{from_level}",
                f"concept_id_{to_level}",
                f"relationship_id_{from_level}",
            ]
        )
    )

    # Join with concept_relationship
    df = df.join(
        rel_renamed,
        on=f"concept_id_{from_level}",
        how="left",
    )

    # Rename concept columns to match the target level
    concept_renamed = concept.rename(
        {col: f"{col}_{to_level}" for col in concept.columns}
    ).select(
        [
            f"concept_id_{to_level}",
            f"concept_name_{to_level}",
            f"vocabulary_id_{to_level}",
            f"concept_class_id_{to_level}",
        ]
    )

    # Join with concept to get details
    df = df.join(
        concept_renamed,
        on=f"concept_id_{to_level}",
        how="left",
    )

    # Reorder columns to maintain consistent structure
    # Get all columns and sort them by level
    all_cols = df.columns
    ordered_cols = []

    # For each level from 1 to to_level
    for level in range(1, to_level + 1):
        for col_type in [
            "concept_id",
            "concept_name",
            "vocabulary_id",
            "concept_class_id",
        ]:
            col_name = f"{col_type}_{level}"
            if col_name in all_cols:
                ordered_cols.append(col_name)
        # Add relationship_id after the concept info
        rel_col = f"relationship_id_{level}"
        if rel_col in all_cols:
            ordered_cols.append(rel_col)

    return df.select(ordered_cols)


def create_drug_concept_map(
    drug_exposure: pl.dataframe,
    concept: pl.dataframe,
    concept_rel: pl.dataframe,
    max_depth: int,
) -> tuple:
    """Creates a drug map by sequentially exploring the relationships
    in the OMOP standard vocabularies until it reaches an "Ingredient"
    concept from the RxNorm vocabulary.

    Parameters
    ----------
    drug_exposure : pl.dataframe
        Drug exposure OMOP table.
    concept : pl.dataframe
        Concept OMOP table.
    concept_rel : pl.dataframe
        Concept relationship OMOP table.
    max_depth : int
        Maximum number of iterations allowed for relationship traversal.

    Returns
    -------
    drug_map : pl.dataframe
        Table containing all the sequential mappings until reaching the
        max_depth.
    unmapped_concepts : pl.dataframe
        Table containing all the sequential mappings until reaching the
        max_depth, only for the concepts that did not reach an RxNorm
        Ingredient at the end.
    """

    # Define relationship types used for traversal
    STANDARD_RELATIONSHIPS = ["Maps to"]
    TRAVERSAL_RELATIONSHIPS = [
        "Maps to",
        "Quantified form of",
        "Contains",
        "Consists of",
        "RxNorm has ing",
    ]

    drugs_concepts = concept.filter(
        pl.col("concept_id").is_in(
            drug_exposure.get_column("drug_concept_id").to_list()
        )
    ).select(
        [
            "concept_id",
            "concept_name",
            "vocabulary_id",
            "concept_class_id",
            "standard_concept",
        ]
    )

    # Mark initial concepts with a '_1' suffix
    drug_map = drugs_concepts.rename(
        {col: f"{col}_1" for col in drugs_concepts.columns}
    ).select(
        [
            "concept_id_1",
            "concept_name_1",
            "vocabulary_id_1",
            "concept_class_id_1",
        ]
    )

    # First join is only to standard concepts
    # From here we can move with starting with a standard, wherever we started
    drug_map = join_next_concept(
        drug_map,
        concept_rel,
        concept,
        from_level=1,
        to_level=2,
        relationship_ids=STANDARD_RELATIONSHIPS,
    )

    # -- Sequential joins --
    from_list = np.arange(2, max_depth)
    to_list = np.arange(3, max_depth + 1)

    join_list = list(zip(from_list, to_list))

    # Traverse through intermediate concepts to reach ingredients
    for from_level, to_level in join_list:
        drug_map = join_next_concept(
            drug_map,
            concept_rel,
            concept,
            from_level=from_level,
            to_level=to_level,
            relationship_ids=TRAVERSAL_RELATIONSHIPS,
        )

    # Final filtering and cleanup
    last_concept_id = f"concept_id_{max_depth}"
    last_concept_class = f"concept_class_id_{max_depth}"
    sort_order = [f"concept_id_{i}" for i in np.arange(1, max_depth + 1)]

    # Sorted before unique(), so the path kept for a drug and ingredient, and
    # with it the row order, is the same in every run
    drug_map_cleaned = (
        drug_map.filter(pl.col(last_concept_class) == "Ingredient")
        .sort(sort_order)
        .unique(["concept_id_1", last_concept_id], keep="first", maintain_order=True)
    )

    # Check for concepts without matching RxNorm ingredients
    original_count = drugs_concepts.select("concept_id").n_unique()
    mapped_count = drug_map_cleaned.select("concept_id_1").n_unique()
    unmapped_count = original_count - mapped_count

    print(f"Original concepts: {original_count}")
    print(f"Successfully mapped to RxNorm ingredients: {mapped_count}")
    print(
        f"Unmapped concepts: {unmapped_count} ({unmapped_count / original_count * 100:.2f}%)"
    )

    # Get list of unmapped concept_ids if needed
    if unmapped_count > 0:
        original_ids = drugs_concepts.select("concept_id")
        mapped_ids = drug_map_cleaned.select(pl.col("concept_id_1").alias("concept_id"))
        unmapped_concepts_list = original_ids.join(
            mapped_ids, on="concept_id", how="anti"
        ).get_column("concept_id")
        unmapped_concepts = drug_map.filter(
            pl.col("concept_id_1").is_in(unmapped_concepts_list.implode())
        )

    return drug_map_cleaned, unmapped_concepts


def count_active_ingredient(
    max_depth: int,
    excluded_type_concepts=None,
    included_type_concepts=None,
    prefix: str | None = None,
    input_dir: str = "data/history/",
) -> pd.DataFrame:
    """Calculates the count of drug exposures for each patient, grouped by the active
    ingredient concept derived from a hierarchical drug concept map.

    This function reads 'DRUG_EXPOSURE', 'CONCEPT' and 'CONCEPT_RELATIONSHIP tables,
    maps drug concepts to their active ingredient from RxNorm vocabulary using a
    specified maximum depth, and then pivots the result to provide ingredient counts
    per `person_id`.

    Parameters
    ----------
    max_depth : int
        The maximum depth to traverse the concept hierarchy when mapping a
        drug concept ID to its RxNorm ingredient concept ID.
    excluded_type_concepts : list, optional. By default None
        List of condition_type_concept_ids to exclude from analysis. (ie. Black list)
    included_type_concepts : list, optional. By default None
        List of condition_type_concept_ids to include from analysis. (ie. White list)
    prefix : str | None, optional
        A prefix to add to the resulting ingredient count columns (e.g., 'drug_').
        If None, columns are named by the ingredient concept name.
        By default, None.
    input_dir : str, default = "data/history/"
        Path to the data directory. Path is relative from git main directory.

    Returns
    -------
    pd.DataFrame
        A DataFrame where:
        - The index is `person_id`.
        - Columns are the unique active ingredient names (optionally prefixed).
        - Values are the count of drug exposures to that ingredient for the person.

    Raises
    ------
    ValueError
        If the 'DRUG_EXPOSURE' table returned by `read_history_table` is missing
        required columns ('person_id', 'drug_exposure_id').
    """

    max_depth = 5

    df = pl.read_parquet(root_folder / input_dir / "DRUG_EXPOSURE.parquet")
    concept = pl.read_parquet(root_folder / input_dir / "CONCEPT.parquet")
    concept_rel = pl.read_parquet(
        root_folder / input_dir / "CONCEPT_RELATIONSHIP.parquet"
    )

    # -- Clean DRUG_EXPOSURE --
    # Remove or keep instances of drug_type_concept_id
    if excluded_type_concepts:
        df = df.filter(~(pl.col("drug_type_concept_id").is_in(excluded_type_concepts)))
    if included_type_concepts:
        df = df.filter((pl.col("drug_type_concept_id").is_in(included_type_concepts)))

    # Validate required columns exist
    required_cols = ["person_id", "drug_exposure_id"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Create the mapping
    drug_map, _ = create_drug_concept_map(df, concept, concept_rel, max_depth)
    drug_map = dict(
        drug_map.select(["concept_id_1", f"concept_name_{max_depth}"]).rows()
    )

    df = df.with_columns(
        ingredient=pl.col("drug_concept_id").replace_strict(drug_map, default="0")
    ).select(["person_id", "ingredient"])

    # -- Compute counting and return --
    # Count occurrences by patient and specified column
    df = (
        df.group_by(["person_id", "ingredient"])
        .len()
        # Pivot to wide format
        .pivot(on="ingredient", index="person_id", values="len", sort_columns=True)
        # Fill NaN values with 0 since these represent no events
        .fill_null(0)
    )

    # Filter out drug 0, since we do not know what they are
    df = df.drop("0")

    if prefix:
        df = df.rename(
            {col: f"{prefix}{col}" for col in df.columns if col != "person_id"}
        )

    return df.to_pandas()
