"""
Visit counts by visit type (full-feature variant).
"""

import pandas as pd
import polars as pl

from src.utils.files import root_folder
from src.utils.tables import add_concept_name_column


def count_visit_concepts(prefix=None, input_dir: str = "data/history/") -> pd.DataFrame:
    """Visits per patient and visit type in the history window, one column per
    type (its concept name, after prefix); 0 for a type the patient never had."""
    df = pl.read_parquet(root_folder / input_dir / "VISIT_OCCURRENCE.parquet")
    concept = pl.read_parquet(root_folder / input_dir / "CONCEPT.parquet")
    df = add_concept_name_column(df, "visit_concept_id", concept, output_frame="polars")

    df = (
        df.group_by(["person_id", "visit_concept_name"])
        .len()
        .pivot(
            on="visit_concept_name", index="person_id", values="len", sort_columns=True
        )
        .fill_null(0)
    )

    if prefix:
        df = df.rename(
            {col: f"{prefix}{col}" for col in df.columns if col != "person_id"}
        )

    return df.to_pandas()
