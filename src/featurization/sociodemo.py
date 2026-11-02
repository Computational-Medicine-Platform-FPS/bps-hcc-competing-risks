"""
Age and sex.
"""

import pandas as pd
import polars as pl

from src.utils.files import root_folder


def sociodemo_gender_features(input_dir: str = "data/history/") -> pd.DataFrame:
    """Male: True for gender_concept_id 8507 (OMOP male), else False."""
    person = pl.read_parquet(root_folder / input_dir / "PERSON.parquet")
    df = person.with_columns(
        pl.when(pl.col("gender_concept_id") == 8507)
        .then(True)
        .otherwise(False)
        .alias("Male")
    ).select("person_id", "Male")

    return df.to_pandas()


def sociodemo_age_features(
    input_dir: str = "data/history/", horizon_days: int = 0
) -> pd.DataFrame:
    """Age in days at time zero, i.e. index_date minus horizon_days.

    In training, index_date is the outcome date and time zero the prediction
    date one horizon earlier; at landmarks and visits index_date is time zero
    itself (horizon_days 0). A patient without an outcome row gets null.
    """
    person = pl.read_parquet(root_folder / input_dir / "PERSON.parquet")
    outcome = pl.read_parquet(root_folder / input_dir / "outcome.parquet")

    df = person.join(
        outcome["person_id", "index_date"],
        on="person_id",
        how="left",
    ).with_columns(
        age_at_index_days=(
            pl.col("index_date")
            - pl.duration(days=horizon_days)
            - pl.col("birth_datetime")
        ).dt.total_days()
    )

    return df.select("person_id", "age_at_index_days").to_pandas()
