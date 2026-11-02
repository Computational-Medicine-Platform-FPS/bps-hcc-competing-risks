"""
Example featurization script.
Simple function that reads an omop table and count the number of occurrences.
"""

import pandas as pd
import polars as pl

from src.utils.files import root_folder


def sociodemo_gender_features(input_dir: str = "data/history/") -> pd.DataFrame:
    """
    Generate some features using age, gender and location.

    Parameters
    ----------
    input_dir : str, default = "data/history/"
        Path to the data directory. Path is relative from git main directory.

    Returns
    -------
    pd.DataFrame
        DataFrame with each person_id, gender, age and location
    """
    # Read the tables
    person = pl.read_parquet(root_folder / input_dir / "PERSON.parquet")

    # Leave only gender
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
    """
    Generate a feature with the age in days at time zero: index_date minus
    horizon_days (the prediction date in training, where index_date is the
    outcome date; the landmark or visit itself where index_date is time zero).

    Parameters
    ----------
    input_dir : str, default = "data/history/"
        Path to the data directory. Path is relative from git main directory.
    horizon_days : int, default = 0
        Days from time zero to index_date.

    Returns
    -------
    pd.DataFrame
        DataFrame with each person_id, gender, age and location
    """
    # Read the tables
    person = pl.read_parquet(root_folder / input_dir / "PERSON.parquet")
    outcome = pl.read_parquet(root_folder / input_dir / "outcome.parquet")

    df = person
    # Create the age (in days) at time zero
    df = df.join(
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

    # Leave only age
    df = df.select(
        pl.col(
            [
                "person_id",
                "age_at_index_days",
            ]
        )
    )

    return df.to_pandas()


