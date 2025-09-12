"""
Example featurization script.
Simple function that reads an omop table and count the number of occurrences.
"""

import pandas as pd
import polars as pl

from src.utils.files import read_history_table


# %%
def sociodemo_cat_features() -> pd.DataFrame:
    """
    Generate some features using age, gender and location.

    Returns
    -------
    pd.DataFrame
        DataFrame with each person_id, gender, age and location
    """
    # Read the tables
    person = read_history_table("PERSON", "polars")
    location = read_history_table("LOCATION", "polars")

    df = person
    # Create the location
    df = df.join(
        location["location_id", "location_source_value"],
        on="location_id",
        how="left",
    )

    # Leave only gender and location
    df = df.select(
        pl.col(
            [
                "person_id",
                "gender_concept_id",
                "location_source_value",
            ]
        )
    )

    return df.to_pandas()


def sociodemo_age_features() -> pd.DataFrame:
    """
    Generate a feature with the age at the index_point in days.

    Returns
    -------
    pd.DataFrame
        DataFrame with each person_id, gender, age and location
    """
    # Read the tables
    person: pl.DataFrame = read_history_table("PERSON", "polars")
    outcome: pl.DataFrame = read_history_table("outcome", "polars")

    df = person
    # Create the age (in days) at index_date
    df = df.join(
        outcome["person_id", "index_date"],
        on="person_id",
        how="left",
    ).with_columns(
        age_at_index_days=(
            pl.col("index_date") - pl.col("birth_datetime")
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


# %%
def chronic_bps_features() -> pd.DataFrame:
    """
    Counts the number of times each patient has been diagnosed
    a chronic conditions in its current history.

    These chronic conditions can be identified by the field
    condition_type_concept_id, which should be 32840 - EHR Problem List

    Returns
    -------
    pd.DataFrame
        DataFrame with number of chronic conditions for each patient
    """
    # Read the tables
    condition: pl.DataFrame = read_history_table("CONDITION_OCCURRENCE", "polars")

    # Filter to only get chronic conditions
    df = condition.filter(pl.col("condition_type_concept_id") == 32840)

    # Count occurrences by patient and specified column
    df = df.group_by(["person_id", "condition_concept_id"]).len()

    # Pivot to have only one row per patient
    df = df.pivot(on="condition_concept_id", index="person_id", values="len")

    # Fill nans with 0, as it means there was 0 times the condition occurred
    df = df.fill_null(0)

    # Return
    return df.to_pandas()
