"""
data preparation script for computation of scores
"""

# %%
import os

import dvc.api
import joblib
import pandas as pd
import polars as pl
from dotenv import find_dotenv

from src.utils.tables import add_concept_name_column

# change to root dir
os.chdir(os.path.dirname(find_dotenv()))


# %%
def load_exp(rev):

    # Load the required experiment
    exps = pd.DataFrame(dvc.api.exp_show(revs=["tipsy-fish"]))
    # Remove exps with Created date
    # -> They are unrelated workspace versions or branches
    exps = exps[~exps["Created"].isna()]
    # Rename the experiment column, it might have lost it
    exps["Experiment"] = rev
    return exps


def load_exp_omopdata(rev: str):

    # Load raw data
    with dvc.api.open("data/population_clean/CONCEPT.parquet", rev=rev, mode="rb") as f:
        concept = pl.read_parquet(f)
    with dvc.api.open(
        "data/population_clean/LOCATION.parquet", rev=rev, mode="rb"
    ) as f:
        location = pl.read_parquet(f)
    with dvc.api.open("data/population_clean/PERSON.parquet", rev=rev, mode="rb") as f:
        person_raw = pl.read_parquet(f)
    with dvc.api.open("data/population_clean/DEATH.parquet", rev=rev, mode="rb") as f:
        death = pl.read_parquet(f)
    with dvc.api.open(
        "data/population_clean/CONDITION_OCCURRENCE.parquet", rev=rev, mode="rb"
    ) as f:
        condition_raw = pl.read_parquet(f)
    with dvc.api.open(
        "data/population_clean/MEASUREMENT.parquet", rev=rev, mode="rb"
    ) as f:
        measurement_raw = pl.read_parquet(f)

    return {
        "concept": concept,
        "location": location,
        "person_raw": person_raw,
        "death": death,
        "condition_raw": condition_raw,
        "measurement_raw": measurement_raw,
    }


def prepare_person(omopdata: dict):

    # Unravel for convenience
    person = omopdata["person_raw"]
    concept = omopdata["concept"]
    location = omopdata["location"]
    death = omopdata["death"]

    # Add gender concept_name
    person = add_concept_name_column(person, "gender_concept_id", concept, "polars")

    # Join with concept to get the location_concept_name
    person = person.join(
        location.select(["location_id", "location_source_value"]),
        left_on="location_id",
        right_on="location_id",
        how="left",
    )

    # Join with death to get the deathdate
    person = person.join(
        death,
        left_on="person_id",
        right_on="person_id",
        how="left",
    ).with_columns(pl.col("death_date").dt.year().cast(pl.Int64).alias("year_of_death"))

    return person


def prepare_measurement(omopdata: dict):

    # Unravel for convenience
    measurement_raw = omopdata["measurement_raw"]
    concept = omopdata["concept"]

    # Get the names of the *_concept_id columns that are relevant
    measurement = measurement_raw
    measurement = add_concept_name_column(
        measurement, "measurement_concept_id", concept, "polars"
    )
    measurement = add_concept_name_column(
        measurement, "measurement_source_concept_id", concept, "polars"
    )
    measurement = add_concept_name_column(
        measurement, "measurement_type_concept_id", concept, "polars"
    )
    measurement = add_concept_name_column(
        measurement, "unit_concept_id", concept, "polars"
    )
    measurement = add_concept_name_column(
        measurement, "value_as_concept_id", concept, "polars"
    )
    # Compute short name
    measurement = measurement.with_columns(
        pl.col("measurement_concept_name")
        .str.split_exact(by="[", n=1)  # Split once into two parts
        .struct.field("field_0")  # Select the first part (before "[")
        .str.strip_chars()
        .alias("measurement_concept_shortname")
    )

    # Join with person to get the gender and get the concept_name, and age
    measurement = measurement.join(
        person.select(["person_id", "gender_concept_id", "birth_datetime"]),
        left_on="person_id",
        right_on="person_id",
        how="left",
    )
    measurement = add_concept_name_column(
        measurement, "gender_concept_id", concept, "polars"
    )

    # Create a column with the year
    measurement = measurement.with_columns(
        pl.col("measurement_date").dt.year().cast(pl.Int64).alias("measurement_year")
    )

    return measurement


def fix_measurements(measurement: pl.DataFrame):
    # == IMPLEMENT FIXES
    return (
        measurement.with_columns(
            # Bilirubin
            pl.when(pl.col("measurement_source_value") == "CLC00522")
            .then(pl.col("value_as_number") / 17.1)
            .otherwise(pl.col("value_as_number"))
        )
        .with_columns(
            # Asparte
            pl.when(pl.col("measurement_source_value") == "CLC00541")
            .then(pl.col("value_as_number") / 0.0167)
            .otherwise(pl.col("value_as_number")),
        )
        .with_columns(
            # Alanine
            pl.when(pl.col("measurement_source_value") == "CLC00542")
            .then(pl.col("value_as_number") / 0.0167)
            .otherwise(pl.col("value_as_number")),
        )
    )
