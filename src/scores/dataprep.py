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
    with dvc.api.open("data/population_clean/outcome.parquet", rev=rev, mode="rb") as f:
        outcome = pl.read_parquet(f)

    return {
        "concept": concept,
        "location": location,
        "person_raw": person_raw,
        "death": death,
        "condition_raw": condition_raw,
        "measurement_raw": measurement_raw,
        "outcome": outcome,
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
        .str.replace("Alpha-1-fetoprotein.tumor marker", "Alpha-1-fetoprotein")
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


def gen_toronto_etiology(omopdata: dict):

    # == PARAMS ==
    # Define concept_id codes by etiology
    Autoimmune = [200762]
    HCV_SVR = []
    Steatohepatitis = [40484532]  # Metabolic dysfunction-associated steatohepatitis
    HCV = [192242, 197494, 198964, 439672, 763021, 46270037]  # Hepatitis C Virus
    HBV = [
        192240,
        197493,
        197795,
        198683,
        200031,
        439673,
        439674,
        439675,
        4308946,
    ]  # Hepatitis B Virus

    # == CODE ==
    # Unpack for convenience
    condition = omopdata["condition_raw"]
    concept = omopdata["concept"]

    # Get the names of the *_concept_id columns that are relevant
    condition = add_concept_name_column(
        condition, "condition_concept_id", concept, "polars"
    )
    condition = add_concept_name_column(
        condition, "condition_source_concept_id", concept, "polars"
    )

    # For others, take all hepatitis codes and remove anything that was previously defined.
    hepatitis_conditions = (
        condition.filter(
            pl.col("condition_source_concept_name")
            .str.to_lowercase()
            .str.contains("hepatitis")
        )
        .group_by(
            "condition_source_value",
            "condition_source_concept_name",
            "condition_concept_id",
        )
        .len()
        .sort("len", descending=True)
    )

    Other = set(hepatitis_conditions["condition_concept_id"].unique().to_list())

    Other = list(
        Other.difference(set(Autoimmune + HCV_SVR + Steatohepatitis + HCV + HBV))
    )

    # Create a dataframe with person_id and the etiology
    toronto_etiology = (
        (
            condition.with_columns(
                pl.when(pl.col("condition_concept_id").is_in(Autoimmune))
                .then(pl.lit("Autoimmune"))
                .when(pl.col("condition_concept_id").is_in(HCV_SVR))
                .then(pl.lit("HCV_SVR"))
                .when(pl.col("condition_concept_id").is_in(Other))
                .then(pl.lit("Other"))
                .when(pl.col("condition_concept_id").is_in(Steatohepatitis))
                .then(pl.lit("Steatohepatitis"))
                .when(pl.col("condition_concept_id").is_in(HCV))
                .then(pl.lit("HCV"))
                .when(pl.col("condition_concept_id").is_in(HBV))
                .then(pl.lit("HBV"))
                .otherwise(pl.lit(None))
                .alias("toronto_etiology")
            )
            .with_columns(
                pl.col("toronto_etiology")
                .cast(
                    pl.Enum(
                        [
                            "HBV",
                            "HCV",
                            "Steatohepatitis",
                            "Other",
                            "HCV_SVR",
                            "Autoimmune",
                        ]
                    )
                )
                .alias("toronto_etiology")
            )
            .select("person_id", "toronto_etiology")
            .unique()
        )
        .group_by(["person_id"], maintain_order=True)
        .last()
        .sort("person_id", "toronto_etiology")
    )

    return toronto_etiology


def compute_cirrhosis_dates(omopdata) -> pl.DataFrame:

    # == Compute durations ==
    # First we need to know the durations between the cirrhosis diagnosis and the hcc.
    codes_cirrhosis = [
        "K70.30",
        "K70.31",
        "K71.7",
        "K74.0",
        "K74.00",
        "K74.01",
        "K74.02",
        "K74.1",
        "K74.2",
        "K74.3",
        "K74.4",
        "K74.5",
        "K74.60",
        "K74.69",
    ]
    cirrhosis_dates = (
        omopdata["condition_raw"]
        .filter(pl.col("condition_source_value").is_in(codes_cirrhosis))
        .select(["person_id", pl.col("condition_start_date").alias("cirrhosis_date")])
        .group_by("person_id")
        .agg(pl.col("cirrhosis_date").min())
    )

    return cirrhosis_dates


def join_data(measurement_fixed, person, outcome, toronto_etiology, cirrhosis_dates):
    """Join the previously prepared data and computes ages in years

    See previous functions:
    - prepare_person()
    - prepare_measurements()
    - fix_measurements()
    - gen_toronto_etiology()
    - compute_cirrhosis_dates()

    It adds the information from outcome, person, toroto etiology cirrhosis
    dates for each records in measurements fixed. This duplicates informations but
    prepares the data to be pivoted.

    Parameters
    ----------
    measurement_fixed : pl.DataFrame
        dataframe with measurements information for each person_id
    person : pl.DataFrame
        dataframe with gender and birth information for each person_id
    outcome : pl.DataFrame
        dataframe with the outcome for each person_id
    toronto_etiology : pl.DataFrame
        dataframe with the toronto score etiology field for each person_id
    cirrhosis_dates : pl.DataFrame
        dataframe with the cirrhosis dates for every patient
        (!) Even though every patient is here, we make sure to do a left join
        to avoid introducing patients not present.


    Returns
    -------
    pl.DataFrame
        Dataframe with all the previous information joined
    """
    return (
        (
            # start with measurement to have every possible measurement date
            measurement_fixed.select(
                "person_id",
                "measurement_date",
                "measurement_source_value",
                "measurement_concept_shortname",
                "value_as_number",
            )
            # Join with person to get gender and birth
            .join(
                person.select(
                    ["person_id", "gender_concept_name", "birth_datetime", "death_date"]
                ),
                on="person_id",
                how="left",
            )
            # Join with outcome to get the outcome
            .join(outcome, on="person_id", how="left")
            # Join with toronto etiology for obvius reasons
            .join(toronto_etiology, on="person_id", how="left")
            # Join with toronto etiology for obvius reasons
            .join(cirrhosis_dates, on="person_id", how="left")
        )
        .with_columns(
            age_years=(
                (pl.col("measurement_date") - pl.col("birth_datetime")).dt.total_days()
                / 365.25
            )
        )
        .sort(
            [
                "person_id",
                "measurement_date",
                "measurement_concept_shortname",
            ]
        )
    )


def prepare_raw_data(omopdata, verbose=0) -> pl.DataFrame:

    # These prepare each table to be exactly how it should
    person = prepare_person(omopdata)
    measurement = prepare_measurement(omopdata)

    # This fixes the units of the measurements we are using
    measurement_fixed = fix_measurements(measurement)

    # This prepares the etiology field from condition_occurrence
    toronto_etiology = gen_toronto_etiology(omopdata)

    # Retrive the hcc_date
    outcome = (
        omopdata["outcome"]
        .with_columns(
            pl.when(pl.col("outcome") == 1)
            .then(pl.col("index_date"))
            .otherwise(None)
            .alias("hcc_date")
        )
        .select("person_id", "outcome", "hcc_date")
    )

    # Retrieve the cirrhosis dates
    cirrhosis_dates = compute_cirrhosis_dates(omopdata)

    # Join person, outcome and measurement to have a unique dataframe with everything relevant
    df_raw = join_data(
        measurement_fixed, person, outcome, toronto_etiology, cirrhosis_dates
    )

    # Make sure every case has an hcc_date
    assert df_raw["outcome"].count() == df_raw["cirrhosis_date"].count()
    # Make sure every control does not have an hcc_date
    assert df_raw["outcome"].null_count() == df_raw["cirrhosis_date"].null_count()

    # Print verbosity stats
    if verbose > 0:
        tmp_dates = df_raw.select(
            "person_id", "cirrhosis_date", "hcc_date", "death_date", "outcome"
        ).unique()

        val = df_raw.shape[0]
        print(f" Total number measurements:  {val:>7}")
        val = df_raw["person_id"].n_unique()
        print(f" Unique patients:            {val:>7}")
        val = tmp_dates["cirrhosis_date"].count()
        print(f" Patients with cirrhosis:    {val:>7}")
        val = tmp_dates["hcc_date"].count()
        print(f" Patients with hcc:          {val:>7}")
        val = tmp_dates["death_date"].count()
        print(f" Patients deceased:          {val:>7}")

    # Remove patients without cirrhosis
    df_raw = df_raw.drop_nulls(subset="cirrhosis_date")

    if verbose > 0:
        val = df_raw["person_id"].n_unique()
        print(f" -> Remaining patients:      {val:>7}")

    return df_raw
