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
    with dvc.api.open(
        "data/population_clean/PROCEDURE_OCCURRENCE.parquet", rev=rev, mode="rb"
    ) as f:
        proc_raw = pl.read_parquet(f)
    with dvc.api.open("data/population_clean/outcome.parquet", rev=rev, mode="rb") as f:
        outcome = pl.read_parquet(f)

    return {
        "concept": concept,
        "location": location,
        "person_raw": person_raw,
        "death": death,
        "condition_raw": condition_raw,
        "proc_raw": proc_raw,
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


def retrieve_cirrhosis_dates() -> pl.DataFrame:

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
        pl.read_parquet("data/raw/CONDITION_OCCURRENCE.parquet")
        .filter(pl.col("condition_source_value").is_in(codes_cirrhosis))
        .select(["person_id", pl.col("condition_start_date").alias("cirrhosis_date")])
        .group_by("person_id")
        .agg(pl.col("cirrhosis_date").min())
    )

    return cirrhosis_dates


def gen_scores_raw(omopdata) -> pl.DataFrame:

    # Prepare person
    person = prepare_person(omopdata)

    # Load measurements and fix units
    measurement = prepare_measurement(omopdata)
    measurement_fixed = fix_measurements(measurement)

    # This prepares the etiology field from condition_occurrence
    toronto_etiology = gen_toronto_etiology(omopdata)

    # start with measurement to have every possible measurement date
    scores_raw = (
        measurement_fixed.select(
            "person_id",
            "measurement_date",
            "measurement_source_value",
            "measurement_concept_shortname",
            "value_as_number",
        )
        # Join with toronto etiology
        .join(toronto_etiology, on="person_id", how="left")
        # Join with person to get gender and birth
        .join(
            person.select(["person_id", "gender_concept_name", "birth_datetime"]),
            on="person_id",
            how="left",
        )
        # Compute age
        .with_columns(
            (
                (pl.col("measurement_date") - pl.col("birth_datetime")).dt.total_days()
                / 365.25
            ).alias("age_years")
        )
        .select(
            "person_id",
            "age_years",
            "gender_concept_name",
            "toronto_etiology",
            "measurement_date",
            "measurement_source_value",
            "measurement_concept_shortname",
            "value_as_number",
        )
        .sort(
            [
                "person_id",
                "measurement_date",
                "measurement_concept_shortname",
            ]
        )
    )

    return scores_raw


def retrieve_transp_dates(omopdata):

    proc = omopdata["proc_raw"]

    # Miramos si está el código de transplante de hígado
    COD_TRANSPLANTE = [
        "0FY00Z0",  # Trasplante de hígado, alogénico, abordaje abierto
        "0FY00Z1",  # Trasplante de hígado, singénico, abordaje abierto
    ]
    patients_trasplant = (
        (
            proc.filter(pl.col("procedure_source_value").is_in(COD_TRANSPLANTE))
            .select("person_id", "procedure_date")
            .rename({"procedure_date": "transplant_date"})
        )
        .group_by("person_id")
        .agg(pl.all().sort_by("transplant_date").first())
    )

    return patients_trasplant


def retrieve_shunt_patients(omopdata):

    proc = omopdata["proc_raw"]

    # Codes for shunt procedure
    COD_SHUNT = [
        "06183J4",  # Derivación de vena porta a vena hepática, con sustituto sintético, abordaje percutáneo
        "06184J4",  # Derivación de vena porta a vena hepática, con sustituto sintético, abordaje endoscópico percutáneo
        "06183DY",  # Derivación de vena porta a vena hepática, con sustituto sintético, abordaje percutáneo
        "06184DY",  # Derivación de vena porta a vena hepática, con sustituto sintético, abordaje endoscópico percutáneo
    ]
    patients_shunt = (
        (
            proc.filter(pl.col("procedure_source_value").is_in(COD_SHUNT))
            .select("person_id", "procedure_date")
            .rename({"procedure_date": "shunt_date"})
        )
        .group_by("person_id")
        .agg(pl.all().sort_by("shunt_date").first())
    )

    return patients_shunt


def gen_events_raw(omopdata, verbose=0) -> pl.DataFrame:

    # These prepare each table to be exactly how it should
    person = prepare_person(omopdata)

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

    # Retrieve the cirrhosis and transplant dates
    cirrhosis_dates = retrieve_cirrhosis_dates()
    transplant_dates = retrieve_transp_dates(omopdata)
    shunt_patients = retrieve_shunt_patients(omopdata)

    events_raw = (
        person.join(outcome, on="person_id", how="left")
        .join(cirrhosis_dates, on="person_id", how="left")
        .join(transplant_dates, on="person_id", how="left")
        .join(shunt_patients, on="person_id", how="left")
        .select(
            "person_id",
            "birth_datetime",
            "cirrhosis_date",
            "hcc_date",
            "death_date",
            "transplant_date",
            "shunt_date",
            "outcome",
        )
        .unique()
    )

    # Clean patients without cirrhosis
    n_initial = events_raw["person_id"].n_unique()
    print(f"Initial patients:            {n_initial:>7}")
    val = events_raw["cirrhosis_date"].count()
    print(f" Patients with cirrhosis:    {val:>7} ({val/n_initial*100:>4.1f}%)")
    val = events_raw["hcc_date"].count()

    events_raw = events_raw.filter(pl.col("cirrhosis_date").is_not_null())

    # Print verbosity stats
    if verbose > 0:
        n_initial = events_raw["person_id"].n_unique()
        print(f"Initial patients:            {n_initial:>7}")
        val = events_raw["hcc_date"].count()
        print(f" Patients with hcc:          {val:>7} ({val/n_initial*100:>4.1f}%)")
        val = events_raw["death_date"].count()
        print(f" Patients deceased:          {val:>7} ({val/n_initial*100:>4.1f}%)")
        val = events_raw["transplant_date"].count()
        print(f" Patients with transplants:  {val:>7} ({val/n_initial*100:>4.1f}%)")
        val = events_raw["shunt_date"].count()
        print(f" Patients with shunt proc.:  {val:>7} ({val/n_initial*100:>4.1f}%)")

    return events_raw
