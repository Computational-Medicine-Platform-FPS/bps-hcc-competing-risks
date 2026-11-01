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

from src.scores.score_computation import THRI_ETIOLOGY_POINTS
from src.utils.icd import cirrhosis_dates, translate_icd9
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


def load_exp_omopdata(rev: str, stage="population_clean"):

    # Load raw data
    with dvc.api.open(f"data/{stage}/CONCEPT.parquet", rev=rev, mode="rb") as f:
        concept = pl.read_parquet(f)
    with dvc.api.open(f"data/{stage}/LOCATION.parquet", rev=rev, mode="rb") as f:
        location = pl.read_parquet(f)
    with dvc.api.open(f"data/{stage}/PERSON.parquet", rev=rev, mode="rb") as f:
        person_raw = pl.read_parquet(f)
    with dvc.api.open(f"data/{stage}/DEATH.parquet", rev=rev, mode="rb") as f:
        death = pl.read_parquet(f)
    with dvc.api.open(
        f"data/{stage}/CONDITION_OCCURRENCE.parquet", rev=rev, mode="rb"
    ) as f:
        condition_raw = pl.read_parquet(f)
    with dvc.api.open(f"data/{stage}/MEASUREMENT.parquet", rev=rev, mode="rb") as f:
        measurement_raw = pl.read_parquet(f)
    with dvc.api.open(
        f"data/{stage}/PROCEDURE_OCCURRENCE.parquet", rev=rev, mode="rb"
    ) as f:
        proc_raw = pl.read_parquet(f)
    with dvc.api.open(f"data/{stage}/outcome.parquet", rev=rev, mode="rb") as f:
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
    )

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
    # Bilirubin (CLC00522) is delivered in umol/L, the unit ALBI and aMAP take.
    return measurement.with_columns(
        # Asparte
        pl.when(pl.col("measurement_source_value") == "CLC00541")
        .then(pl.col("value_as_number") / 0.0167)
        .otherwise(pl.col("value_as_number")),
    ).with_columns(
        # Alanine
        pl.when(pl.col("measurement_source_value") == "CLC00542")
        .then(pl.col("value_as_number") / 0.0167)
        .otherwise(pl.col("value_as_number")),
    )


# THRI etiology categories (Sharma et al., J Hepatol 2018;68:92-99, Table 3), as
# ICD-10-CM prefixes of condition_source_value (ICD-9-CM records translated,
# see src/utils/icd.py). Same codes as the paper's
# description table, restricted where that table is broader than the category:
# K76.0 (fatty liver) rather than all of K76, which includes portal hypertension.
THRI_ETIOLOGY_CODES = {
    "HCV": ["B17.1", "B18.2", "B19.2"],
    "HBV": ["B16", "B17.0", "B18.0", "B18.1", "B19.1"],
    # Steatohepatitis: alcohol-related and non-alcoholic fatty liver disease.
    "Steatohepatitis": ["K70", "K75.81", "K76.0"],
    # Autoimmune: autoimmune hepatitis, primary biliary cholangitis, PSC.
    "Autoimmune": ["K75.4", "K74.3", "K83.01"],
    # Other: haemochromatosis, Wilson's, alpha-1 antitrypsin deficiency, porphyria.
    "Other": ["E83.11", "E83.01", "E88.01", "E80.0", "E80.1", "E80.2"],
}
# Chronic-pathology records, as for the EBM's condition features
# (featurize_params: flag_icd10cm_groups, included_type_concepts).
CHRONIC_TYPE_CONCEPT = 32840


def _thri_etiology_timeline(categories: pl.DataFrame, col: str) -> pl.DataFrame:
    """From each date on, the etiology with the most THRI points recorded so far,
    as the score's derivation classed viral hepatitis with steatohepatitis as
    viral. One row per patient and date on which that etiology changes, sorted
    by date for an as-of join."""
    points = pl.col(col).replace_strict(THRI_ETIOLOGY_POINTS, return_dtype=pl.Int16)
    return (
        categories.group_by("person_id", col)
        .agg(pl.col("etiology_date").min())
        .sort("person_id", "etiology_date", points, col)
        .filter(points == points.cum_max().over("person_id"))
        .group_by("person_id", "etiology_date", maintain_order=True)
        .last()
        .sort("etiology_date")
    )


def gen_toronto_etiology(omopdata: dict) -> list[pl.DataFrame]:
    """THRI etiology from ICD-10-CM codes, read as the EBM reads them:
    chronic-pathology records whose source concept is in ICD10CM, or in ICD9CM
    translated to ICD-10-CM. Returns the timelines of toronto_etiology and
    toronto_etiology_hcv_cured.

    THRI gives hepatitis C after sustained virological response 0 points, but
    diagnosis codes do not record SVR. toronto_etiology scores every HCV patient
    as viraemic, toronto_etiology_hcv_cured as cured: the true THRI lies between
    the two."""
    icd = omopdata["concept"].filter(
        pl.col("vocabulary_id").is_in(["ICD10CM", "ICD9CM"])
    )["concept_id"]
    condition = translate_icd9(
        omopdata["condition_raw"].filter(
            pl.col("condition_type_concept_id") == CHRONIC_TYPE_CONCEPT
        ),
        omopdata["concept"],
    ).filter(pl.col("condition_source_concept_id").is_in(icd.implode()))
    # A patient with no matching record by a date has no etiology then, which
    # the score counts as Other (cryptogenic). The prefixes are disjoint, so
    # each record matches at most one category.
    category = pl.coalesce(
        pl.when(
            pl.any_horizontal(
                pl.col("condition_source_value").str.starts_with(p) for p in prefixes
            )
        ).then(pl.lit(name))
        for name, prefixes in THRI_ETIOLOGY_CODES.items()
    )
    categories = condition.select(
        "person_id",
        pl.col("condition_start_date").alias("etiology_date"),
        category.alias("toronto_etiology"),
    ).drop_nulls()
    cured = categories.select(
        "person_id",
        "etiology_date",
        pl.col("toronto_etiology")
        .replace("HCV", "HCV_SVR")
        .alias("toronto_etiology_hcv_cured"),
    )
    return [
        _thri_etiology_timeline(categories, "toronto_etiology"),
        _thri_etiology_timeline(cured, "toronto_etiology_hcv_cured"),
    ]


def retrieve_cirrhosis_dates() -> pl.DataFrame:
    """The first cirrhosis record of each patient, at any date, as the cohort
    defines it (src/utils/icd.py)."""
    return cirrhosis_dates(
        pl.read_parquet("data/raw/CONDITION_OCCURRENCE.parquet"),
        pl.read_parquet("data/raw/CONCEPT.parquet"),
    )


def gen_scores_raw(omopdata) -> pl.DataFrame:

    # Prepare person
    person = prepare_person(omopdata)

    # Load measurements and fix units
    measurement = prepare_measurement(omopdata)
    measurement_fixed = fix_measurements(measurement)

    # This prepares the etiology timelines from condition_occurrence
    etiology_timelines = gen_toronto_etiology(omopdata)

    # start with measurement to have every possible measurement date
    scores_raw = measurement_fixed.select(
        "person_id",
        "measurement_date",
        "measurement_source_value",
        "measurement_concept_shortname",
        "value_as_number",
    ).sort("measurement_date")
    # THRI etiology as recorded on or before each measurement date, so the score
    # at a landmark uses no later diagnosis, as the EBM's features do not.
    for timeline in etiology_timelines:
        scores_raw = scores_raw.join_asof(
            timeline.with_columns(
                pl.col("etiology_date").cast(scores_raw.schema["measurement_date"])
            ),
            left_on="measurement_date",
            right_on="etiology_date",
            by="person_id",
            check_sortedness=False,
        ).drop("etiology_date")
    scores_raw = (
        scores_raw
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
            "toronto_etiology_hcv_cured",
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
