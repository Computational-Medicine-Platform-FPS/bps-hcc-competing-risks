"""
Code to compute scores from the literature in the pipeline.
"""

# %%
import argparse
import os
import pathlib
import sys

import pandas as pd
import polars as pl

from src.scores.dataprep import (
    fix_measurements,
    gen_toronto_etiology,
    join_data,
    prepare_measurement,
    prepare_person,
)
from src.scores.score_A3B import calculate_a3b_score
from src.scores.score_computation import (
    calculate_albi_score,
    calculate_amap_score,
    calculate_apri_score,
    calculate_fib4_score,
    calculate_toronto_score,
    pivot_data,
)
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params


def load_data(input_dir) -> dict:
    """Loads all relevantdata as a dictionary

    Returns
    -------
    _type_
        _description_
    """
    # Load raw data
    concept = pl.read_parquet(input_dir / "CONCEPT.parquet")
    location = pl.read_parquet(input_dir / "LOCATION.parquet")
    person_raw = pl.read_parquet(input_dir / "PERSON.parquet")
    death = pl.read_parquet(input_dir / "DEATH.parquet")
    condition_raw = pl.read_parquet(input_dir / "CONDITION_OCCURRENCE.parquet")
    measurement_raw = pl.read_parquet(input_dir / "MEASUREMENT.parquet")
    outcome = pl.read_parquet(input_dir / "outcome.parquet")

    return {
        "concept": concept,
        "location": location,
        "person_raw": person_raw,
        "death": death,
        "condition_raw": condition_raw,
        "measurement_raw": measurement_raw,
        "outcome": outcome,
    }


def prepare_raw_data(omopdata) -> pl.DataFrame:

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

    # Join person, outcome and measurement to have a unique dataframe with everything relevant
    df_raw = join_data(outcome, person, toronto_etiology, measurement_fixed)

    return df_raw


def prepare_scores_data(df_raw) -> pl.DataFrame:

    # Define codes used in score computation
    req_measurements = [
        "CLC00198",  # Platelets
        "CLC00504",  # Creatinine
        "CLC00506",  # Sodium
        "CLC00522",  # Bilirubin.total
        "CLC00541",  # Aspartate aminotransferase
        "CLC00606",  # Albumin
        "CLC00542",  # Alanine aminotransferase
        "CLC00813",  # Alpha-1-fetoprotein.tumor marker [Mass/volume] in Serum or Plasma
    ]

    df_scores = pivot_data(df_raw, req_measurements)

    # Compute the scores
    df_scores = calculate_a3b_score(df_scores)
    df_scores = calculate_albi_score(df_scores)
    df_scores = calculate_amap_score(df_scores)
    df_scores = calculate_apri_score(df_scores)
    df_scores = calculate_fib4_score(df_scores)
    df_scores = calculate_toronto_score(df_scores)

    return df_scores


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


def compute_durations_events(df_scores, cirrhosis_dates) -> pl.DataFrame:

    durations = (
        (
            cirrhosis_dates.join(
                df_scores.select(
                    "person_id", "hcc_date", "death_date", "outcome"
                ).unique(),
                on="person_id",
                how="right",
            )
            .with_columns(
                # Assign outcome: 1 for HCC, 2 for death, 0 for neither
                pl.when(pl.col("outcome") == 1)
                .then(pl.lit(1))
                .when((pl.col("outcome") == 0) & (pl.col("death_date").is_not_null()))
                .then(pl.lit(2))
                .otherwise(pl.lit(0))
                .alias("event")
            )
            .with_columns(
                # Assign end_date based on the new event col
                pl.when(pl.col("event") == 1)
                .then(pl.col("hcc_date"))
                .when(pl.col("event") == 2)
                .then(pl.col("death_date"))
                .otherwise(pl.datetime(2023, 12, 31))
                .alias("end_date")
            )
            .with_columns(
                # Compute the time between cirrhosis diagnosis and hcc_date
                (pl.col("end_date") - pl.col("cirrhosis_date"))
                .dt.total_days()
                .alias("duration")
            )
            # Remove ppl with less than 6 months between cirrhosis and hcc
            .filter(pl.col("duration") >= 180)
        )
        .with_columns((pl.col("duration") / 30).alias("duration (months)"))
        .select(
            "person_id",
            "cirrhosis_date",
            "hcc_date",
            "death_date",
            "end_date",
            "outcome",
            "event",
            "duration",
            "duration (months)",
        )
    )

    return durations


# %%
def main(params_file: str = "./params.yaml"):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    save_dir = repo_data_folder / "scores_raw/"
    os.makedirs(save_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # %%
    print("Reading data...", flush=True)
    # This loads all necessary tables in a dictionary
    input_dir = repo_data_folder / "population_clean/"
    omopdata = load_data(input_dir)

    # Prepare data
    df_raw = prepare_raw_data(omopdata)

    # %%
    print("Processing scores...", flush=True)
    df_scores = prepare_scores_data(df_raw)

    # %%
    print("Processing durations and events...", flush=True)
    cirrhosis_dates = compute_cirrhosis_dates(omopdata)
    durations = compute_durations_events(df_scores, cirrhosis_dates)

    # %%
    print("Saving data...", flush=True)
    durations.write_parquet(save_dir / "durations_events.parquet")
    df_scores = df_scores.drop(["outcome", "hcc_date", "death_date"])
    df_scores.to_pandas().to_parquet(save_dir / "scores.parquet")

    # %%
    # -- Restore original stdout and close file -----------------------
    print("Done!", flush=True)
    sys.stdout = original_stdout
    tee.close()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generates the score data")
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file)

    # %%
