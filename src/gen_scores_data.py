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

from src.scores.dataprep import gen_durations_raw, gen_scores_raw
from src.scores.score_computation import prepare_scores_data
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params


def load_data(input_dir) -> dict:
    """Loads all relevant data as a dictionary"""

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


def compute_durations_events(durations_raw, verbose=0) -> pl.DataFrame:

    durations = (
        durations_raw.with_columns(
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

    n_initial = durations["person_id"].count()
    # Keep only ppl with more than 6 months between cirrhosis and hcc
    filter_less6months = pl.col("duration") >= 180
    n_6monhts = durations.filter(filter_less6months)["person_id"].n_unique()
    # Keep only ppl with cirrhosis
    filter_noncirrhosis = pl.col("cirrhosis_date").is_not_null()
    n_cirrhosis = durations.filter(filter_noncirrhosis)["person_id"].n_unique()

    durations = durations.filter(filter_less6months | filter_noncirrhosis)

    if verbose > 0:
        print("Patients filtered")
        print(
            f"- {n_initial-n_cirrhosis:>5}",
            "patients without cirrhosis date were removed.",
        )
        print(
            f"- {n_initial-n_6monhts:>5}",
            "patients with less than 6 months between cirrhosis and hcc were removed.",
        )
        val = durations["person_id"].n_unique()
        print(f"-> Remaining patients:       {val:>7}")

    if verbose > 0:
        print("Distribution of end dates:")
        remaining = durations["person_id"].n_unique()
        val = durations.filter(pl.col("event") == 1).n_unique()
        print(f" Due to hcc:                 {val:>7} ({val/remaining*100:>4.1f}%)")
        val = durations.filter(pl.col("event") == 2).n_unique()
        print(f" Due to death:               {val:>7} ({val/remaining*100:>4.1f}%)")
        val = durations.filter(pl.col("event") == 0).n_unique()
        print(f" Censored:                   {val:>7} ({val/remaining*100:>4.1f}%)")

    return durations


# %%
def main(params_file: str = "./params.yaml"):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    verbose_lvl = 1

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    save_dir = repo_data_folder / "scores_raw/"
    os.makedirs(save_dir, exist_ok=True)

    # %%
    print("Params used:", flush=True)
    for pname, pvalue in params["general_params"].items():
        print_params(pname, pvalue)
    for pname, pvalue in params["initial_clean_params"].items():
        print_params(pname, pvalue)
    for pname, pvalue in params["set_population_params"].items():
        print_params(pname, pvalue)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # %%
    print("Loading data... ", flush=True, end="")
    # This loads all necessary tables in a dictionary
    input_dir = repo_data_folder / "population_clean/"
    omopdata = load_data(input_dir)

    if verbose_lvl > 0:
        print(f"{omopdata['person_raw']['person_id'].n_unique()} patients loaded.")

    # %%
    print("Processing scores... ", flush=True, end="")
    scores_raw = gen_scores_raw(omopdata)
    if verbose_lvl > 0:
        print(f"{scores_raw.shape[0]} raw measurements.")

    df_scores = prepare_scores_data(scores_raw, verbose=verbose_lvl)

    # %%
    print("Processing durations and events...", flush=True)
    durations_raw = gen_durations_raw(omopdata, verbose=verbose_lvl)
    durations = compute_durations_events(durations_raw, verbose=verbose_lvl)

    # %%
    print("Saving data...", flush=True)
    durations.write_parquet(save_dir / "durations_events.parquet")
    df_scores.to_pandas().to_parquet(save_dir / "scores.parquet")
    # |-> Polars parquet gave issues when loading scores.parquet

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
