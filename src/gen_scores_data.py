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
    proc_raw = pl.read_parquet(input_dir / "PROCEDURE_OCCURRENCE.parquet")
    measurement_raw = pl.read_parquet(input_dir / "MEASUREMENT.parquet")
    outcome = pl.read_parquet(input_dir / "outcome.parquet")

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


def apply_duration_filter(df, filter_cond, filter_msg, verbose=0):

    n_initial = df["person_id"].count()
    n_tmp = df.filter(filter_cond)["person_id"].n_unique()
    df = df.filter(filter_cond)

    if verbose > 0:
        print(f"- {n_initial-n_tmp:>5} {filter_msg} were removed.")

    return df


def filter_durations(durations_raw, verbose=0) -> pl.DataFrame:

    durations_filtered = durations_raw
    if verbose > 0:
        print("Patients filtered:")

    # polars filters are defined positive, so define this as
    # ppl you want to keep.
    # apply_duration_filter() will report what dropped after the
    # filtering, not what you kept.
    # The key of the dict is the message that will be printed.
    # Be careful since it is kind of the oposite of the rule.
    filters = {
        "patients without cirrhosis date": pl.col("cirrhosis_date").is_not_null(),
        "patients under 18": (
            (pl.col("cirrhosis_date") - pl.col("birth_datetime")).dt.total_days()
            / 365.5
        )
        >= 18,
        "patients with a transplant before cirrosis": (
            pl.col("transplant_date").is_null()
            | (pl.col("transplant_date") > pl.col("cirrhosis_date"))
        ),
    }

    # Filtering
    for filter_msg, filter_cond in filters.items():
        durations_filtered = apply_duration_filter(
            durations_filtered, filter_cond, filter_msg, verbose=verbose
        )

    if verbose > 0:
        val = durations_filtered["person_id"].n_unique()
        print(f"-> Remaining patients:       {val:>7}")

    return durations_filtered


def compute_durations_events(durations_raw, verbose=0) -> pl.DataFrame:

    durations = (
        durations_raw.with_columns(
            # Assign outcome: 1 for HCC, 2 for death, 3 for transplant, 0 for neither
            pl.when(pl.col("outcome") == 1)
            .then(pl.lit(1))
            .when((pl.col("outcome") == 0) & (pl.col("death_date").is_not_null()))
            .then(pl.lit(2))
            .when((pl.col("outcome") == 0) & (pl.col("transplant_date").is_not_null()))
            .then(pl.lit(2))
            .otherwise(pl.lit(0))
            .alias("event")
        )
        .with_columns(
            pl.when(
                pl.col("event").is_in([2, 3])
                & (pl.col("death_date") <= pl.col("transplant_date"))
            )
            .then(pl.lit(2))
            .when(
                pl.col("event").is_in([2, 3])
                & (pl.col("death_date") > pl.col("transplant_date"))
            )
            .then(pl.lit(3))
            .otherwise(pl.col("event"))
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

    if verbose > 0:
        print("Distribution of end dates:")
        remaining = durations["person_id"].n_unique()
        val = durations.filter(pl.col("event") == 1).n_unique()
        print(f" Due to hcc:                 {val:>7} ({val/remaining*100:>4.1f}%)")
        val = durations.filter(pl.col("event") == 2).n_unique()
        print(f" Due to death:               {val:>7} ({val/remaining*100:>4.1f}%)")
        val = durations.filter(pl.col("event") == 3).n_unique()
        print(f" Due to transplant:          {val:>7} ({val/remaining*100:>4.1f}%)")
        val = durations.filter(pl.col("event") == 0).n_unique()
        print(f" Censored:                   {val:>7} ({val/remaining*100:>4.1f}%)")

    return durations


# %%
def main(params_file: str = "./params.yaml"):

    # %%

    params_file: str = "./params.yaml"
    verbose = 1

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
    # Filtering
    durations_filtered = filter_durations(durations_raw, verbose=verbose_lvl)
    # Compute durations
    durations = compute_durations_events(durations_filtered, verbose=verbose_lvl)

    # %%
    print("Restricting to patients with both events and measurements...")
    final_ppl = set(df_scores["person_id"]).intersection(set(durations["person_id"]))
    df_scores = df_scores.filter(pl.col("person_id").is_in(final_ppl))
    durations = durations.filter(pl.col("person_id").is_in(final_ppl))
    if verbose_lvl > 0:
        print(f"-> {df_scores.shape[0]} remaining records")
        print(f"-> {df_scores['person_id'].n_unique()} unique patients")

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
