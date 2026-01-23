"""
This script restricts the data for each patient to a time window preceding their
respective index_date.

In this case the index_date is defined by a measurement_date from a precomputed
score. See ./gen_scores_data.py
"""

# %%
import argparse
import os
import pathlib
import shutil
import sys

import polars as pl

from src.utils.files import read_params
from src.utils.tables import get_date_columns, getfilter_type_concept
from src.utils.TeeOutput import TeeOutput, print_params


# %%
def main(params_file="./params.yaml"):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    set_history_score_params = params["set_history_score_params"]
    static_type_concept_ids = params["set_population_params"]["static_type_concept_ids"]
    history = params["set_history_params"]["history"]

    # Some tables have dates, but they should not be restricted
    ignored_tables = [
        "PERSON",
        "PROVIDER",
        "CONCEPT",
        "CONCEPT_RELATIONSHIP",
        "VOCABULARY",
        "COHORT_DEFINITION",
        "COHORT",
        "CDM_SOURCE",
        "OBSERVATION_PERIOD",
        "output",
        "LOCATION",
    ]
    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_omop = repo_data_folder / "population_clean/"
    input_dir_scores = repo_data_folder / "scores_raw/"
    output_dir = repo_data_folder / "scores_history/"
    os.makedirs(output_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # %%
    # -- Print params info --------------------------------------------
    print("Parameters used:", flush=True)
    for pname, pvalue in set_history_score_params.items():
        print_params(pname, pvalue)

    print("Ignored_tables are:", flush=True)
    for table in ignored_tables:
        print(f" {table}")

    # %%
    # -- load relevant tables -----------------------------------------
    print("Loading scores and events...", flush=True)
    scores = pl.read_parquet(input_dir_scores / "scores.parquet")
    events = pl.read_parquet(input_dir_scores / "events.parquet")

    # Make sure the requested score is present
    set_score = set_history_score_params["score"]
    assert set_score in scores.columns, f"{set_score} not computed. Check for typos"

    # %%
    print(f"Limiting to {set_history_score_params['score']} records...", flush=True)
    n_initial = events.shape[0]
    print(f" {n_initial:>6} initial patients loaded")

    # Restrict scores to only ppl with records
    restricted_scores = (
        scores.select(["person_id", "measurement_date", set_score])
        .drop_nulls()
        .rename({"measurement_date": "index_date"})
    )

    date_to_pick = set_history_score_params.get("date_to_pick", "first")
    if date_to_pick == "first":
        restricted_scores = restricted_scores.group_by("person_id").agg(
            pl.all().sort_by("index_date").first()
        )
    elif date_to_pick == "last":
        restricted_scores = restricted_scores.group_by("person_id").agg(
            pl.all().sort_by("index_date").last()
        )

    # Restrict events to patients with score records
    restricted_events = events.filter(
        pl.col("person_id").is_in(restricted_scores["person_id"].to_list())
    )

    print(
        f" {n_initial-restricted_events.shape[0]:>6} patients without a",
        f"{set_history_score_params['score']} record were removed",
    )

    # %%
    # -- Rebuild new outcome.parquet ----------------------------------

    # We are going to use the measurement_date of the chosen score as the
    # index_date
    outcome = (
        restricted_scores.drop(set_score)
        .join(
            events.select("person_id", "outcome", "event", "end_date"),
            on="person_id",
            how="left",
        )
        .drop_nulls()
    )

    # %%
    # -- Filter hcc patients at index_point (start of the study) ------
    # If a patient has less than 6 months between the measurement (index_date)
    # and the hcc_date, he might have it already, so we remove them
    n_initial = restricted_events.shape[0]
    outcome = (
        outcome.join(
            restricted_events.select("person_id", "hcc_date"),
            on="person_id",
            how="left",
        )
        .filter(
            pl.col("hcc_date").is_null()
            | ((pl.col("hcc_date") - pl.col("index_date")).dt.total_days() >= 180)
        )
        .drop("hcc_date")
    )

    # Restrict to patients still in outcome
    restricted_events = restricted_events.filter(
        pl.col("person_id").is_in(outcome["person_id"].to_list())
    )
    restricted_scores = restricted_scores.filter(
        pl.col("person_id").is_in(outcome["person_id"].to_list())
    )

    print(
        f" {n_initial-restricted_events.shape[0]:>6} patients with less than 6 months",
        f"between {set_history_score_params['score']} date and hcc date were removed.",
    )

    # %%
    # -- Save -------------------------------------------------
    restricted_events.write_parquet(output_dir / "events.parquet")
    restricted_scores.write_parquet(output_dir / "scores.parquet")
    outcome.write_parquet(output_dir / "outcome.parquet")

    print(f" {restricted_events.shape[0]:>6} patients remaining.", flush=True)

    # %%
    # -- Restrict to history window -----------------------------------
    # Iterate over OMOP tables and erase any records outside the validation range
    print("Processing files...")

    file_list = os.listdir(input_dir_omop)
    file_list = [f for f in file_list if f.endswith(".parquet")]
    file_list.remove("outcome.parquet")

    for f in file_list:
        table_name = f.split(".")[0]

        # -- Do not process if we should not filter dates on this table
        if table_name in ignored_tables:
            shutil.copyfile(
                input_dir_omop / f,
                output_dir / f,
            )
            continue

        # -- Read the file
        print(f" Processing {table_name}")
        df = pl.read_parquet(input_dir_omop / f)
        df = df.drop("__index_level_0__", strict=False)

        # -- Tranform table so it reflects number of days instead of dates
        start_date_col, _end_date_col = get_date_columns(df)

        df = df.join(outcome, on="person_id", how="inner").with_columns(
            days_to_index=(
                pl.col("index_date") - pl.col(start_date_col)
            ).dt.total_days()
        )

        # -- Do the filtering -----------------------------------------
        # Removes any info after index_date
        df = df.filter(pl.col("days_to_index") >= 0)
        # Set filter to erase records before history
        hist_filter = pl.col("days_to_index") <= history
        # But set filter to keep static type_concept_ids
        type_concept_filter = getfilter_type_concept(df, static_type_concept_ids)

        # Apply the filtering
        df = df.filter(hist_filter | type_concept_filter)

        # -- Remove columns from df_index to prevent data leaks
        outcome_cols = outcome.columns
        outcome_cols.remove("person_id")
        df = df.drop(outcome_cols)

        # -- Save
        df.write_parquet(output_dir / f)

    # %%
    # -- Restore original stdout and close file -----------------------
    print("Done!")
    sys.stdout = original_stdout
    tee.close()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generates history omop data from an index_date retrieved from scores"
    )
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    args = parser.parse_args()

    args = parser.parse_args()
    main(args.parameters_file)
    # %%
