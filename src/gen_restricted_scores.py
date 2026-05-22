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
import sys

import polars as pl

from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params


def process_survival_data(data_survival):
    """
    Process survival data by computing time intervals and deduplicating.

    Calculates time from index to end date, converts to months, filters
    positive durations, and keeps the first record per person.

    Parameters
    ----------
    data_survival : pl.DataFrame
        Input DataFrame with columns 'person_id', 'index_date', and 'end_date'.

    Returns
    -------
    pl.DataFrame
        Processed DataFrame with added columns 'days_since_index' (days) and
        'months_to_end_date (months)', filtered for positive durations, with
        one row per person_id (earliest index_date).
    """

    return (
        data_survival.drop_nulls(subset=["index_date", "end_date"])
        .with_columns(
            (pl.col("end_date") - pl.col("index_date"))
            .dt.total_days()
            .alias("days_since_index_date")
        )
        .with_columns(
            (pl.col("days_since_index_date") / 30).alias("months_since_index_date")
        )
        .filter(pl.col("months_since_index_date") > 0)
        # Get the only the first row per person (first index_date)
        .group_by("person_id")
        .agg(pl.all().sort_by("index_date").first())
    )


# %%
def main(
    params_file="./params.yaml", params_segment_file: str = "./params_segmentation.yaml"
):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    segmentation_params = read_params(params_segment_file)
    gen_params = params["general_params"]
    restricted_score_params = params["restricted_score_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir_scores = repo_data_folder / "scores_raw/"
    output_dir = repo_data_folder / "scores_restricted/"
    os.makedirs(output_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # %%
    # Early exit
    if not restricted_score_params:
        print(" Stage parameters not defined. Closing up early.")
        # -- Restore original stdout and close file -----------------------
        sys.stdout = original_stdout
        tee.close()

        return

    # %%
    # -- Print params info --------------------------------------------
    print("Parameters used:", flush=True)
    for pname, pvalue in restricted_score_params.items():
        print_params(pname, pvalue)

    # %%
    # -- load relevant tables -----------------------------------------
    print("Loading scores and events...", flush=True)
    scores = pl.read_parquet(input_dir_scores / "scores.parquet")
    events = pl.read_parquet(input_dir_scores / "events.parquet")

    for set_score in segmentation_params["score_segmentation"]:
        # Make sure the requested score is present
        assert set_score in scores.columns, f"{set_score} not computed. Check for typos"

        # %%
        print(f"Limiting {set_score} records...", flush=True)
        n_initial = events.shape[0]
        print(f" {n_initial:>6} initial patients loaded")

        # Restrict scores to only ppl with records
        restricted_scores = (
            scores.select(["person_id", "measurement_date", set_score])
            .drop_nulls()
            .rename({"measurement_date": "index_date"})
        )

        date_to_pick = restricted_score_params.get("date_to_pick", "first")
        if date_to_pick == "first":
            restricted_scores = restricted_scores.group_by("person_id").agg(
                pl.all().sort_by("index_date").first()
            )
        elif date_to_pick == "last":
            restricted_scores = restricted_scores.group_by("person_id").agg(
                pl.all().sort_by("index_date").last()
            )

        # Join with events to get the events of remaining patients
        restricted_score_tmp = restricted_scores.join(
            events, on="person_id", how="left"
        )

        print(
            f" {n_initial-restricted_score_tmp.shape[0]:>6} patients without",
            f"{set_score} records were removed",
        )

        # %%
        # Add durations columns
        n_initial = restricted_score_tmp.shape[0]
        restricted_score_tmp = process_survival_data(restricted_score_tmp)
        print(
            f" {n_initial-restricted_score_tmp.shape[0]:>6} patients without",
            "valid records before index_date were removed",
        )

        # %%
        # -- Filter hcc patients at index_point (start of the study) ------
        if restricted_score_params["remove_patients_6_month_index_to_hcc"]:

            # If a patient has less than 6 months between the measurement (index_date)
            # and the hcc_date, he might have it already, so we remove them
            n_initial = restricted_score_tmp.shape[0]
            restricted_score_tmp = restricted_score_tmp.filter(
                pl.col("hcc_date").is_null()
                | ((pl.col("hcc_date") - pl.col("index_date")).dt.total_days() >= 180)
            )

            print(
                f" {n_initial-restricted_score_tmp.shape[0]:>6} patients with less than 6 months",
                f"between {set_score} date and hcc date were removed.",
            )

            # Now we create a new column, months_since_landmark, to account for the fact
            # that no hcc happens until 6 months since the measurement, because we removed them.
            n_initial = restricted_score_tmp.shape[0]
            restricted_score_tmp = restricted_score_tmp.with_columns(
                (pl.col("months_since_index_date") - 6).alias("months_since_landmark")
            ).filter(pl.col("months_since_landmark") > 0)

            print(
                f" {n_initial-restricted_score_tmp.shape[0]:>6} patients were also removed",
                "due to negative months_since_landmark.",
            )

        # %%
        # -- Save -----------------------------------------------------
        restricted_score_tmp.write_parquet(
            output_dir / f"restricted_{set_score}.parquet"
        )

        print(f" {restricted_score_tmp.shape[0]:>6} patients remaining.", flush=True)
        print(f" Saved as: restricted_{set_score}.parquet", flush=True)

    # %%
    # -- Restore original stdout and close file -----------------------
    print("Done!")
    sys.stdout = original_stdout
    tee.close()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generates a subset table with valid records for each score"
    )
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    parser.add_argument(
        "--parameters_file_segmentation",
        type=str,
        help="Score segmentation parameters file",
        default="./params_segmentation.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file, args.parameters_file_segmentation)
    # %%
