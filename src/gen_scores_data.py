"""
Code to compute scores from the literature in the pipeline.

Exclusion criteria are (see filter_events):
1. Patients with less that 18 years
2. Patients with previous liver transplant
3. Patients with procedure "desvío portosistémico intrahepático transyugular"
"""

# %%
import argparse
import os
import pathlib
import sys

import polars as pl

from src.scores.dataprep import gen_events_raw, gen_scores_raw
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


def filter_events(events_raw, verbose=0) -> pl.DataFrame:

    events_filtered = events_raw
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
        "patients with a shunt procedure": (pl.col("shunt_date").is_null()),
    }

    # Filtering
    for filter_msg, filter_cond in filters.items():
        events_filtered = apply_duration_filter(
            events_filtered, filter_cond, filter_msg, verbose=verbose
        )

    if verbose > 0:
        val = events_filtered["person_id"].n_unique()
        print(f"-> Remaining patients:       {val:>7}")

    return events_filtered


def process_events(events_raw) -> pl.DataFrame:

    events = (
        events_raw.with_columns(
            # Assign outcome: 1 for HCC, 2 for death, 2 for transplant, 0 for neither
            pl.when(pl.col("outcome") == 1)
            .then(pl.lit(1))
            .when((pl.col("outcome") == 0) & (pl.col("death_date").is_not_null()))
            .then(pl.lit(2))
            .when((pl.col("outcome") == 0) & (pl.col("transplant_date").is_not_null()))
            .then(pl.lit(2))
            .otherwise(pl.lit(0))
            .alias("event")
        )
        # .with_columns(
        #     # If patient has transplant before death, reassign transplant event
        #     pl.when(
        #         (pl.col("event") == 2)
        #         & (pl.col("transplant_date").is_not_null())
        #         & (pl.col("transplant_date") <= pl.col("death_date"))
        #     )
        #     .then(pl.lit(3))
        #     # If patient has death before transplant, reassign death event
        #     .when(
        #         (pl.col("event") == 3)
        #         & (pl.col("death_date").is_not_null())
        #         & (pl.col("death_date") <= pl.col("transplant_date"))
        #     )
        #     .then(pl.lit(2))
        #     .otherwise(pl.col("event"))
        #     .alias("event")
        # )
        .with_columns(
            # Assign end_date based on the new event col
            pl.when(pl.col("event") == 1)
            .then(pl.col("hcc_date"))
            .when(pl.col("event") == 2)
            .then(pl.col("death_date"))
            .otherwise(pl.datetime(2023, 12, 31))
            .alias("end_date")
        ).select(
            "person_id",
            "cirrhosis_date",
            "hcc_date",
            "death_date",
            "end_date",
            "outcome",
            "event",
        )
    )

    return events


# %%
def main(
    params_file: str = "./params.yaml",
    params_segment_file: str = "./params_segmentation.yaml",
):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    segmentation_params = read_params(params_segment_file)
    gen_params = params["general_params"]
    verbose_lvl = 1

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "population_clean/"
    save_dir = repo_data_folder / "scores_raw/"
    os.makedirs(save_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # %%
    # Early exit
    if not segmentation_params:
        print(" Stage parameters not defined. Closing up early.")
        # -- Restore original stdout and close file -----------------------
        sys.stdout = original_stdout
        tee.close()

        return

    # %%
    print("Params used:", flush=True)
    for pname, pvalue in params["initial_clean_params"].items():
        print_params(pname, pvalue)
    for pname, pvalue in params["set_population_params"].items():
        print_params(pname, pvalue)

    # %%
    print("Loading data... ", flush=True, end="")
    # This loads all necessary tables in a dictionary
    omopdata = load_data(input_dir)

    if verbose_lvl > 0:
        print(f"{omopdata['person_raw']['person_id'].n_unique()} patients loaded.")

    # %%
    print("Processing scores... ", flush=True, end="")
    scores_raw = gen_scores_raw(omopdata)
    if verbose_lvl > 0:
        print(f"{scores_raw.shape[0]} raw measurements.")

    df_scores = prepare_scores_data(scores_raw, segmentation_params)

    # %%
    print("Processing events...", flush=True)
    events_raw = gen_events_raw(omopdata, verbose=verbose_lvl)
    # Filtering
    events_filtered = filter_events(events_raw, verbose=verbose_lvl)
    # Compute events
    events = process_events(events_filtered)

    # %%
    print("Restricting to patients with both events and measurements...")
    final_ppl = set(df_scores["person_id"]).intersection(set(events["person_id"]))
    df_scores = df_scores.filter(pl.col("person_id").is_in(final_ppl))
    events = events.filter(pl.col("person_id").is_in(final_ppl))
    if verbose_lvl > 0:
        print(f"-> {df_scores.shape[0]} remaining records")
        print(f"-> {df_scores['person_id'].n_unique()} unique patients")

    # %%
    print("Distribution of end dates:")
    remaining = events["person_id"].n_unique()
    val = events.filter(pl.col("event") == 1).n_unique()
    print(f" Due to hcc:                 {val:>7} ({val/remaining*100:>4.1f}%)")
    val = events.filter(pl.col("event") == 2).n_unique()
    print(f" Due to death or transplant: {val:>7} ({val/remaining*100:>4.1f}%)")
    # val = events.filter(pl.col("event") == 3).n_unique()
    # print(f" Due to transplant:          {val:>7} ({val/remaining*100:>4.1f}%)")
    val = events.filter(pl.col("event") == 0).n_unique()
    print(f" Censored:                   {val:>7} ({val/remaining*100:>4.1f}%)")

    # %%
    print("Saving data...", flush=True)
    events.write_parquet(save_dir / "events.parquet")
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
    parser.add_argument(
        "--parameters_file_segmentation",
        type=str,
        help="Score segmentation parameters file",
        default="./params_segmentation.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file, args.parameters_file_segmentation)

    # %%
