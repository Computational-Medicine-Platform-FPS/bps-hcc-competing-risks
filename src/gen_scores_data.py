"""
Code to compute scores from the literature in the pipeline.

The patients are the study cohort (src/cohort.py) who are eligible at some date,
from the cleaned data rather than the training population: the comparison with
the scores selects its landmarks through the same rule as training, at the
landmark. The exclusions (under 18, transplant, TIPS, cancer) are that rule's,
applied at each prediction date, not at any date.
"""

# %%
import argparse
import os
import pathlib
import sys

import polars as pl

from src.cohort import cohort_table, eligible_at
from src.scores.dataprep import gen_scores_raw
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

    return {
        "concept": concept,
        "location": location,
        "person_raw": person_raw,
        "death": death,
        "condition_raw": condition_raw,
        "proc_raw": proc_raw,
        "measurement_raw": measurement_raw,
    }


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
    input_dir = repo_data_folder / "clean/"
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
    # The cohort, restricted to those eligible at some date: at entry, since
    # eligibility only ends once lost
    events = cohort_table(input_dir, params).filter(eligible_at(pl.col("entry_date")))
    omopdata = {
        name: (
            df.filter(pl.col("person_id").is_in(events["person_id"].implode()))
            if "person_id" in df.columns
            else df
        )
        for name, df in omopdata.items()
    }

    if verbose_lvl > 0:
        print(f"{omopdata['person_raw']['person_id'].n_unique()} patients loaded.")

    # %%
    print("Processing scores... ", flush=True, end="")
    scores_raw = gen_scores_raw(omopdata)
    if verbose_lvl > 0:
        print(f"{scores_raw.shape[0]} raw measurements.")

    df_scores = prepare_scores_data(scores_raw, segmentation_params)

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
    print(f" Due to hcc:                 {val:>7} ({val / remaining * 100:>4.1f}%)")
    val = events.filter(pl.col("event") == 2).n_unique()
    print(f" Due to death or transplant: {val:>7} ({val / remaining * 100:>4.1f}%)")
    # val = events.filter(pl.col("event") == 3).n_unique()
    # print(f" Due to transplant:          {val:>7} ({val/remaining*100:>4.1f}%)")
    val = events.filter(pl.col("event") == 0).n_unique()
    print(f" Censored:                   {val:>7} ({val / remaining * 100:>4.1f}%)")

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
