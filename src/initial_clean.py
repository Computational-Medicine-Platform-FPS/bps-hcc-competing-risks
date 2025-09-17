"""
This scripts iterates over the raw data to remove patients or records
that should not be present in the dataset.

This script has no parameters due to the heterogenity of projects. However,
for the pipeline to work, the next stage needs all tables.
At the end of this script, all tables must be present in the save_dir,
whether they were processed or not.
"""

import argparse
import os
import pathlib
import shutil
import sys

import polars as pl

from src.utils.files import read_params, read_raw_table
from src.utils.TeeOutput import TeeOutput, print_params

# %%


def get_patients_with_hcc_without_cirrhosis():
    """Some patients have hepatocarcinoma, but do not have
    a record for cirrhosis. These do not fit the criteria
    of the project so we are removed."""

    # -- Params -------------------------------------------------------
    codes_cirrhosis = [
        "K70.30",
        "K70.31",
        "K71.7",
        "K74.0",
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
    codes_hcc = ["C22.0"]

    # -- Read tables --------------------------------------------------
    cond: pl.DataFrame = read_raw_table("CONDITION_OCCURRENCE", output_frame="polars")

    # Get patients with HCC who don't have cirrhosis
    patients_with_hcc_without_cirrhosis = (
        cond.group_by("person_id")
        .agg(
            [
                pl.col("condition_source_value")
                .is_in(codes_hcc)
                .any()
                .alias("has_hcc"),
                pl.col("condition_source_value")
                .is_in(codes_cirrhosis)
                .any()
                .alias("has_cirrhosis"),
            ]
        )
        .filter(pl.col("has_hcc") & ~pl.col("has_cirrhosis"))
        .get_column("person_id")
        .unique()
        .to_list()
    )

    # Return the list of patients that need to be removed because they have
    # hcc without cirrhosis
    # Also returns the column where these patients codes are
    return patients_with_hcc_without_cirrhosis, "person_id"


# %%
def main(params_file: str = "./params.yaml"):

    # -- Parameters ---------------------------------------------------
    params = read_params(params_file)
    gen_params = params["general_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "raw/"
    output_dir = repo_data_folder / "clean/"
    os.makedirs(output_dir, exist_ok=True)

    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # -- Clean the files ----------------------------------------------
    print("Cleaning files...", flush=True)
    # Get the lists of codes to remove and their respective columns
    codes_to_remove = []
    codes_to_remove.append(get_patients_with_hcc_without_cirrhosis())
    cols_to_check = [col for _codes, col in codes_to_remove]

    # Iterate over the files
    for f in os.listdir(input_dir):
        print(f" - {f}: ", flush=True, end="")
        df = pl.scan_parquet(input_dir / f)

        # Check if there's any matches so we have a quick exit
        if not any(col in df.collect_schema().names() for col in cols_to_check):
            print("Nothing to remove.")
            # Save the file as is and continue
            shutil.copyfile(
                input_dir / f,
                output_dir / f,
            )
            continue

        # If we got here, we have stuff to do
        df = df.collect()

        # If we have the PERSON table, save the initial patients
        if f == "PERSON.parquet":
            n_initial = df.get_column("person_id").n_unique()

        # Iterate over the codes and remove any instances
        for codes, col in codes_to_remove:
            if col in df.columns:
                print(f"Removing {col} codes. ", flush=True)
                df = df.filter(~pl.col(col).is_in(codes))
            else:
                pass

        # Save the file after processing
        df.write_parquet(output_dir / f)

        # -- History of n ---------------------------------------------
        if f == "PERSON.parquet":
            n_final = df.get_column("person_id").n_unique()

            # save report
            str_1 = "History of n:\n"
            str_2 = f" Initial number of unique patients: {n_initial}\n"
            str_3 = f" Remaining number of unique patients: {n_final}\n"
            str_4 = (
                f" Number of people with hcc without cirrhosis: {n_initial-n_final}\n"
            )

    # Report history of n:
    print(str_1, str_2, str_3, str_4)

    # -- Restore original stdout and close file -----------------------
    sys.stdout = original_stdout
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generates features from the master table."
    )
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file)

    # %%
