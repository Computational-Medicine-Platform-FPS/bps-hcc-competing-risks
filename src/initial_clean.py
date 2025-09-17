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


def main(params_file: str = "./params.yaml"):

    # -- Parameters ---------------------------------------------------
    params = read_params(params_file)
    gen_params = params["general_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    save_dir = repo_data_folder / "clean/"
    os.makedirs(save_dir, exist_ok=True)

    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # for f in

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
