"""
Data synchronization script to download files from remote server using rsync.
Supports downloading from multiple remote folders in a single run.

This one is hardcoded to download original data from bps. It is intended to be
deleted when OMOP tables generation is further developed.
"""

import argparse
import os

from utils.files import read_params
from utils.sync import get_sync_paths, sync_folder


def main(params_file: str = "./params.yaml") -> None:
    """Main function."""

    # -- Load parameters ----------------------------------------------
    print("Reading parameters...")
    # -- Load yaml file and related info
    params = read_params(params_file)["general_params"]

    source_folders = [
        get_sync_paths(folder, True) for folder in params["remote_raw_bps_data_folders"]
    ]
    destination = get_sync_paths(f"{params['repo_data_folder']}raw_bps/", False)
    os.makedirs(destination, exist_ok=True)

    # Sync
    for folder in source_folders:
        sync_folder(folder, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generates the OMOP-CDM MEASUREMENT table from BPS data."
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
