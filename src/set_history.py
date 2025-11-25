"""
This script restricts the data for each patient to a time window preceding their
respective index_date defined by a history and an horizon.
- The horizon is the number of days inmediately before the index_date.
- The history is the number of days before the horizon.
- The data within the interval (index_date - horizon - history, index_date - horizon)
    will be used for training. Everything else will be removed.

Visually:
            history         horizon   index_point
<------------- |✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓|----------|
We want to keep everything marked with an ✓ and discard the rest
"""

import argparse
import os
import pathlib
import shutil
import sys

import pandas as pd
import polars as pl

from src.utils.files import read_params
from src.utils.tables import get_date_columns, getfilter_type_concept
from src.utils.TeeOutput import TeeOutput, print_params


def filter_history(
    df: pl.DataFrame, horizon: int, history: int, static_type_concept_ids: list
) -> pl.DataFrame:
    """Filter records keeping only those within a time frame.

    Visually:
                history         horizon   index_point
    <-------------|✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓|----------|
                    history window
    Keeps everything marked with an ✓ and discard the rest.
    Recors before the event with a defined type_concept_id will be kept.

    Parameters
    ----------
    df : pl.DataFrame
        Input dataframe. Must contain a column named days_to_index
    horizon : int
        Number of days before the index_date that define when the
        history window of the patient ends
    history : int
        Lenght, in days, of the history window of the patient.
        i.e. Any records history+horizon days before the index point
        will be removed
    static_type_concept_ids : list
        List of type_concept_ids that are considered static information (known
        clinical history of the patient).
        These records will be erased if they occurred after history window but kept
        if they occurred before the history window.

    Returns
    -------
    pl.DataFrame
        Filtered dataframe
    """
    # Tranform from pandas if needed
    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)

    # Make sure days_to_index column exist
    assert "days_to_index" in df.columns

    # -- Filter out future records of dataframe
    # Anything past the horizon must be erased
    #             history         horizon   index_point
    # <--------------|✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓|xxxxxxxxxxx|
    df = df.filter(pl.col("days_to_index") >= horizon)

    # Set filter to erase records before history
    #             history         horizon   index_point
    # <xxxxxxxxxxxxxx|✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓|xxxxxxxxxxx|
    hist_filter = pl.col("days_to_index") <= horizon + history

    # But set filter to keep static type_concept_ids
    # i.e. fact about the clinical history that are known before the horizon
    type_concept_filter = getfilter_type_concept(df, static_type_concept_ids)

    # Apply the filtering
    # Only keep things in the past if they are chronic/static
    df = df.filter(hist_filter | type_concept_filter)

    return df


def main(params):

    # -- Parameters ---------------------------------------------------
    gen_params = params["general_params"]
    validation_params = params["set_population_params"]
    set_history_params = params["set_history_params"]
    history = set_history_params["history"]
    horizon = set_history_params["horizon"]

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
        "outcome",
        "LOCATION",
    ]
    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "population_clean/"
    output_dir = repo_data_folder / "history/"
    os.makedirs(output_dir, exist_ok=True)

    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # -- Print params info --------------------------------------------
    print("Parameters used:", flush=True)
    print(f" random_state: {gen_params['random_state']}")
    print(f" static_type_concept_ids: {validation_params['static_type_concept_ids']}")
    for pname, pvalue in set_history_params.items():
        print_params(pname, pvalue)

    print("Ignored_tables are:", flush=True)
    for table in ignored_tables:
        print(f" {table}")

    # -- load relevant tables -----------------------------------------
    outcome = pl.read_parquet(input_dir / "outcome.parquet")

    # -- Restrict to history window -----------------------------------
    # Iterate over OMOP tables and erase any records outside the validation range
    print("Processing files...")

    file_list = os.listdir(input_dir)
    file_list = [f for f in file_list if f.endswith(".parquet")]
    file_list.remove("outcome.parquet")

    for f in os.listdir(input_dir):
        table_name = f.split(".")[0]

        # -- Do not process if we should not filter dates on this table
        if table_name in ignored_tables:
            shutil.copyfile(
                input_dir / f,
                output_dir / f,
            )
            continue

        # -- Read the file
        print(f" Processing {table_name}")
        df = pl.read_parquet(input_dir / f)
        df = df.drop("__index_level_0__", strict=False)

        # -- Tranform table so it reflects number of days instead of dates
        start_date_col, _end_date_col = get_date_columns(df)

        df = df.join(outcome, on="person_id", how="inner").with_columns(
            days_to_index=(
                pl.col("index_date") - pl.col(start_date_col)
            ).dt.total_days()
        )

        df = filter_history(
            df, horizon, history, validation_params["static_type_concept_ids"]
        )

        # -- Remove columns from outcome to prevent data leaks
        outcome_cols = outcome.columns
        outcome_cols.remove("person_id")
        df = df.drop(outcome_cols)

        # -- Save
        df.write_parquet(output_dir / f)

    # -- Restore original stdout and close file -----------------------
    print("Done!")
    sys.stdout = original_stdout
    tee.close()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generates outcome file from a cohort."
    )
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    args = parser.parse_args()

    params = read_params(args.parameters_file)
    main(params)
    # %%
