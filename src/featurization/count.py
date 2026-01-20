"""
Example featurization script.
Simple function that reads an omop table and count the number of occurrences.
"""

import pandas as pd

from src.utils.files import root_folder


def count_event(
    omop_table: str,
    col_to_count: str,
    input_dir: str = "data/history/",
) -> pd.DataFrame:
    """
    Count occurrences of values in a specified column grouped by person_id,
    then pivot to wide format.

    Parameters
    ----------
    omop_table : str
        omop table name
    col_to_count : str
        column of the table to count occurrences with
    input_dir : str, default = "data/history/"
        Path to the data directory. Path is relative from git main directory.


    Returns
    -------
    pd.DataFrame
        Pivoted DataFrame with person_id as index and counts for each value in col_to_count
    """
    # Read the table
    df = pd.read_parquet(root_folder / input_dir / f"{omop_table}.parquet")

    # Validate required columns exist
    required_cols = ["person_id", col_to_count]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Count occurrences by patient and specified column
    df = df.groupby(["person_id", col_to_count]).size().reset_index(name="count")

    # Pivot to wide format
    df = df.pivot(index="person_id", columns=col_to_count, values="count")

    # Fill NaN values with 0 since these represent no events
    df = df.fillna(0).astype(int)

    # Reset index to make person_id a regular column
    df = df.reset_index()

    return df


# %%
