"""
Example featurization script.
Simple function that reads an omop table and count the number of occurrences.
"""

import pandas as pd

from src.utils.files import read_history_table


def count_non_chronic_condition(
    col_to_count: str, type_concept_to_remove: list
) -> pd.DataFrame:
    """
    Count occurrences of values in a specified column grouped by person_id,
    then pivot to wide format.

    Parameters
    ----------
    col_to_count : str
        column of the table to count occurrences with.
    type_concept_to_remove : list
        List of type_concept_id that will be removed prior grouping.

    Returns
    -------
    pd.DataFrame
        Pivoted DataFrame with person_id as index and counts for each value in col_to_count
    """
    # Read the table
    df = read_history_table("CONDITION_OCCURRENCE")

    # Validate required columns exist
    required_cols = ["person_id", col_to_count]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Remove instances of condition_type_concept_id
    df = df.loc[~df["condition_type_concept_id"].isin(type_concept_to_remove)]

    # Count occurrences by patient and specified column
    df = df.groupby(["person_id", col_to_count]).size().reset_index(name="count")

    # Pivot to wide format
    df = df.pivot(index="person_id", columns=col_to_count, values="count")

    # add suffix to avoid conflicts
    df = df.add_suffix("_cond_count")

    # Fill NaN values with 0 since these represent no events
    df = df.fillna(0).astype(int)

    # Reset index to make person_id a regular column
    df = df.reset_index()

    return df


# %%
