"""
This script contains functions to generate the cohort of negative patients,
defined as 'controls', ie outcome = 0.

Related parameters are defined in the 'negative_outcome_params' section
of 'params.yaml' file.
"""

import numpy as np

# %%
import polars as pl


# %%
def get_random_visit(
    outcome_controls: pl.DataFrame, visit: pl.DataFrame, date_seed: int
) -> pl.DataFrame:

    # Set seed for reproducibility
    pl.set_random_seed(date_seed)

    # Get people from outcome_controls
    people_to_process = outcome_controls.select("person_id")

    # Get a random date from all visits as the index_date
    sampled_visits = (
        visit.select(["person_id", "visit_start_date"])
        .join(people_to_process, on="person_id", how="inner")
        .with_columns(
            pl.col("visit_start_date")
            .shuffle(seed=date_seed)
            .over("person_id")
            .alias("shuffled_date")
        )
        .group_by("person_id")
        .agg(pl.col("shuffled_date").first().alias("index_date"))
    )

    # Join back with outcome_controls
    outcome_controls = outcome_controls.join(sampled_visits, on="person_id", how="left")

    # Drop nans
    # TODO: Assign ppl with missing visits the last of aggregate Consultas_AP
    # - We need to add that info to OMOP first.
    #   - First we need to add Consultas data to OBSERVATION table.
    #   - Use code 3003821 - History of Outpatient visits
    outcome_controls = outcome_controls.drop_nulls("index_date")
    outcome_controls = outcome_controls.select(["person_id", "index_date", "outcome"])

    return outcome_controls


def get_random_date_from_cases(
    outcome_cases: pl.DataFrame,
    outcome_controls: pl.DataFrame,
    deaths: pl.DataFrame,
    date_seed: int,
    eligibility: tuple[pl.DataFrame, pl.Expr] | None = None,
) -> pl.DataFrame:
    """
    Assign random index dates to controls from the pool of case dates.

    For each control, randomly selects a date from cases' index dates that occurs
    before the control's death date (or any date if no death date exists) and,
    if eligibility is given, meets its condition.

    Parameters
    ----------
    outcome_cases : pl.DataFrame
        DataFrame containing cases with 'index_date' column
    outcome_controls : pl.DataFrame
        DataFrame containing controls with 'person_id' and 'outcome' columns
    deaths : pl.DataFrame
        DataFrame with 'person_id' and 'death_date' columns
    date_seed : int
        Random seed for reproducible date selection
    eligibility : (pl.DataFrame, pl.Expr), optional
        Per-control columns, joined on 'person_id' (a control without a row gets
        no index date), and the condition on them and 'index_date' that a
        candidate date must meet.

    Returns
    -------
    pl.DataFrame
        Controls with randomly assigned index dates (person_id, index_date, outcome)
    """
    # Create the pool of dates from cases
    date_pool = outcome_cases.get_column("index_date").unique().to_frame()

    # Only controls with eligibility columns, if given
    if eligibility is not None:
        outcome_controls = outcome_controls.join(
            eligibility[0], on="person_id", how="inner"
        )

    # Perform the join to get all valid date candidates
    outcome_controls = (
        # Join with deaths to get the deaths dates
        outcome_controls.join(deaths, on="person_id", how="left")
        # Cross join with date_pool to have all possible combinations death_date vs index_date
        .join(date_pool, how="cross")
        # Retrieve only valid dates
        .filter(
            (pl.col("index_date") < pl.col("death_date"))
            | pl.col("death_date").is_null()
        )
    )
    if eligibility is not None:
        outcome_controls = outcome_controls.filter(eligibility[1])
    # A fixed row order, so the seed draws the same dates in every run (the
    # joins and unique() above keep none)
    outcome_controls = outcome_controls.sort(["person_id", "index_date"])

    # Use NumPy to generate a truly random float for every single row
    rng = np.random.default_rng(date_seed)
    random_values = rng.random(len(outcome_controls))

    # Append the random values
    # Then pick the row with the maximum value for each person
    outcome_controls = (
        outcome_controls.with_columns(rng_val=pl.Series(random_values))
        .filter(pl.col("rng_val") == pl.col("rng_val").max().over("person_id"))
        .select("person_id", "index_date", "outcome")
        # Handle the rare case of a tie in float values
        .unique(subset=["person_id"])
    ).select("person_id", "index_date", "outcome")

    return outcome_controls


def fixed_date(
    outcome_controls: pl.DataFrame,
    fixed_date: str,
) -> pl.DataFrame:

    # %%
    # For each patient here, we need to assign a constant value
    try:
        outcome_controls = outcome_controls.with_columns(
            index_date=pl.lit(fixed_date).str.strptime(pl.Date, "%Y-%m-%d")
        )
    except pl.exceptions.InvalidOperationError as e:
        raise pl.exceptions.InvalidOperationError(
            "date format of 'fixed_date' must be '%Y-%m-%d'"
        ) from e

    return outcome_controls


# %%
