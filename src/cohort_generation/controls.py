"""
Index dates for controls (patients without HCC), drawn from the cases' dates so
both groups share the calendar (outcome_generation_params.negative_outcome_params).
"""

import numpy as np
import polars as pl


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
    date_pool = outcome_cases.get_column("index_date").unique().to_frame()

    if eligibility is not None:
        outcome_controls = outcome_controls.join(
            eligibility[0], on="person_id", how="inner"
        )

    # Every case date before the control's death is a candidate
    outcome_controls = (
        outcome_controls.join(deaths, on="person_id", how="left")
        .join(date_pool, how="cross")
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

    # One uniform draw per candidate; each control keeps its largest
    rng = np.random.default_rng(date_seed)
    random_values = rng.random(len(outcome_controls))
    outcome_controls = (
        outcome_controls.with_columns(rng_val=pl.Series(random_values))
        .filter(pl.col("rng_val") == pl.col("rng_val").max().over("person_id"))
        .select("person_id", "index_date", "outcome")
        # Ties of two floats are near impossible, but keep one row per person
        .unique(subset=["person_id"])
    )

    return outcome_controls
