"""
This script contains functions to generate the cohort of negative patients,
defined as 'controls', ie outcome = 0.

Related parameters are defined in the 'negative_outcome_params' section
of 'params.yaml' file.
"""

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


def get_random_date_from_cases(outcome_cases, outcome_controls, date_seed):
    # 1. Prepare cases with a year column for stratification
    cases_with_year = outcome_cases.with_columns(year=pl.col("index_date").dt.year())

    # 2. Sample 'index_date' values from cases into controls
    random_index_dates = cases_with_year.select("index_date").sample(
        n=len(outcome_controls), with_replacement=True, seed=date_seed
    )

    # 3. Attach to controls
    outcome_controls = outcome_controls.with_columns(
        index_date=random_index_dates.get_column("index_date")
    )

    return outcome_controls.select(["person_id", "index_date", "outcome"])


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
