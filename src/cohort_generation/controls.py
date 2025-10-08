"""
This script generates the cohort for patients with a positive test
for hepatitis-c. Parameters are defined in the 'validation_params' section
of 'params.yaml' file.

In this script, controls patients are those that:
- Are present in the table defined in 'target_table' param
- have a record in column 'target_column' param
- have a record with a code present in 'target_concept_ids' param

Importantly, in the current implementation, everyone else is considered a control.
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
