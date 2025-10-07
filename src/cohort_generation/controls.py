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
import pandas as pd
import polars as pl

from src.utils.tables import get_date_columns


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
    person_table: pl.DataFrame,
    visit_table: pl.DataFrame,
    target_table: pl.DataFrame,
    target_column: str,
    target_concept_ids: list,
    target_id_column: str,
    date_seed: int,
) -> tuple:
    """
    Generates the outcomes by presence of a record.

    This function will define a case (outcome = 1) as a patient that:
    - in table 'target_table'
    - has a record in columns 'target_column'
    - present in the list 'target_concept_ids'

    Parameters
    ----------
    person_table : pl.DataFrame
        PERSON table to retrieve all patients
    visit_table : pl.DataFrame
        VISIT_OCCURRENCE table to assign index_date in the control group
    target_table : pl.Dataframe
        Table where records will be looked up
    target_column : str
        Column in target_table where records will be looked up
    target_concept_ids : list
        List of concept_id to look up in target_column in target_table
    target_id_column : str
        Column in target_table that contains the unique identifier for each record
    date_seed : int
        Numeric seed for sampling the dates for the control group

    Returns
    -------
    outcome : pl.DataFrame
        outcome file with columns person_id, index_date and outcome
    target_table_keep_id : pl.Series
        Series with the id of the records used to generate the outcome.
        These id will need to be removed from training data.
    """
    # %%
    # == PREPARATION ==================================================
    # Convert to polars if needed
    if isinstance(person_table, pd.DataFrame):
        person_table = pl.from_pandas(person_table)
    if isinstance(visit_table, pd.DataFrame):
        visit_table = pl.from_pandas(visit_table)
    if isinstance(target_table, pd.DataFrame):
        target_table = pl.from_pandas(target_table)

    # %%
    # == RETRIEVE PATIENTS SETS =======================================
    all_patients = set(person_table["person_id"])

    # -- Retrieve patients with target_codes
    case_patients_table = target_table.filter(
        pl.col(target_column).is_in(target_concept_ids)
    )
    case_patients = set(case_patients_table["person_id"])

    # Get the complement (all records NOT in target_concept_ids)
    # These are the records we want to keep
    target_table_keep_id = target_table.filter(
        ~pl.col(target_column).is_in(target_concept_ids)
    ).get_column(target_id_column)

    assert case_patients.issubset(
        all_patients
    ), "Some case patients are not in PERSON table"

    # -- Retrieve everyone else
    control_patients = set(person_table["person_id"]).difference(case_patients)

    assert control_patients.issubset(
        all_patients
    ), "Some control patients are not in PERSON table"
    assert control_patients.isdisjoint(
        case_patients
    ), "Some patients are both in case and control groups"

    # %%
    # == CREATE OUTCOME TABLE =========================================
    # -- Cases
    # Get the diagnosis date for cases
    start_date_col, _end_date_col = get_date_columns(case_patients_table.to_pandas())
    # Retrieve a subset of the target table
    # Assign control and rename
    outcome_cases = case_patients_table.select(
        pl.col("person_id"),
        pl.col(start_date_col).alias("index_date"),
    ).with_columns(
        outcome=pl.lit(1),
    )
    outcome_cases = outcome_cases.select(["person_id", "index_date", "outcome"])

    # -- Controls
    # start the table with the patients and the outcome
    outcome_controls = pl.DataFrame(
        {
            "person_id": list(control_patients),
            "index_date": pl.lit(None),
            "outcome": 0,
        }
    )

    # For each patient here, we need to randomly pick a date from visit_occurrence table
    outcome_controls = get_random_visit(outcome_controls, visit_table, date_seed)

    # Drop nans
    # TODO: Assign ppl with missing visits the last of aggregate Consultas_AP
    # - We need to add that info to OMOP first.
    #   - First we need to add Consultas data to OBSERVATION table.
    #   - Use code 3003821 - History of Outpatient visits
    outcome_controls = outcome_controls.drop_nulls("index_date")
    outcome_controls = outcome_controls.select(["person_id", "index_date", "outcome"])

    # -- Join them
    outcome = pl.concat([outcome_cases, outcome_controls])

    return outcome_cases, outcome_controls, target_table_keep_id
