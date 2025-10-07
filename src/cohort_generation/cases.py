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
def genby_record_presence(
    person_table: pl.DataFrame,
    target_table: pl.DataFrame,
    target_column: str,
    target_concept_ids: list,
    target_id_column: str,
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
    target_table : pl.Dataframe
        Table where records will be looked up
    target_column : str
        Column in target_table where records will be looked up
    target_concept_ids : list
        List of concept_id to look up in target_column in target_table
    target_id_column : str
        Column in target_table that contains the unique identifier for each record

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

    return outcome_cases, outcome_controls, target_table_keep_id
