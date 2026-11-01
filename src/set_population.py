"""
This script applies the validation scheme defined in:

    Yeh MCH, Wang YH, Yang HC, Bai KJ, Wang HH, Li YCJ
    Artificial Intelligence–Based Prediction of Lung Cancer Risk Using Nonimaging Electronic Medical Records: Deep Learning Approach
    J Med Internet Res 2021;23(8):e26256
    https://doi.org/10.2196/26256

The validation does the following:
- It restricts the data to records occurring after a 'start_date' and before an 'end_date',
defined in section set_population_params in params.yaml
- Index dates fall on or after 'outcome_start_date' (default 'start_date'): the
records before it are look-back only, and a patient with the outcome in them,
or at any earlier date, is not in the population
- Every index date's prediction date, the set_history horizon before it, is one
at which the patient is eligible in the study cohort (src/cohort.py: in the
cohort, at risk, no cancer or TIPS before it), for cases, deaths and controls
alike; controls draw their index dates among those
- It generates a table, outcome.parquet, with columns:
    - person_id: The id of the patient
    - index_date: The date of the main diagnosis that we want to predict
        - For patients with the diagnosis this date will be the actual diagnosis date.
        - For patients without the diagnosis this date will be assigned at random.
    - outcome: Bool indicating if the patient has the main diagnosis (1) or not (0).
"""

# %%
import argparse
import os
import pathlib
import shutil
import sys
from datetime import datetime

import pandas as pd
import polars as pl

import src.cohort_generation.cases as cohort_cases
import src.cohort_generation.controls as cohort_controls
from src.cohort import cohort_table, eligible_at
from src.utils.files import read_clean_table, read_params
from src.utils.tables import (
    get_date_columns,
    getfilter_between_start_end,
    getfilter_type_concept,
)
from src.utils.TeeOutput import TeeOutput, print_params


# %%
def filter_population(
    df: pd.DataFrame | pl.DataFrame,
    start_date: str,
    end_date: str,
    static_type_concept_ids: list,
    include_patients: list | None = None,
    verbose: int = 0,
) -> pl.DataFrame:
    """Return a filtered dataframe.

    Filters by starting and ending years, keeping records with
    specified type_concept_ids.

    Parameters
    ----------
    df : pd.DataFrame
        OMOP table to filter
    start_date : str
        Limiting starting date. i.e. All records starting before this will be removed
    end_date : str
        Limiting ending date. i.e. All records ending after this will be removed
    static_type_concept_ids : list
        List of *_type_concept_id codes that will be kept. ie. a whitelist of type_concept_ids.
    include_patients : list | None, y default None
        List of patients to include. ie. a whitelist of person_id.
        When COHORT table is available, can be used to define which cohort to include in the data.
    verbose :  int
        Verbosity level:
        - 0 No messages
        - 1 Print which columns are being used for start and end

    Returns
    -------
    pd.Series
        Series of bools indicating which records fulfil the conditions
    """
    # == PREPARATION ==================================================
    # Convert to polars if needed
    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)

    if isinstance(include_patients, list):
        df = df.filter(pl.col("person_id").is_in(include_patients))

    if verbose >= 1:
        start_date_col, end_date_col = get_date_columns(df)
        print(f"  Using: start = {start_date_col}, end = {end_date_col}")

    # -- Define date condition
    filter_start, filter_end = getfilter_between_start_end(df, start_date, end_date)

    # -- Define the condition of protected records
    filter_static_records = getfilter_type_concept(df, static_type_concept_ids)

    # We want records that:
    # - Happen before end_date end_date
    # - Either:
    #   - Happen after start_date
    #   - Are static records
    filtered_df = df.filter(filter_end & (filter_start | filter_static_records))

    return filtered_df


# %%
def main(params):

    # -- Parameters ---------------------------------------------------
    gen_params = params["general_params"]
    population_params = params["set_population_params"]
    outcome_params = params["outcome_generation_params"]
    positive_outcome = outcome_params["positive_outcome_params"]
    negative_outcome = outcome_params["negative_outcome_params"]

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
        "LOCATION",
    ]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "clean/"
    output_dir = repo_data_folder / "population/"
    os.makedirs(output_dir, exist_ok=True)

    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # -- Print params info --------------------------------------------
    print("Parameters used:", flush=True)
    print(f" random_state: {gen_params['random_state']}")
    for pname, pvalue in population_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in outcome_params.items():
        print_params(pname, pvalue)

    print("Ignored_tables are:", flush=True)
    for table in ignored_tables:
        print(f" {table}")

    # -- Generate Outcome ---------------------------------------------
    print("Generating outcomes table...", flush=True)

    # Load required tables
    person_table: pl.DataFrame = read_clean_table("PERSON", output_frame="polars")
    if population_params.get("include_cohort_definition_id", False):
        cohort: pd.DataFrame = read_clean_table("COHORT")
        include_patients = (
            cohort[
                cohort.cohort_definition_id.isin(
                    population_params["include_cohort_definition_id"]
                )
            ]
            .subject_id.unique()
            .tolist()
        )
    else:
        include_patients = None

    # Filter dates in visit and target table
    # - We only want to assign as index_dates those between start_date and end_date
    #   We do not want dates that are outside the limits
    # -> This could mean that the index_date of some patients will be
    #    placed before the start_date, leaving out all records but those
    #    from static concepts.
    print(" Refiltering VISIT_OCCURRENCE...")
    visit_table_outcome = read_clean_table("VISIT_OCCURRENCE", output_frame="polars")
    visit_table_outcome = filter_population(
        visit_table_outcome,
        population_params["start_date"],
        population_params["end_date"],
        [],
        include_patients,
    )

    # Same with the target_table, we do not want dates outside limits: index
    # dates from outcome_start_date on, the records before it are look-back
    print(f" Refiltering {positive_outcome['target_table']}...")
    outcome_start = population_params.get(
        "outcome_start_date", population_params["start_date"]
    )
    target_table_all = read_clean_table(
        positive_outcome["target_table"], output_frame="polars"
    )
    target_table = filter_population(
        target_table_all,
        outcome_start,
        population_params["end_date"],
        [],
        include_patients,
    )

    # Remove cases and controls with a positive TARGET_CONCEPT_ID before the
    # study period, at any date (static records included), so from the table
    # before the date filter
    prev_occurrence = target_table_all.filter(
        (
            pl.col(positive_outcome["target_column"]).is_in(
                positive_outcome["target_concept_ids"]
            )
        )
        & (
            pl.col("condition_start_date")
            < datetime.strptime(outcome_start, "%Y-%m-%d")
        )
    )

    # save person_id with a positive occurrence before the study period
    prev_occurrence = prev_occurrence.get_column("person_id").unique().to_list()

    # Generate the outcome
    # build the target_table identifier
    target_id_column = f"{positive_outcome['target_table'].lower()}_id"

    assert (
        target_id_column in target_table.columns
    ), f"{target_id_column} not present in target_table"

    # Retrieve the cases
    outcome_cases, outcome_controls, target_table_keep_id = (
        cohort_cases.genby_record_presence(
            person_table,
            target_table,
            positive_outcome["target_column"],
            positive_outcome["target_concept_ids"],
            target_id_column,
        )
    )

    # The prediction date of an index date, the set_history horizon before it,
    # must be one at which the patient is eligible in the cohort
    horizon = params["set_history_params"]["horizon"]
    cohort_all = cohort_table(input_dir, params)
    cohort = cohort_all.select(
        "person_id", "entry_date", "end_date", "cancer_date", "tips_date"
    )
    eligible = eligible_at(pl.col("index_date") - pl.duration(days=horizon))

    # -- Generate the controls --
    if negative_outcome.get("method", False) == "random":
        outcome_controls = cohort_controls.get_random_visit(
            outcome_controls, visit_table_outcome, negative_outcome["date_seed"]
        )

    elif negative_outcome.get("method", False) == "random_from_cases":
        deaths = pl.read_parquet(input_dir / "DEATH.parquet")
        dying = None
        if outcome_params.get("compete_with_death", False):
            # A control who dies in the study period takes the death date as
            # index date below: a date drawn first could only drop them, when no
            # eligible case date falls before the death
            dying = (
                outcome_controls.join(
                    deaths.group_by("person_id").agg(pl.col("death_date").min()),
                    on="person_id",
                )
                .filter(
                    pl.col("death_date")
                    <= datetime.strptime(population_params["end_date"], "%Y-%m-%d")
                )
                .select(
                    "person_id",
                    pl.col("death_date")
                    .cast(outcome_cases.schema["index_date"])
                    .alias("index_date"),
                    "outcome",
                )
            )
            outcome_controls = outcome_controls.join(dying, on="person_id", how="anti")
        outcome_controls = cohort_controls.get_random_date_from_cases(
            outcome_cases,
            outcome_controls,
            deaths,
            negative_outcome["date_seed"],
            (cohort, eligible),
        )
        if dying is not None:
            outcome_controls = pl.concat([outcome_controls, dying])

    elif negative_outcome.get("method", False) == "fixed_date":

        assert "fixed_date" in negative_outcome.keys(), (
            "No fixed_date parameter provided. Please indicate a date in format"
            + " '%Y-%m-%d' or indicate 'last' to use end_date parameter."
        )

        if negative_outcome["fixed_date"] == "last":
            fixed_date = f"{population_params['end_date']}-12-31"
        else:
            fixed_date = negative_outcome["fixed_date"]

        outcome_controls = cohort_controls.fixed_date(outcome_controls, fixed_date)

    else:
        raise KeyError(
            "No valid negative_outcome_params rule defined. Use 'random' or 'fixed_date'."
        )

    # -- Clean up
    # Join cases and controls
    outcome = pl.concat([outcome_cases, outcome_controls])

    # Remove prev_occurrences that were found
    outcome = outcome.filter(~pl.col("person_id").is_in(prev_occurrence))

    # Sort by person and date to remove duplicates
    # -> Some patients might have several records that confirm the diagnosis/test
    #    We only want the first one

    outcome = outcome.sort(["person_id", "index_date"])
    outcome = outcome.unique(subset=["person_id"], keep="first")

    # Assign deaths
    if outcome_params.get("compete_with_death", False):
        print("Processing deaths...")
        # Make sure we only see death that occurred before the end of the study period
        deaths_tmp = deaths.with_columns(
            pl.when(
                pl.col("death_date")
                > datetime.strptime(population_params["end_date"], "%Y-%m-%d")
            )
            .then(None)
            .otherwise(pl.col("death_date"))
            .alias("death_date")
        ).drop_nulls("death_date")

        # Control that has died, just needs to change index_date to death_date
        case_A = (pl.col("outcome") == 0) & (pl.col("death_date").is_not_null())
        # For cases, if death happened before hcc, then change it
        case_B = (pl.col("outcome") == 1) & (
            pl.col("death_date") < pl.col("index_date")
        )
        # Otherwise, leave it as is.

        outcome = (
            outcome.join(
                deaths_tmp.select("person_id", "death_date"), on="person_id", how="left"
            )
            .with_columns((pl.col("death_date").is_not_null()).alias("death"))
            .with_columns(
                # Outcome column
                # If CASE A or B, change the outcome
                pl.when(case_A | case_B)
                .then(pl.lit(2))
                .otherwise(pl.col("outcome"))
                .alias("outcome"),
                # index_date column
                # If death_date is null, leave as is
                pl.when(pl.col("death_date").is_null()).then(pl.col("index_date"))
                # If CASE A or B, change the index_date
                .when(case_A | case_B)
                .then(pl.col("death_date"))
                .otherwise(pl.col("index_date"))
                .alias("index_date"),
            )
        )

    # Index dates in the outcome period only (a case who died before it is
    # out), eligible at their prediction date, for every class alike (controls
    # drew theirs among those already)
    dtype = outcome.schema["index_date"]
    n_before, columns = outcome.height, outcome.columns
    outcome = outcome.join(cohort, on="person_id", how="inner")
    if outcome_params.get("compete_with_death", False):
        # A liver transplant before any HCC ends the follow-up as a death does
        # (src/cohort.py, event 2): the patient is of the death class at its
        # date, like one who died, a case with HCC recorded after it too
        competing = pl.col("person_id").is_in(
            cohort_all.filter(pl.col("event") == 2)["person_id"].implode()
        )
        outcome = outcome.with_columns(
            outcome=pl.when(competing).then(pl.lit(2)).otherwise(pl.col("outcome")),
            index_date=pl.when(competing)
            .then(pl.col("end_date").cast(dtype))
            .otherwise(pl.col("index_date")),
        )
    outcome = outcome.filter(
        (
            pl.col("index_date")
            >= pl.lit(datetime.strptime(outcome_start, "%Y-%m-%d")).cast(dtype)
        )
        & eligible
    ).select(columns)
    print(
        f" Removed {n_before - outcome.height} patients with the index date before"
        f" {outcome_start} or not eligible at the prediction date"
    )

    # Get a list of patients that have a record
    # -> Some patients might not have an index_date assigned. (e.g. controls)
    #    without any visits) We want to remove these.
    ppl_outcome = outcome.get_column("person_id").unique().to_list()

    with pl.Config(
        set_tbl_formatting="NOTHING",
        set_float_precision=4,
        set_tbl_hide_column_data_types=True,
        set_tbl_hide_dataframe_shape=True,
    ):
        print("Outcome classes proportions:")
        print(outcome["outcome"].value_counts(normalize=True).sort("outcome"))

    # -- Save outcome
    # In one row order every run (the unique() and joins above keep none): the
    # training rows follow it, and the CV folds are assigned by position
    outcome = outcome.sort("person_id")
    outcome.write_parquet(output_dir / "outcome.parquet")

    # -- Resave person so it does not have the ppl without outcome
    # Get number of initial ppl
    n_ppl_initial = person_table.select(pl.col("person_id")).n_unique()

    # Resave
    person_table = person_table.filter(pl.col("person_id").is_in(ppl_outcome))
    person_table.write_parquet(output_dir / "PERSON.parquet")

    # Get number of remaining ppl
    n_ppl_remaining = person_table.select(pl.col("person_id")).n_unique()

    # Report
    print("History of n:")
    print(f" Initial number of unique patients: {n_ppl_initial}", flush=True)
    print(f" Remaining number of unique patients: {n_ppl_remaining}", flush=True)
    print(
        f" Number of people without an outcome or a positive outcome before the study period: {n_ppl_initial-n_ppl_remaining}",
        flush=True,
    )

    # -- Restrict to population time range ----------------------------
    # Iterate over OMOP tables and erase any records outside the population range
    print("Processing files...")

    file_list = os.listdir(input_dir)
    file_list = [f for f in file_list if f.endswith(".parquet")]

    # Iterate over files
    for f in file_list:
        table_name = f.split(".")[0]

        # -- Do not process if:
        # Table has been processed already
        if table_name == "PERSON":
            continue

        # we should not filter dates on this table
        if table_name in ignored_tables:
            shutil.copyfile(
                input_dir / f,
                output_dir / f,
            )
            continue

        # -- Read the file
        print(f" Processing {table_name}")
        df = read_clean_table(table_name, output_frame="polars")

        # -- Filter the dataframe
        # Only keep things in the past if they are chronic/static
        df = filter_population(
            df,
            population_params["start_date"],
            population_params["end_date"],
            population_params["static_type_concept_ids"],
            include_patients,
        )

        # -- Keep only ppl with outcome
        df = df.filter(pl.col("person_id").is_in(ppl_outcome))

        # -- Clean target table
        # Keeps ids not used for generating outcome
        if table_name == positive_outcome["target_table"]:
            _n_init = df.shape[0]
            df = df.filter(
                ~pl.col(positive_outcome["target_column"]).is_in(
                    positive_outcome["target_concept_ids"]
                )
            )
            print(
                f" -> Removed {_n_init-df.shape[0]} records used in outcome generation."
            )

        # -- Save
        df.write_parquet(output_dir / f)

    # -- Restore original stdout and close file -----------------------
    print("Done!")
    sys.stdout = original_stdout
    tee.close()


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
