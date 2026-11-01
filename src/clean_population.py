"""
This scripts iterates over the population data to remove patients that had
cancer before the index date

This script works similarly to initial_clean.py
"""

import argparse
import os
import pathlib
import shutil
import sys

import polars as pl

from src.utils.files import read_params, read_population_table
from src.utils.icd import translate_icd9
from src.utils.TeeOutput import TeeOutput, print_params

# %%


def get_patients_with_previous_tumors():
    """
    Identify HCC patients with prior cancer diagnoses for exclusion.

    All patients with another type of cancer prior to the diagnosis of HCC
    should be excluded (these could be liver metastases and not primary tumors).
    Cases diagnosed with another type of cancer after HCC should not be ruled out.

    Filters patients who had any cancer diagnosis (malignant, in situ, or
    uncertain behavior) before their first hepatocellular carcinoma (HCC)
    diagnosis.

    Returns
    -------
    patient_ids : list
        Person IDs of patients with cancer diagnosed before HCC.
    id_column : str
        Column name for the identifiers ('person_id').
    exclusion_reason : str
        Description of exclusion criterion ('previous cancer').
    """

    # -- Read tables --------------------------------------------------
    # ICD-9-CM records (BPS until 2016) read as ICD-10-CM: a cancer in the
    # chronic-pathology registry before 2016 counts too
    cond = translate_icd9(
        read_population_table("CONDITION_OCCURRENCE", output_frame="polars"),
        read_population_table("CONCEPT", output_frame="polars"),
    )
    outcome: pl.DataFrame = read_population_table("outcome", output_frame="polars")

    # Create a column with categories
    cond = cond.with_columns(
        pl.col("condition_source_value").str.slice(0, 3).alias("ICD-3Char")
    )

    # -- Build the possible categories of cancers
    cancer_codes_malign = [f"C{str(n).zfill(2)}" for n in range(0, 98)]
    cancer_codes_insitu = [f"D{str(n).zfill(2)}" for n in range(0, 10)]
    cancer_codes_uncertain = [f"D{str(n).zfill(2)}" for n in range(37, 49)]

    # Combine them into an Enum
    cancer_codes = cancer_codes_malign + cancer_codes_insitu + cancer_codes_uncertain
    cancer_codes = pl.Enum(cancer_codes)

    # Create new column with only cancer columns
    cond = cond.with_columns(
        pl.col("ICD-3Char").cast(cancer_codes, strict=False).alias("cancer_code")
    )

    # Check if a patient with a cancer had it before hcc
    cancer_patients = (
        # Get only patients with cancer
        cond.filter(pl.col("cancer_code").is_not_null())
        # Sort them to keep only the first diagnosis
        .sort(["person_id", "condition_start_datetime"])
        .unique(subset=["person_id"], keep="first")
        .rename(
            {
                "condition_start_datetime": "cancer_start",
                "condition_source_value": "cancer_code_full",
            }
        )
        .select(
            [
                "person_id",
                "cancer_start",
                "cancer_code",
                "cancer_code_full",
            ]
        )
    )

    # Join both by person_id
    patients_with_previous_cancer = (
        cancer_patients.join(
            outcome.select("person_id", "index_date"),
            left_on="person_id",
            right_on="person_id",
            how="left",
        )
        .filter(pl.col("cancer_start") < pl.col("index_date"))
        .sort(["person_id", "index_date"])
    )

    # Return the list of patients that need to be removed because they
    # HAVE a previous diagnosis of cancer
    return (
        patients_with_previous_cancer["person_id"].to_list(),
        "person_id",
        "previous cancer",
    )


def get_patients_with_previous_transplants():
    """
    Identify HCC patients with prior transplants for exclusion.

    All patients with a transplant prior to the diagnosis of HCC
    should be excluded (these could be liver metastases and not primary tumors).
    Cases diagnosed with another a transplant after HCC should not be ruled out.
    Patients with a complication due to liver transplant T86.4 without a transplant
    date will be removed as well, since we cannot confirm their transplant date.

    Filters patients who had any transplant before their first hepatocellular
    carcinoma (HCC) diagnosis.

    Returns
    -------
    patient_ids : list
        Person IDs of patients with transplant diagnosed before HCC.
    id_column : str
        Column name for the identifiers ('person_id').
    exclusion_reason : str
        Description of exclusion criterion ('previous transplant').
    """

    # -- Read tables --------------------------------------------------
    cond: pl.DataFrame = read_population_table(
        "CONDITION_OCCURRENCE", output_frame="polars"
    )
    proc: pl.DataFrame = read_population_table(
        "PROCEDURE_OCCURRENCE", output_frame="polars"
    )
    outcome: pl.DataFrame = read_population_table("outcome", output_frame="polars")

    # -- Build the possible categories of transplants
    COD_TRANSPLANT = [
        "0FY00Z0",  # Transplantation of Liver, Allogeneic, Open Approach
        "0FY00Z1",  # Transplantation of Liver, Syngeneic, Open Approach
    ]
    COD_TRANSPLANT_COMPLICATION = ["T86.4"]

    # filter procedures and conditions
    proc_transplants = (
        proc.with_columns(pl.col("procedure_source_value"))
        .filter(pl.col("procedure_source_value").is_in(COD_TRANSPLANT))
        .rename(
            {
                "procedure_date": "transplant_date",
                "procedure_source_value": "transplant_code",
            }
        )
        .select("person_id", "transplant_date", "transplant_code")
    )
    cond_transplants = (
        cond.with_columns(
            pl.col("condition_source_value").str.slice(0, 5).alias("ICD-5Char")
        )
        .filter(pl.col("ICD-5Char").is_in(COD_TRANSPLANT_COMPLICATION))
        .rename(
            {
                "condition_start_datetime": "complication_date",
                "ICD-5Char": "complication_code",
            }
        )
        .select("person_id", "complication_date", "complication_code")
    )
    # Join them using only the first complication date
    transplants_patients = (
        proc_transplants.join(
            cond_transplants, on="person_id", how="full", coalesce=True
        )
        .group_by("person_id")
        .agg(pl.all().sort_by("transplant_date", "complication_date").first())
    )

    # Join both by person_id
    patients_with_previous_transplant = (
        transplants_patients.join(
            outcome.select("person_id", "index_date"),
            left_on="person_id",
            right_on="person_id",
            how="left",
        )
        .filter(
            # Remove if the transplant is previous to index_date
            (pl.col("transplant_date") < pl.col("index_date"))
            # Remove if they had complications, but without a transplant date
            | pl.col("transplant_date").is_null()
        )
        .sort(["person_id", "index_date"])
    )

    # Return the list of patients that need to be removed because they
    # HAVE a previous transplant
    return (
        patients_with_previous_transplant["person_id"].to_list(),
        "person_id",
        "previous transplant",
    )


def get_dead_patients_before(n_days):
    """
    Identify patients that have died n_days before their index_date

    Returns
    -------
    patient_ids : list
        Person IDs of patients that have died before their index_date.
    id_column : str
        Column name for the identifiers ('person_id').
    exclusion_reason : str
        Description of exclusion criterion ('death before index_date').
    """

    # -- Read tables --------------------------------------------------
    death: pl.DataFrame = read_population_table("DEATH", output_frame="polars")
    outcome: pl.DataFrame = read_population_table("outcome", output_frame="polars")

    # Join outcome and death by person_id
    patients_dead = (
        death.select("person_id", "death_date")
        .join(
            outcome,
            left_on="person_id",
            right_on="person_id",
            how="left",
        )
        .with_columns(
            (pl.col("death_date") - pl.col("index_date"))
            .dt.total_days()
            .alias("days_to_death")
        )
        .filter(
            # Remove if the death_date previous to index_date
            pl.col("days_to_death")
            < n_days
        )
        .unique("person_id")
    )
    print(f" |-> removed {patients_dead.height} patients")

    # Return the list of patients that need to be removed because they
    # HAVE died n_days before their index_date
    return (
        patients_dead["person_id"].to_list(),
        "person_id",
        f"death {n_days} before index_date",
    )


# %%
def main(params_file: str = "./params.yaml"):

    # -- Parameters ---------------------------------------------------
    print("Reading parameters...", flush=True)
    params = read_params(params_file)
    gen_params = params["general_params"]
    clean_params = params.get("initial_clean_params") or {}

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "population/"
    output_dir = repo_data_folder / "population_clean/"
    os.makedirs(output_dir, exist_ok=True)

    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # -- Print params info --------------------------------------------
    print("Parameters used:", flush=True)
    print(f" random_state: {gen_params['random_state']}")
    for pname, pvalue in clean_params.items():
        print_params(pname, pvalue)

    # -- Retrieve codes to remove -------------------------------------
    print("Clean_population stage will:", flush=True)
    # Initialize the codes_to_remove
    codes_to_remove = []

    if clean_params.get("remove_with_previous_cancer", False):
        print(" - remove patients with cancer previous to index_date")
        codes_to_remove.append(get_patients_with_previous_tumors())
    if clean_params.get("remove_with_previous_transplant", False):
        print(" - remove patients with transplant undefined or previous to index_date")
        codes_to_remove.append(get_patients_with_previous_transplants())
    if clean_params.get("remove_with_death_n_days_before_index", False):
        n_days = clean_params["remove_with_death_n_days_before_index"]
        print(f" - remove patients with death {n_days} before index_date")
        codes_to_remove.append(get_dead_patients_before(n_days))

    # -- Clean the files ----------------------------------------------

    # Get the columns to be checked
    cols_to_check = [col for _codes, col, _reason in codes_to_remove]
    # Remove duplices
    cols_to_check = list(set(cols_to_check))

    # Iterate over the files
    print("Cleaning files...", flush=True, end="")
    fileList = [f for f in os.listdir(input_dir) if f.endswith(".parquet")]
    for f in fileList:
        print(f"\n - {f}: ", flush=True, end="")
        df = pl.scan_parquet(input_dir / f)

        # Check if there's any matches so we have a quick exit
        if not any(col in df.collect_schema().names() for col in cols_to_check):
            print("Nothing to do.", flush=True, end="")

            # Save the file as is and continue
            try:
                shutil.copyfile(
                    input_dir / f,
                    output_dir / f,
                )
            except shutil.SameFileError:
                pass

            # We can continue unless we are at PERSON, which we need for history of n
            if f != "PERSON.parquet":
                continue

        # If we got here, we have stuff to do
        df = df.collect()

        # If we have the PERSON table, save the initial patients
        if f == "PERSON.parquet":
            n_initial = df.get_column("person_id").n_unique()

        # Iterate over the codes and remove any instances
        for codes, col, reason in codes_to_remove:
            if col in df.columns:
                n_i = df.get_column(col).n_unique()
                df = df.filter(~pl.col(col).is_in(codes))
                n_f = df.get_column(col).n_unique()
                print(
                    f"\n   - Removed {n_i-n_f} records due to {reason}. ",
                    flush=True,
                    end="",
                )
            else:
                pass

        # Save the file after processing
        df.write_parquet(output_dir / f)

        # -- History of n ---------------------------------------------
        if f == "PERSON.parquet":
            n_final = df.get_column("person_id").n_unique()

            # save report
            str_1 = "\nHistory of n:\n"
            str_2 = f" Initial number of unique patients: {n_initial}\n"
            str_3 = f" Remaining number of unique patients: {n_final}\n"
            str_4 = (
                f" Number of people removed at clean_population: {n_initial-n_final}\n"
            )

            history_msg = str_1 + str_2 + str_3 + str_4

    # Report history of n:
    print(history_msg)

    # -- Restore original stdout and close file -----------------------
    sys.stdout = original_stdout
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generates features from the master table."
    )
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file)

    # %%
