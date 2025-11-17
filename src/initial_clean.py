"""
This scripts iterates over the raw data to remove patients or records
that should not be present in the dataset.

This script has limited parameters due to the heterogenity of projects.
For the pipeline to work, the next stage needs all tables.
At the end of this script, all tables must be present in the save_dir,
whether they were processed or not.

Add functions as needed. They only need to return:
- a list of values, eg, [1234,1314,1512]
- the column name where those values need to be removed from, eg. "person_id",
- a short string to print during processing to clarify why the records are being removed.

This could be further extended by adding and external parameters file
and creating some general functions that used them and do
common tasks (remove people that has some record from every table, etc.).
This is not a priority at the moment.
"""

import argparse
import os
import pathlib
import shutil
import sys

import polars as pl

from src.utils.files import read_params, read_raw_table
from src.utils.TeeOutput import TeeOutput, print_params

# %%


def get_patients_with_hcc_without_cirrhosis():
    """Some patients have hepatocarcinoma, but do not have
    a record for cirrhosis. These do not fit the criteria
    of the project so they are removed."""

    # -- Params -------------------------------------------------------
    codes_cirrhosis = [
        "K70.30",
        "K70.31",
        "K71.7",
        "K74.0",
        "K74.00",
        "K74.01",
        "K74.02",
        "K74.1",
        "K74.2",
        "K74.3",
        "K74.4",
        "K74.5",
        "K74.60",
        "K74.69",
    ]
    codes_hcc = ["C22.0"]

    # -- Read tables --------------------------------------------------
    cond: pl.DataFrame = read_raw_table("CONDITION_OCCURRENCE", output_frame="polars")

    # Get patients with HCC who don't have cirrhosis
    patients_with_hcc_without_cirrhosis = (
        cond.group_by("person_id")
        .agg(
            [
                pl.col("condition_source_value")
                .is_in(codes_hcc)
                .any()
                .alias("has_hcc"),
                pl.col("condition_source_value")
                .is_in(codes_cirrhosis)
                .any()
                .alias("has_cirrhosis"),
            ]
        )
        .filter(pl.col("has_hcc") & ~pl.col("has_cirrhosis"))
        .get_column("person_id")
        .unique()
        .to_list()
    )

    # Return the list of patients that need to be removed because they have
    # hcc without cirrhosis
    # Also return the column where these patients codes are
    # Also return a message to clarify why are they removed during processing
    return patients_with_hcc_without_cirrhosis, "person_id", "hcc without cirrhosis"


def get_patients_without_alpha1_marker():
    """
    The measurement 3039783-OMOP, Alpha-1-fetoprotein.tumor marker [Mass/volume]
    in Serum or Plasma, seems to be a good feature.

    It might be interesting to test what happens if we only include ppl with at
    least one measurement of it.

    This function returns those patients that DO NOT HAVE any measurement of this
    marker, so only people with at least 1 remain.
    """

    # -- Params -------------------------------------------------------
    code_alpha1 = [3039783]

    # -- Read tables --------------------------------------------------
    meas: pl.DataFrame = read_raw_table("MEASUREMENT", output_frame="polars")

    # Get patients with HCC who don't have cirrhosis
    patients_without_alpha1 = (
        meas.group_by("person_id")
        .agg(
            [
                pl.col("measurement_concept_id")
                .is_in(code_alpha1)
                .any()
                .alias("has_alpha1"),
            ]
        )
        .filter(~pl.col("has_alpha1"))
        .get_column("person_id")
        .unique()
        .to_list()
    )
    # Return the list of patients that need to be removed because they
    # DO NOT HAVE any alpha1 measurements
    # Also returns the column where these patients codes are
    return patients_without_alpha1, "person_id", "no alpha1"


def get_patients_with_previous_tumors():
    """
    Identify HCC patients with prior cancer diagnoses for exclusion.

    All patients with another type of cancer prior to the diagnosis of HCC
    should be excluded (these could be liver metastases and not primary tumors).
    Cases diagnosed with another type of cancer after HCC should not be ruled out.

    Filters patients who had any cancer diagnosis (malignant, in situ, or
    uncertain behavior) before their first hepatocellular carcinoma (HCC)
    diagnosis. Excludes other C22.x liver cancers but includes all other
    cancer types (C00-C97, D00-D09, D37-D48) based on ICD-10 codes.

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
    cond: pl.DataFrame = read_raw_table("CONDITION_OCCURRENCE", output_frame="polars")

    # Create a column with categories
    cond = cond.with_columns(
        pl.col("condition_source_value").str.slice(0, 3).alias("ICD-3Char")
    )

    # -- Build the possible categories of cancers
    cancer_codes_malign = [f"C{str(n).zfill(2)}" for n in range(0, 98)]
    # Ignore C22.0 hcc
    cancer_codes_malign.remove("C22")
    cancer_codes_c22 = [
        "C22.1",
        "C22.2",
        "C22.3",
        "C22.4",
        "C22.7",
        "C22.9",
    ]
    cancer_codes_insitu = [f"D{str(n).zfill(2)}" for n in range(0, 10)]
    cancer_codes_uncertain = [f"D{str(n).zfill(2)}" for n in range(37, 49)]

    # Combine them into an Enum
    cancer_codes = (
        cancer_codes_malign
        + cancer_codes_c22
        + cancer_codes_insitu
        + cancer_codes_uncertain
    )
    cancer_codes = pl.Enum(cancer_codes)

    # Create new column with only cancer columns
    cond = cond.with_columns(
        pl.col("ICD-3Char").cast(cancer_codes, strict=False).alias("cancer_code")
    )

    # Check if a patient with a cancer had it before hcc
    hcc_patients = (
        # Get only patients with hcc
        cond.filter(pl.col("condition_source_value") == "C22.0")
        # Sort them to keep only the first diagnosis
        .sort(["person_id", "condition_start_datetime"])
        .unique(subset=["person_id"], keep="first")
        # Keep only person and start
        .select(["person_id", "condition_start_datetime"])
        .rename({"condition_start_datetime": "hcc_start"})
    )

    # Check if a patient with a cancer had it before hcc
    cancer_patients = (
        # Get only patients with cancer
        cond.filter(pl.col("cancer_code").is_not_null())
        # Sort them to keep only the first diagnosis
        .sort(["person_id", "condition_start_datetime"])
        .unique(subset=["person_id"], keep="first")
        # Keep only person and start
        .select(["person_id", "condition_start_datetime", "cancer_code"])
        .rename({"condition_start_datetime": "cancer_start"})
    )

    # Join both by person_id and discard those where cancer_start was
    # before hcc start
    patients_with_previous_cancer = hcc_patients.join(
        cancer_patients,
        left_on="person_id",
        right_on="person_id",
        how="inner",  # I want ppl on both sides
    ).filter(pl.col("cancer_start") < pl.col("hcc_start"))

    # Return the list of patients that need to be removed because they
    # HAVE a previous diagnosis of cancer
    return (
        patients_with_previous_cancer["person_id"].to_list(),
        "person_id",
        "previous cancer",
    )


def get_patients_with_less_6month_monitoring():
    """
    Identify HCC patients with 6 month or less between cirrosis and hcc diagnosis.

    Since cancer doubles its size every 6 months on average, a diagnosis with only
    6 months means the cancer was already there.

    Returns
    -------
    patient_ids : list
        Person IDs of patients with cancer diagnosed before HCC.
    id_column : str
        Column name for the identifiers ('person_id').
    exclusion_reason : str
        Description of exclusion criterion ('less than 6 month monitoring').
    """

    # -- Params -------------------------------------------------------
    codes_cirrhosis = [
        "K70.30",
        "K70.31",
        "K71.7",
        "K74.0",
        "K74.00",
        "K74.01",
        "K74.02",
        "K74.1",
        "K74.2",
        "K74.3",
        "K74.4",
        "K74.5",
        "K74.60",
        "K74.69",
    ]
    codes_hcc = ["C22.0"]

    # -- Read tables --------------------------------------------------
    cond: pl.DataFrame = read_raw_table("CONDITION_OCCURRENCE", output_frame="polars")

    # -- Filter for cirrhosis and HCC diagnoses -----------------------
    cirrhosis = (
        cond.filter(pl.col("condition_source_value").is_in(codes_cirrhosis))
        .select(["person_id", pl.col("condition_start_date").alias("cirrhosis_date")])
        .group_by("person_id")
        .agg(pl.col("cirrhosis_date").min())
    )

    hcc = (
        cond.filter(pl.col("condition_source_value").is_in(codes_hcc))
        .select(["person_id", pl.col("condition_start_date").alias("hcc_date")])
        .group_by("person_id")
        .agg(pl.col("hcc_date").min())
    )

    # Join both by person_id and discard those where cancer_start was
    # before hcc start
    patients_with_less_6month_monitoring = (
        cirrhosis.join(
            hcc,
            left_on="person_id",
            right_on="person_id",
            how="inner",
        )
        .with_columns(
            monitor_time=(pl.col("hcc_date") - pl.col("cirrhosis_date")).dt.total_days()
        )
        .filter(pl.col("monitor_time") <= 180)
        .unique(subset="person_id")
        .get_column("person_id")
        .to_list()
    )

    # Return the list of patients that need to be removed because they have
    # less than 6 month of monitoring
    # Also return the column where these patients codes are
    # Also return a message to clarify why are they removed during processing
    return (
        patients_with_less_6month_monitoring,
        "person_id",
        "less than 6 month monitoring",
    )


def get_patients_with_pregnancy():
    """
    Identify HCC patients with a pregnancy.

    Pregnancy also causes the generation of alfa-1-fetoprotein, interfering
    with its use for prediction of hcc.

    Filters patients who had any icd10 code related to pregnancy (O00-O9A).

    Returns
    -------
    patient_ids : list
        Person IDs of patients with pregnancy-related codes.
    id_column : str
        Column name for the identifiers ('person_id').
    exclusion_reason : str
        Description of exclusion criterion ('pregnancy-related condition').
    """

    # -- Read tables --------------------------------------------------
    cond: pl.DataFrame = read_raw_table("CONDITION_OCCURRENCE", output_frame="polars")

    # Create a column with categories
    cond = cond.with_columns(
        pl.col("condition_source_value").str.slice(0, 2).alias("ICD-2Char")
    )

    # -- Build the possible categories of pregnancy-related codes
    preg_codes = [f"O{str(n).zfill(1)}" for n in range(0, 10)]
    # Create an Enum category with it
    preg_codes = pl.Enum(preg_codes)

    # Create new column with only cancer columns
    patients_with_pregnancy = (
        cond.with_columns(
            pl.col("ICD-2Char").cast(preg_codes, strict=False).alias("preg_code")
        )
        .filter(~pl.col("preg_code").is_null())
        .select("person_id")
        .unique()
    )

    # Return the list of patients that need to be removed because they
    # HAVE a pregnancy related code
    return (
        patients_with_pregnancy["person_id"].to_list(),
        "person_id",
        "pregnancy-related condition",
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
    input_dir = repo_data_folder / "raw/"
    output_dir = repo_data_folder / "clean/"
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
    print("Initial clean stage will:", flush=True)
    # Initialize the codes_to_remove
    codes_to_remove = []

    # -- Add here more if clauses to add cleaning functions
    if clean_params.get("remove_hcc_without_cirrhosis", False):
        print(" - remove patients with hcc but without cirrhosis")
        codes_to_remove.append(get_patients_with_hcc_without_cirrhosis())

    if clean_params.get("remove_without_alpha1", False):
        print(" - remove patients with no alpha-1-fetoprotein marker")
        codes_to_remove.append(get_patients_without_alpha1_marker())

    if clean_params.get("remove_with_previous_cancer", False):
        print(" - remove patients with cancer previous to hcc diagnosis")
        codes_to_remove.append(get_patients_with_previous_tumors())

    if clean_params.get("remove_less_6month_monitoring", False):
        print(" - remove patients with less than 6 months of monitoring")
        codes_to_remove.append(get_patients_with_less_6month_monitoring())

    if clean_params.get("remove_with_pregnancy", False):
        print(" - remove patients with pregnancy-related icd10 codes")
        codes_to_remove.append(get_patients_with_pregnancy())

    # -- Clean the files ----------------------------------------------

    # Get the columns to be checked
    cols_to_check = [col for _codes, col, _reason in codes_to_remove]
    # Remove duplices
    cols_to_check = list(set(cols_to_check))

    # Iterate over the files
    print("Cleaning files...", flush=True, end="")
    for f in os.listdir(input_dir):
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
            str_4 = f" Number of people removed at initial_clean: {n_initial-n_final}\n"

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
