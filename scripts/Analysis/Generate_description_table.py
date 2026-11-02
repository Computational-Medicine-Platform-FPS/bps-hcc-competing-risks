# %%
import os
import pathlib
import warnings

import dvc.api
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import yaml
from dotenv import find_dotenv
from tableone import TableOne
from tqdm import tqdm

from src.scores.dataprep import (
    gen_events_raw,
    gen_scores_raw,
    gen_toronto_etiology,
    load_exp_omopdata,
)
from src.scores.score_computation import (
    calculate_albi_score,
    calculate_amap_score,
    calculate_apri_score,
    calculate_toronto_score,
    pivot_data,
)
from src.cohort import cohort_table
from src.utils.icd import translate_icd9

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# -- Load omop data --
# key: DVC exp name
# value: Table in paper
rev_dict = {
    "ternary_365-365_main-features-nopairs": "Table_R1.xlsx",
}

# %%
# rev = "ternary_30-1095_main-features"
for rev in rev_dict:

    print(f"{rev}")
    with dvc.api.open("./params.yaml", rev=rev, mode="rb") as f:
        params = yaml.safe_load(f)
    with dvc.api.open("data/history/PERSON.parquet", rev=rev, mode="rb") as f:
        person = pl.read_parquet(f)

    omopdata = load_exp_omopdata(rev, stage="history")

    # # %%
    # # Check number of distinct ppl in different data stages and revs
    # for s in ["history", "population_clean"]:
    #     for r in rev_dict:
    #         tmp_data = load_exp_omopdata(r, stage=s)
    #         unique_patients = tmp_data["measurement_raw"].get_column("person_id").n_unique()
    #         print(f"{unique_patients:>7} patients have any measurement for rev {r} at stage {s}")

    # %%
    # -- Compute scores --
    scores_raw = gen_scores_raw(omopdata)

    # Define codes used in score computation
    req_measurements = [
        # "CLC00173",  # Leukocytes
        "CLC00166",  # Prothrombin time (PT)
        "CLC00198",  # Platelets counts
        "CLC00199",  # Platelets mean volume
        "CLC00522",  # Bilirubin.total
        "CLC00541",  # Aspartate aminotransferase
        "CLC00542",  # Alanine aminotransferase
        # "CLC00504",  # Creatinine
        "CLC00606",  # Albumin
        # "CLC00506",  # Sodium
        "CLC00813",  # Alpha-1-fetoprotein.tumor marker [Mass/volume] in Serum or Plasma
    ]

    df_scores = pivot_data(scores_raw, req_measurements)

    # Rename to include units
    rename_map = {
        # "Leukocytes": "Leukocytes (10^9/L)",
        "Prothrombin time (PT)": "PT (s)",
        "Platelets": "Platelets count (10^9/L)",
        "Platelet mean volume": "Platelets mean volume (fL)",
        "Aspartate aminotransferase": "AST (IU/L)",
        "Alanine aminotransferase": "ALT (IU/L)",
        # "Creatinine": "Creatinine (mg/dL)",
        "Bilirubin.total": "Total Bilirubin (µmol/L)",
        "Albumin": "Albumin (g/L)",
        "Alpha-1-fetoprotein": "Alpha-1-fetoprotein (µg/L)",
    }
    df_scores = df_scores.rename(rename_map)

    # Get mean value for each patient
    group_columns = [
        "person_id",
        "gender_concept_name",
    ]
    agg_columns = [
        # "Leukocytes (10^9/L)",
        "PT (s)",
        "Platelets count (10^9/L)",
        "Platelets mean volume (fL)",
        "AST (IU/L)",
        "ALT (IU/L)",
        # "Creatinine (mg/dL)",
        "Total Bilirubin (µmol/L)",
        "Albumin (g/L)",
        "Alpha-1-fetoprotein (µg/L)",
    ]

    # Get the mean for each measurement and person_id
    df_scores_mean = df_scores.group_by(group_columns).agg(
        [pl.col(col).mean().alias(f"{col}") for col in agg_columns]
    )

    # %%
    # -- Compute comorbidities and etiology --
    # comorbidites
    diabetes_expr = (
        pl.col("condition_source_value")
        .str.slice(0, 3)
        .is_in(["E08", "E09", "E10", "E11", "E12", "E13"])
    )
    obesity_expr = pl.col("condition_source_value").str.slice(0, 3).is_in(["E66"])

    # Etiology
    # Metabolic dysfunction-associated steatohepatitis: fatty liver (K76.0) and
    # NASH (K75.81), not all of K76 (portal hypertension, hepatorenal...)
    NAFLD_expr = pl.col("condition_source_value").str.slice(0, 5).is_in(["K76.0"]) | (
        pl.col("condition_source_value").str.slice(0, 6).is_in(["K75.81"])
    )
    # Alcoholic Liver Disease
    ALD_expr = pl.col("condition_source_value").str.slice(0, 3).is_in(["K70"])
    # Autoimmune liver disease
    Autoimmune_expr = pl.col("condition_source_value").str.slice(0, 5).is_in(
        ["K74.3", "K75.4"]
    ) | pl.col("condition_source_value").str.slice(0, 6).is_in(["K83.01"])  # PSC

    viral_hepatitis_codes = ["B15", "B16", "B17", "B18", "B19"]
    # Hepatitis C Virus
    HCV_expr = (
        pl.col("condition_source_value")
        .str.slice(0, 5)
        .is_in(["B17.1", "B18.2", "B19.2"])
    )
    # Hepatitis B Virus
    HBV_expr = (
        pl.col("condition_source_value")
        .str.slice(0, 5)
        .is_in(["B17.0", "B18.0", "B18.1", "B19.1"])
    )

    # ICD-9-CM records as their ICD-10-CM equivalents, as in the pipeline
    cond = translate_icd9(omopdata["condition_raw"], omopdata["concept"])

    cond_groups = cond.group_by("person_id").agg(
        # -- Diabetes --
        diabetes_expr.any().alias("Diabetes"),
        # -- Obesity --
        obesity_expr.any().alias("Obesity"),
        # -- NAFLD --
        NAFLD_expr.any().alias("NAFLD"),
        # -- ALD --
        ALD_expr.any().alias("ALD"),
        # -- Autoimmune
        Autoimmune_expr.any().alias("Autoimmune"),
        # -- HCV --
        HCV_expr.any().alias("HCV"),
        # -- HBV --
        HBV_expr.any().alias("HBV"),
    )

    etiology = (
        cond.with_columns(
            # -- NAFLD --
            NAFLD_expr.alias("NAFLD"),
            # -- ALD --
            ALD_expr.alias("ALD"),
            # -- Autoimmune
            Autoimmune_expr.alias("Autoimmune"),
            # -- HCV --
            HCV_expr.alias("HCV"),
            # -- HBV --
            HBV_expr.alias("HBV"),
        )
        .filter(pl.any_horizontal(["NAFLD", "ALD", "Autoimmune", "HCV", "HBV"]))
        .group_by("person_id")
        .agg(
            pl.col(["NAFLD", "ALD", "Autoimmune", "HCV", "HBV"])
            .sort_by(pl.col("condition_start_datetime"))
            .first()
        )
        .unpivot(on=["NAFLD", "ALD", "Autoimmune", "HCV", "HBV"], index="person_id")
        .filter(pl.col("value") == True)
        .select("person_id", "variable")
        .rename({"variable": "Primary etiology of liver disease"})
    )

    # %%
    # -- Retrieve transplant or events --
    outcome = omopdata["outcome"]
    # The death class holds deaths and liver transplants without HCC: told
    # apart here by the event that ended each patient's follow-up
    transplanted = cohort_table(pathlib.Path("data/clean"), params).filter(
        pl.col("transplant_date") == pl.col("end_date")
    )["person_id"]
    outcome = outcome.with_columns(
        pl.when(
            (pl.col("outcome") == 2) & pl.col("person_id").is_in(transplanted.implode())
        )
        .then(pl.lit("Transplant without HCC"))
        .otherwise(
            pl.col("outcome")
            .cast(str)
            .replace({"0": "Event-free", "1": "HCC", "2": "Death without HCC"})
        )
        .alias("End state")
    )

    # Compute age
    outcome = outcome.join(
        person.select("person_id", "birth_datetime", "gender_concept_id"),
        on="person_id",
        how="left",
    ).with_columns(
        (
            (
                pl.col("index_date")
                - pl.duration(days=params["set_history_params"]["horizon"])
                - pl.col("birth_datetime")
            ).dt.total_days()
            / 365.25
        ).alias("Age at prediction date (years)")
    )

    # %%
    # -- Join everything --
    table1_df = (
        outcome.join(df_scores_mean, on="person_id", how="left")
        .join(cond_groups, on="person_id", how="left")
        .join(etiology, on="person_id", how="left")
    )

    # For comorbidities, fill with False
    comorbidities_cols = cond_groups.columns
    comorbidities_cols.remove("person_id")
    table1_df = table1_df.with_columns(pl.col(comorbidities_cols).fill_null(False))

    # For etiolofies, fill with None
    etiology_cols = etiology.columns
    etiology_cols.remove("person_id")
    table1_df = table1_df.with_columns(pl.col(etiology_cols).fill_null("None"))

    table1_df

    # # %%
    # # -- Restrict to a specific cohort --
    # patients_with_A3B = A3B_score_3.get_column("person_id").to_list()
    # table1_df = table1_df.filter(pl.col("person_id").is_in(patients_with_A3B))

    # %%
    # -- Rename for paper --
    columns_map = {"outcome": "Developed HCC", "gender_concept_id": "Gender"}

    table1_df = table1_df.rename(columns_map).with_columns(
        pl.col("Developed HCC").cast(str).replace({"0": "No", "1": "Yes"}),
        pl.col("Gender").replace_strict({8507: "Male", 8532: "Female"}),
        pl.col("Diabetes").cast(str).replace({"false": "No", "true": "Yes"}),
        pl.col("Obesity").cast(str).replace({"false": "No", "true": "Yes"}),
    )
    table1_df

    # %%
    # -- Generate table1 --
    # Select relevant columns and its type
    columns = [
        # -- General
        # "Developed HCC",
        "End state",
        "Gender",
        "Age at prediction date (years)",
        # # -- Etiology
        # "Diabetes",
        # "Obesity",
        # "Primary etiology of liver disease",
        # -- Measurements
        # "Leukocytes (10^9/L)",
        "PT (s)",
        "Platelets count (10^9/L)",
        "Platelets mean volume (fL)",
        "AST (IU/L)",
        "ALT (IU/L)",
        # "Creatinine (mg/dL)",
        "Total Bilirubin (µmol/L)",
        "Albumin (g/L)",
        "Alpha-1-fetoprotein (µg/L)",
        # -- Score
        # "ALBI",
        # "APRI",
        # "aMAP",
        # "Toronto Score",
        # "A3G",
    ]
    categorical = [
        # "Developed HCC",
        "End state",
        "Gender",
        # "Diabetes",
        # "Obesity",
        # "Primary etiology of liver disease",
    ]
    continuous = [
        "Age at prediction date (years)",
        # "year_of_birth",
        # "year_of_death",
        # "Leukocytes (10^9/L)",
        "PT (s)",
        "Platelets count (10^9/L)",
        "Platelets mean volume (fL)",
        "AST (IU/L)",
        "ALT (IU/L)",
        # "Creatinine (mg/dL)",
        "Total Bilirubin (µmol/L)",
        "Albumin (g/L)",
        "Alpha-1-fetoprotein (µg/L)",
        # "ALBI",
        # "APRI",
        # "aMAP",
        # "Toronto Score",
        # "A3G",
    ]

    table1 = TableOne(
        table1_df.to_pandas(),
        columns=columns,
        categorical=categorical,
        continuous=continuous,
        # labs are skewed (AFP above all): median [IQR] and Kruskal-Wallis
        nonnormal=[c for c in continuous if c != "Age at prediction date (years)"],
        dip_test=False,
        normal_test=False,
        tukey_test=True,
        show_histograms=False,
        pval=True,
        groupby="End state",
    )
    print(table1.tabulate(tablefmt="fancy_grid"))
    table1.to_excel(f"data/analysis/paper/{rev_dict[rev]}")
