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
    calculate_a3b_score_3,
    calculate_albi_score,
    calculate_amap_score,
    calculate_apri_score,
    calculate_toronto_score,
    pivot_data,
)
from src.utils.tables import add_concept_name_column

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# -- Load omop data --
# rev = "ashen-feme" # Does not work 07042026
# rev = "shoed-kana" # Does not work 07042026
# rev = "licit-yogi" # Does not work 07042026
# rev = "oared-snug" #
# rev = "ebony-data" # Latest run from bps-pred-hcc_runs
rev = "prima-wads"  # Latest experiment rerun after clean up

with dvc.api.open("./params.yaml", rev=rev, mode="rb") as f:
    params = yaml.safe_load(f)
with dvc.api.open("data/scores_raw/events.parquet", rev=rev, mode="rb") as f:
    events = pl.read_parquet(f)
with dvc.api.open("data/population_clean/PERSON.parquet", rev=rev, mode="rb") as f:
    person = pl.read_parquet(f)
with dvc.api.open(
    "data/scores_restricted/restricted_A3B_score_3.parquet", rev=rev, mode="rb"
) as f:
    A3B_score_3 = pl.read_parquet(f)
with dvc.api.open("data/scores_raw/output.log", rev=rev, mode="r") as f:
    output_raw = f.readlines()
with dvc.api.open("data/scores_restricted/output.log", rev=rev, mode="r") as f:
    output_restricted = f.readlines()

omopdata = load_exp_omopdata(rev, stage="population_clean")

# %%
# -- Compute scores --
scores_raw = gen_scores_raw(omopdata)

# Define codes used in score computation
req_measurements = [
    "CLC00173",  # Leukocytes
    "CLC00198",  # Platelets
    "CLC00541",  # Aspartate aminotransferase
    "CLC00542",  # Alanine aminotransferase
    "CLC00504",  # Creatinine
    "CLC00522",  # Bilirubin.total
    "CLC00606",  # Albumin
    "CLC00506",  # Sodium
    "CLC00813",  # Alpha-1-fetoprotein.tumor marker [Mass/volume] in Serum or Plasma
]

df_scores = pivot_data(scores_raw, req_measurements)

# Compute the scores we want
df_scores = calculate_amap_score(df_scores)
df_scores = calculate_apri_score(df_scores)
df_scores = calculate_toronto_score(df_scores)
df_scores = calculate_albi_score(df_scores)
df_scores = calculate_a3b_score_3(df_scores)

# Fix creatitinina units (it is in umol/L, should be in mg/dL)
df_scores = df_scores.with_columns((pl.col("Creatinine") / 88.402).alias("Creatinine"))

# Rename to include units
rename_map = {
    "Leukocytes": "Leukocytes (10^9/L)",
    "Platelets": "Platelets (10^9/L)",
    "Aspartate aminotransferase": "AST (IU/L)",
    "Alanine aminotransferase": "ALT (IU/L)",
    "Creatinine": "Creatinine (mg/dL)",
    "Bilirubin.total": "Bilirubin (µmol/L)",
    "Albumin": "Albumin (g/L)",
    "Alpha-1-fetoprotein": "Alpha-1-fetoprotein (µg/L)",
    "ALBI_score": "ALBI",
    "APRI_score": "APRI",
    "aMAP_risk_score": "aMAP",
    "toronto_score": "Toronto Score",
    "A3B_score_3": "A3G",
}
df_scores = df_scores.rename(rename_map)

# Get mean value for each patient
group_columns = [
    "person_id",
    "gender_concept_name",
    "toronto_etiology",
]
agg_columns = [
    "Leukocytes (10^9/L)",
    "Platelets (10^9/L)",
    "AST (IU/L)",
    "ALT (IU/L)",
    "Creatinine (mg/dL)",
    "Bilirubin (µmol/L)",
    "Albumin (g/L)",
    "Alpha-1-fetoprotein (µg/L)",
    "ALBI",
    "APRI",
    "aMAP",
    "Toronto Score",
    "A3G",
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
# Metabolic dysfunction-associated steatohepatitis
NAFLD_expr = pl.col("condition_source_value").str.slice(0, 3).is_in(["K76"]) | (
    pl.col("condition_source_value").str.slice(0, 5).is_in(["K75.8"])
)
# Alcoholic Liver Disease
ALD_expr = pl.col("condition_source_value").str.slice(0, 3).is_in(["K70"])
# Autoimmune liver disease
Autoimmune_expr = (
    pl.col("condition_source_value").str.slice(0, 5).is_in(["K74.3", "K75.4", "K783.0"])
)

viral_hepatitis_codes = ["B15", "B16", "B17", "B18", "B19"]
# Hepatitis C Virus
HCV_expr = (
    pl.col("condition_source_value").str.slice(0, 5).is_in(["B17.1", "B18.2", "B19.2"])
)
# Hepatitis B Virus
HBV_expr = (
    pl.col("condition_source_value")
    .str.slice(0, 5)
    .is_in(["B17.0", "B18.0", "B18.1", "B19.1"])
)

cond = omopdata["condition_raw"]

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
events = events.with_columns(
    pl.col("event")
    .cast(str)
    .replace({"0": "Censored", "1": "HCC", "2": "Death", "3": "Transplant"})
    .alias("End state")
)

# Compute age
events = events.join(
    person.select("person_id", "birth_datetime"), on="person_id", how="left"
).with_columns(
    (
        (pl.col("cirrhosis_date") - pl.col("birth_datetime")).dt.total_days() / 365.25
    ).alias("Age")
)


# %%
# -- Join everything --
table1_df = (
    events.join(df_scores_mean, on="person_id", how="left")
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

# %%
# -- Restrict to a specific cohort --
patients_with_A3B = A3B_score_3.get_column("person_id").to_list()
table1_df = table1_df.filter(pl.col("person_id").is_in(patients_with_A3B))

# %%
# -- Rename for paper --
columns_map = {"outcome": "Developed HCC", "gender_concept_name": "Gender"}

table1_df = table1_df.rename(columns_map).with_columns(
    pl.col("Developed HCC").cast(str).replace({"0": "No", "1": "Yes"}),
    pl.col("Gender").replace({"MALE": "Male", "FEMALE": "Female"}),
    pl.col("Diabetes").cast(str).replace({"false": "No", "true": "Yes"}),
    pl.col("Obesity").cast(str).replace({"false": "No", "true": "Yes"}),
)
table1_df

# %%
# -- Generate table1 --
# Select relevant columns and its type
columns = [
    # -- General
    "Developed HCC",
    "End state",
    "Gender",
    "Age",
    # -- Etiology
    "Diabetes",
    "Obesity",
    "Primary etiology of liver disease",
    # -- Measurements
    "Leukocytes (10^9/L)",
    "Platelets (10^9/L)",
    "AST (IU/L)",
    "ALT (IU/L)",
    "Creatinine (mg/dL)",
    "Bilirubin (µmol/L)",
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
    "Developed HCC",
    "End state",
    "Gender",
    "Diabetes",
    "Obesity",
    "Primary etiology of liver disease",
]
continuous = [
    "Age",
    # "year_of_birth",
    # "year_of_death",
    "Leukocytes (10^9/L)",
    "Platelets (10^9/L)",
    "AST (IU/L)",
    "ALT (IU/L)",
    "Creatinine (mg/dL)",
    "Bilirubin (µmol/L)",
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
    dip_test=False,
    normal_test=False,
    tukey_test=True,
    show_histograms=False,
    pval=True,
    groupby="Developed HCC",
)
print(table1.tabulate(tablefmt="fancy_grid"))
table1.to_csv("data/analysis/pop_descrp.csv")
