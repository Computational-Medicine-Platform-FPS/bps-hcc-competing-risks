"""
Table 1: the development set by outcome (sex, age at the prediction date and
the 12-month means of the eight laboratory tests), from the workspace's
history stage. Writes data/analysis/paper/Table_R1.xlsx; aggregates only.
"""

import pathlib

import polars as pl
from tableone import TableOne

from src.cohort import cohort_table
from src.scores.dataprep import gen_scores_raw, load_exp_omopdata
from src.scores.score_computation import pivot_data
from src.utils.files import read_params

OUTPUT = pathlib.Path("data/analysis/paper/Table_R1.xlsx")
AGE = "Age at prediction date (years)"
# BPS laboratory codes (CLC) -> (name after pivot_data, Table 1 label), in the
# units gen_scores_raw converts them to
LABS = {
    "CLC00166": ("Prothrombin time (PT)", "PT (s)"),
    "CLC00198": ("Platelets", "Platelets count (10^9/L)"),
    "CLC00199": ("Platelet mean volume", "Platelets mean volume (fL)"),
    "CLC00522": ("Bilirubin.total", "Total Bilirubin (µmol/L)"),
    "CLC00541": ("Aspartate aminotransferase", "AST (IU/L)"),
    "CLC00542": ("Alanine aminotransferase", "ALT (IU/L)"),
    "CLC00606": ("Albumin", "Albumin (g/L)"),
    "CLC00813": ("Alpha-1-fetoprotein", "Alpha-1-fetoprotein (µg/L)"),
}
labels = [label for _, label in LABS.values()]

params = read_params("params.yaml")
omopdata = load_exp_omopdata(stage="history")
person = pl.read_parquet("data/history/PERSON.parquet")

# Each patient's mean of each test over the history window
labs = (
    pivot_data(gen_scores_raw(omopdata), list(LABS))
    .rename(dict(LABS.values()))
    .group_by("person_id")
    .agg(pl.col(labels).mean())
)

# The model's death class holds deaths and transplants without HCC; Table 1
# tells them apart by the event that ended each patient's follow-up
transplanted = cohort_table(pathlib.Path("data/clean"), params).filter(
    pl.col("transplant_date") == pl.col("end_date")
)["person_id"]
end_state = (
    pl.when(
        (pl.col("outcome") == 2) & pl.col("person_id").is_in(transplanted.implode())
    )
    .then(pl.lit("Transplant without HCC"))
    .otherwise(
        pl.col("outcome")
        .cast(str)
        .replace({"0": "Event-free", "1": "HCC", "2": "Death without HCC"})
    )
)
prediction_date = pl.col("index_date") - pl.duration(
    days=params["set_history_params"]["horizon"]
)
table1_df = (
    omopdata["outcome"]
    .join(
        person.select("person_id", "birth_datetime", "gender_concept_id"),
        on="person_id",
        how="left",
    )
    .with_columns(
        end_state.alias("End state"),
        ((prediction_date - pl.col("birth_datetime")).dt.total_days() / 365.25).alias(
            AGE
        ),
        pl.col("gender_concept_id")
        .replace_strict({8507: "Male", 8532: "Female"})
        .alias("Gender"),
    )
    .join(labs, on="person_id", how="left")
)

table1 = TableOne(
    table1_df.to_pandas(),
    columns=["End state", "Gender", AGE, *labels],
    categorical=["End state", "Gender"],
    continuous=[AGE, *labels],
    # Laboratory values are skewed (AFP above all): median [IQR], Kruskal-Wallis
    nonnormal=labels,
    dip_test=False,
    normal_test=False,
    tukey_test=True,
    show_histograms=False,
    pval=True,
    groupby="End state",
)
print(table1.tabulate(tablefmt="fancy_grid"))
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
table1.to_excel(OUTPUT)
