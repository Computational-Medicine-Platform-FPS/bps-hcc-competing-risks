"""
Table 1: the development set by outcome (sex, age at the prediction date and
the 12-month means of the eight laboratory tests), from the workspace's
history stage, with the model's diagnosis flags (data/features) by liver
category and ICD-10 chapter. Writes data/analysis/paper/: Table_R1.xlsx,
Table_R1_diagnoses.csv and Table_R1_missing.csv (laboratory tests without a
result in the window); aggregates only, counts under 10 shown as "<10".
"""

import pathlib

import pandas as pd
import polars as pl
from scipy.stats import chi2_contingency
from tableone import TableOne

from src.cohort import cohort_table
from src.scores.dataprep import gen_scores_raw, load_exp_omopdata
from src.scores.score_computation import pivot_data
from src.utils.files import read_params

OUTPUT = pathlib.Path("data/analysis/paper/Table_R1.xlsx")
GROUPS = ["Event-free", "HCC", "Death without HCC", "Transplant without HCC"]
# Diagnosis rows: (label, the model's groups any of which counts, indented).
# The liver categories and viral hepatitis one by one, every other group by
# ICD-10 chapter, with the blocks most relevant to cirrhosis under it.
DIAGNOSES = [
    ("Liver diseases (K70-K77)", None, False),
    ("Alcoholic liver disease (K70)", ["K70"], True),
    ("Toxic liver disease (K71)", ["K71"], True),
    ("Chronic hepatitis, not elsewhere classified (K73)", ["K73"], True),
    ("Fibrosis and cirrhosis of liver (K74)", ["K74"], True),
    ("Other inflammatory liver diseases (K75)", ["K75"], True),
    ("Other diseases of liver, incl. fatty liver (K76)", ["K76"], True),
    ("Viral hepatitis (B15-B19)", ["B15-B19"], False),
    ("HIV disease (B20-B24)", ["B20-B24"], False),
    ("Neoplasms (C00-C75)", ["C00-C75"], False),
    ("Diseases of the blood (D60-D69)", ["D60-D64", "D65-D69"], False),
    ("Endocrine, nutritional and metabolic diseases (E)", "E", False),
    ("Diabetes mellitus (E10-E14)", ["E10-E14"], True),
    ("Obesity (E65-E68)", ["E65-E68"], True),
    ("Mental and behavioural disorders (F)", "F", False),
    ("Substance use (F10-F19)", ["F10-F19"], True),
    ("Diseases of the nervous system (G)", "G", False),
    ("Diseases of the eye (H)", "H", False),
    ("Diseases of the circulatory system (I)", "I", False),
    ("Hypertensive diseases (I10-I15)", ["I10-I15"], True),
    ("Ischaemic heart disease (I20-I25)", ["I20-I25"], True),
    ("Other forms of heart disease (I30-I52)", ["I30-I52"], True),
    ("Cerebrovascular diseases (I60-I69)", ["I60-I69"], True),
    ("Diseases of the respiratory system (J)", "J", False),
    ("Chronic lower respiratory diseases (J40-J47)", ["J40-J47"], True),
    (
        "Diseases of the digestive system other than liver (K)",
        ["K20-K31", "K50-K52", "K55-K63", "K90-K93"],
        False,
    ),
    ("Diseases of the skin (L)", "L", False),
    ("Diseases of the musculoskeletal system (M)", "M", False),
    ("Diseases of the genitourinary system (N)", "N", False),
    ("Renal failure (N17-N19)", ["N17-N19"], True),
    ("Congenital malformations (Q)", "Q", False),
]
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


def cell(k, n):
    """n (%) of a group, "<10" under 10 patients."""
    return "<10" if 0 < k < 10 else f"{k:,} ({100 * k / n:.1f}%)"


# -- Diagnoses: the model's flags (chronic-condition registry, any date before
# the prediction date), absent for a patient without any registry record --
flags = pd.read_parquet("data/features/chronic_bps_flag_group.parquet")
prefix = "chronic_"
groups = [c.removeprefix(prefix) for c in flags.columns if c.startswith(prefix)]
dx = (
    table1_df.select("person_id", "End state")
    .to_pandas()
    .merge(flags, on="person_id", how="left")
    .fillna({f"{prefix}{g}": 0 for g in groups})
)
size = dx["End state"].value_counts()
rows = []
for label, members, indent in DIAGNOSES:
    if members is None:
        rows.append({"Diagnosis": label, "indent": indent})
        continue
    if members == "none":
        cols = [f"{prefix}{g}" for g in groups]
        has = dx[cols].sum(axis=1) == 0
    else:
        if isinstance(members, str):  # a chapter: every kept group in it
            members = [g for g in groups if g.startswith(members)]
        cols = [f"{prefix}{g}" for g in members if g in groups]
        has = dx[cols].sum(axis=1) > 0
    k = has.groupby(dx["End state"]).sum().reindex(GROUPS, fill_value=0)
    test = pd.crosstab(dx["End state"], has).reindex(GROUPS)
    row = {
        "Diagnosis": label,
        "indent": indent,
        "Overall": cell(int(has.sum()), len(dx)),
    }
    row |= {g: cell(int(k[g]), int(size[g])) for g in GROUPS}
    row["p"] = chi2_contingency(test.to_numpy())[1] if test.shape[1] == 2 else None
    rows.append(row)
pd.DataFrame(rows).to_csv(OUTPUT.parent / "Table_R1_diagnoses.csv", index=False)

# -- Laboratory tests without a result in the 12-month window, by outcome --
lab = table1_df.select("End state", *labels).to_pandas()
miss = []
for label in labels:
    absent = lab[label].isna()
    row = {"Test": label, "Overall": cell(int(absent.sum()), len(lab))}
    k = absent.groupby(lab["End state"]).sum()
    row |= {g: cell(int(k[g]), int(size[g])) for g in GROUPS}
    miss.append(row)
pd.DataFrame(miss).to_csv(OUTPUT.parent / "Table_R1_missing.csv", index=False)
print(pd.DataFrame(rows).to_string(), pd.DataFrame(miss).to_string(), sep="\n")
