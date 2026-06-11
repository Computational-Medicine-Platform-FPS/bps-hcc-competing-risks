"""
Resulta que hay muchos muertos en los pacientes de hcc.

Esto puede tener implicaciones en el modelo, en el sentido
de que puede estar aprendiendo un
"""

# %%
import math
import os

import dvc.api
import joblib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from dotenv import find_dotenv
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import confusion_matrix

from src.utils.metrics import calculate_confusion_matrix_metrics
from src.utils.tables import add_concept_name_column

# %%
os.chdir(os.path.dirname(find_dotenv()))
print(os.getcwd())

# %%
# Load data

# "lived-ages",  # Minimal run without any patient removal
# "yolky-goos",  # Minimal run without pregnant
# "taunt-seep",  # Minimal run without pregnant or no-date cirrhotic
# "rummy-friz",  # without pregnant,no-date cirrhotic, hcc-without_cirrosis
# "hilly-envy",  # as as rummy-friz, but without cancer previos to hcc
# "unlet-gude",  # as as hilly-envy, but without transplant previous to hcc
# "pappy-pech",  # as as unlet-gude, but without less than 3 month monitoring
# "biped-crag",  # as as unlet-gude, but without less than 6 month monitoring

rev = "roman-zips"  # Training normally,
# rev = "astir-vega"  # Removing all deaths in train, testing on test (without train) and all dead patients

stage = "population_clean"

# Load cv_results
with dvc.api.open("data/train/cv_results.pkl", rev=rev, mode="rb") as f:
    cv_results = joblib.load(f)

# Load features
with dvc.api.open("data/train/X.parquet", rev=rev, mode="rb") as f:
    X = pd.read_parquet(f)

try:
    with dvc.api.open("data/train/X_original.parquet", rev=rev, mode="rb") as f:
        X_original = pd.read_parquet(f)
except Exception as e:
    print(f"Could not load X_original.parquet: {e}")
    X_original = None

with dvc.api.open("data/train/y.parquet", rev=rev, mode="rb") as f:
    y = pd.read_parquet(f)

# Load outcome to classify by case vs control
with dvc.api.open(f"data/{stage}/outcome.parquet", rev=rev, mode="rb") as f:
    outcome = pl.read_parquet(f)

# Load death to classify by death vs no-death
with dvc.api.open(f"data/{stage}/DEATH.parquet", rev=rev, mode="rb") as f:
    death = pl.read_parquet(f)
death = death.select("person_id", "death_date")

with dvc.api.open(
    f"data/{stage}/CONDITION_OCCURRENCE.parquet", rev=rev, mode="rb"
) as f:
    cond = pl.read_parquet(f)
with dvc.api.open(f"data/{stage}/CONCEPT.parquet", rev=rev, mode="rb") as f:
    concept = pl.read_parquet(f)
cond = add_concept_name_column(
    cond, "condition_source_concept_id", concept, output_frame="polars"
)
with dvc.api.open(f"data/{stage}/PERSON.parquet", rev=rev, mode="rb") as f:
    person = pl.read_parquet(f)

# %%
# Load full data
# Join outcome with death to see how they die or not
df_full = outcome.join(death, on="person_id", how="left").with_columns(
    pl.when(pl.col("death_date").is_null())
    .then(pl.lit("No"))
    .otherwise(pl.lit("Yes"))
    .alias("death"),
    (pl.col("death_date") - pl.col("index_date"))
    .dt.total_days()
    .alias("days_from_index_to_death"),
)
df_full

# %%
# Retrieve the split probabilities
idx_split = 0

# Get the estimator
pipeline = cv_results["estimator"][idx_split]
# Optimal threshold line (from cv_results, in probability → log odds)
optimal_threshold_p = cv_results["optimal_threshold"][idx_split]

# Get the list of patients and their data
train_idx = cv_results["indices"]["train"][idx_split]
calib_idx = cv_results["indices"]["calib"][idx_split]
test_idx = cv_results["indices"]["test"][idx_split]

# Take the actual patients for each split
X_train, X_calib, X_test = X.iloc[train_idx], X.iloc[calib_idx], X.iloc[test_idx]
y_train, y_calib, y_test = y.iloc[train_idx], y.iloc[calib_idx], y.iloc[test_idx]

# Get all patients that are not in train or calib
patients_used_in_train_calib = list(set(X_train.index).union(set(X_calib.index)))
patients_used_in_train_calib_test = list(
    set(X_train.index).union(set(X_calib.index)).union(set(X_test.index))
)

# %%
# Check presence of death in train and calib
df_full.join(pl.from_pandas(X.reset_index()), on="person_id", how="right").filter(
    pl.col("person_id").is_in(patients_used_in_train_calib)
).group_by("death", "outcome").len()

# %%
# Check predictions on test set
y_proba = pipeline.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= optimal_threshold_p).astype(int)

pl.DataFrame({"prob_hcc1": y_proba, "pred_hcc1": y_pred}).with_columns(
    (pl.col("prob_hcc1") >= optimal_threshold_p).alias("pred_hcc1")
).group_by("pred_hcc1").len()


# %%
# Now compute probabilities for all patients that are not in train or calib,
# which includes test and all the rest of the population who actually died
if X_original is None:
    print("X_original not available, plotting for test population.")
    X_to_test = pl.from_pandas(X_test.reset_index())
else:
    X_to_test = pl.DataFrame(X_original.reset_index()).filter(
        ~pl.col("person_id").is_in(patients_used_in_train_calib)
    )

print(
    df_full.join(X_to_test, on="person_id", how="right")
    .group_by("death", "outcome")
    .len()
)

proba = pl.DataFrame(
    pipeline.predict_proba(X_to_test.drop("person_id")),
    schema=["prob_hcc0", "prob_hcc1"],
)
# Append the person_id
proba = proba.with_columns(X_to_test.select("person_id"))

# Put the probabilities in df for later
df = df_full.join(
    proba.select("person_id", "prob_hcc0", "prob_hcc1"), on="person_id", how="right"
).with_columns((pl.col("prob_hcc1") >= optimal_threshold_p).alias("pred_hcc1"))

df.group_by("pred_hcc1").len()


# %%
# Compute Odds Ratio (OR) and Log Odds Ratio (Log OR) on the full population
#
# For a 2x2 contingency table:
#
#              HCC=1 (event)   HCC=0 (no event)
# Death=Yes |      a         |        b        |
# Death=No  |      c         |        d        |
#
# OR = (a * d) / (b * c)
# Where:
#   a = count of HCC=1 in patients who DID die
#   b = count of HCC=0 in patients who DID die
#   c = count of HCC=1 in patients who did NOT die
#   d = count of HCC=0 in patients who did NOT die
#
# A OR > 1 means HCC is more likely in the death group
# A OR < 1 means HCC is more likely in the non-death group

contingency_table = (
    df.group_by("outcome", "death").len().pivot(index="death", on="outcome")
)
contingency_table

# Extract raw counts from the 2x2 contingency table
a = contingency_table.filter(pl.col("death") == "Yes")["1"].item()  # HCC=1, Death=Yes
b = contingency_table.filter(pl.col("death") == "Yes")["0"].item()  # HCC=0, Death=Yes
c = contingency_table.filter(pl.col("death") == "No")["1"].item()  # HCC=1, Death=No
d = contingency_table.filter(pl.col("death") == "No")["0"].item()  # HCC=0, Death=No

# Guard against zero cells, which would make log(OR) undefined
assert all(
    x > 0 for x in [a, b, c, d]
), "Zero cell detected — consider Haldane-Anscombe correction (+0.5)"

# Compute OR using the count-based formula: (a * d) / (b * c)
OR = (a * d) / (b * c)
LogOR = np.log(OR)

# Standard Error of Log OR, derived from the delta method
# SE = sqrt(1/a + 1/b + 1/c + 1/d)
SE_LogOR = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)

# 95% Confidence Interval for OR (exponentiated from log scale)
CI_lower = np.exp(LogOR - 1.96 * SE_LogOR)
CI_upper = np.exp(LogOR + 1.96 * SE_LogOR)

print(f"OR: {OR:.3f} (95% CI: {CI_lower:.3f} – {CI_upper:.3f})")
print(f"Log OR: {LogOR:.3f} ± {SE_LogOR:.3f}")


# %%
# Plot distributions
# ── Config ─────────────────────────────────────────────────────────────────────
PALETTE = {
    0: "#4C9BE8",
    1: "#E8634C",
    2: "#4CD6E8",
    3: "#E4A214",
}  # blue = no HCC, red = HCC
LABELS = {
    0: "HCC = 1 | Death",
    1: "HCC = 0 | Death",
    2: "HCC = 1 | No Death",
    3: "HCC = 0 | No Death",
}
ALPHA_KDE = 0.35
ALPHA_BOX = 0.75

# ── Extract arrays from Polars ─────────────────────────────────────────────────
# Predicted probability of HCC=1 for each true outcome group
df = df.filter(pl.col("prob_hcc1").is_not_null())
prob_pos_death = df.filter((pl.col("outcome") == 1) & (pl.col("death") == "Yes"))[
    "prob_hcc1"
].to_numpy()  # true HCC=1, death
prob_neg_death = df.filter((pl.col("outcome") == 0) & (pl.col("death") == "Yes"))[
    "prob_hcc1"
].to_numpy()  # true HCC=0, death
prob_pos_nodeath = df.filter((pl.col("outcome") == 1) & (pl.col("death") == "No"))[
    "prob_hcc1"
].to_numpy()  # true HCC=1, non death
prob_neg_nodeath = df.filter((pl.col("outcome") == 0) & (pl.col("death") == "No"))[
    "prob_hcc1"
].to_numpy()  # true HCC=0, non death


def prob_to_log_odds(p: np.ndarray) -> np.ndarray:
    """Logit transformation — converts probability to log odds."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# ── Transform all groups ───────────────────────────────────────────────────────
lo_neg_death = prob_to_log_odds(prob_neg_death)
lo_pos_death = prob_to_log_odds(prob_pos_death)
lo_pos_nodeath = prob_to_log_odds(prob_pos_nodeath)
lo_neg_nodeath = prob_to_log_odds(prob_neg_nodeath)

# Prevalence reference line
prevalence_p = cv_results["test_PV"][idx_split]
prevalence_lo = prob_to_log_odds(np.array([prevalence_p]))[0]

# Optimal threshold line
optimal_threshold_lo = prob_to_log_odds(np.array([optimal_threshold_p]))[0]

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle(
    "Log Odds of Predicted HCC Probability by Outcome & Death",
    fontsize=13,
    fontweight="bold",
)

groups = [
    (
        0,
        lo_pos_death,
        f"HCC=1 | Death    (n={len(lo_pos_death)},   μ={lo_pos_death.mean():.2f})",
    ),
    (
        1,
        lo_neg_death,
        f"HCC=0 | Death    (n={len(lo_neg_death)},   μ={lo_neg_death.mean():.2f})",
    ),
    (
        2,
        lo_pos_nodeath,
        f"HCC=1 | No Death (n={len(lo_pos_nodeath)}, μ={lo_pos_nodeath.mean():.2f})",
    ),
    (
        3,
        lo_neg_nodeath,
        f"HCC=0 | No Death (n={len(lo_neg_nodeath)}, μ={lo_neg_nodeath.mean():.2f})",
    ),
]

# ── Left: KDE ─────────────────────────────────────────────────────────────────
for key, data, label in groups:
    sns.kdeplot(
        data,
        ax=axes[0],
        color=PALETTE[key],
        fill=True,
        alpha=0.35,
        linewidth=2,
        label=label,
    )

axes[0].axvline(
    prevalence_lo,
    color="black",
    linestyle="--",
    linewidth=1.2,
    alpha=0.7,
    label=f"Prevalence reference ({prevalence_lo:.2f})",
)

axes[0].axvline(
    optimal_threshold_lo,
    color="red",
    linestyle="-",
    linewidth=1.2,
    alpha=0.7,
    label=f"Optimal threshold ({optimal_threshold_lo:.2f})",
)

axes[0].set_xticks(range(-10, 2))
axes[0].set_xlim(-10, 2)
axes[0].set_title("KDE — Log Odds of Predicted Probability", fontsize=11)
axes[0].set_xlabel("Log Odds")
axes[0].set_ylabel("Density")
axes[1].set_ylim(0, 0.5)
axes[0].legend(fontsize=8)

# ── Right: Boxplot ─────────────────────────────────────────────────────────────
box_data = [d for _, d, _ in groups]
box_colors = [PALETTE[k] for k, _, _ in groups]
box_labels = [l.split("(")[0].strip() for _, _, l in groups]  # clean label

bp = axes[1].boxplot(
    box_data,
    patch_artist=True,
    medianprops=dict(color="white", linewidth=2.5),
    whiskerprops=dict(linewidth=1.5),
    capprops=dict(linewidth=1.5),
    flierprops=dict(marker="o", markersize=2, alpha=0.3),
)

for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

# Jittered points
for i, (key, data, _) in enumerate(groups, start=1):
    x_jitter = np.random.normal(i, 0.06, size=len(data))
    axes[1].scatter(x_jitter, data, color=PALETTE[key], alpha=0.15, s=5, zorder=2)

axes[1].axhline(
    prevalence_lo,
    color="black",
    linestyle="--",
    linewidth=1.2,
    alpha=0.7,
    label=f"Prevalence reference ({prevalence_lo:.2f})",
)
axes[1].axhline(
    optimal_threshold_lo,
    color="red",
    linestyle="-",
    linewidth=1.2,
    alpha=0.7,
    label=f"Optimal threshold ({optimal_threshold_lo:.2f})",
)
axes[1].set_title("Boxplot — Log Odds of Predicted Probability", fontsize=11)
axes[1].set_xticks(range(1, 5))
axes[1].set_xticklabels(box_labels, fontsize=8, rotation=15)
axes[1].set_ylabel("Log Odds")
axes[1].set_ylim(-12, 2)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(
    "data/analysis/death/hcc_log_odds_distributions.png", dpi=150, bbox_inches="tight"
)
plt.show()

# %%
# What happens to FP patients with HCC=0 | Death=1

# Retrieve the False Positive patients that died
df_FP = df.filter(
    (pl.col("pred_hcc1") == 1) & (pl.col("outcome") == 0) & (pl.col("death") == "Yes")
)
patients_FP = df_FP.select("person_id").unique().get_column("person_id").to_list()
print(f"{len(patients_FP)} unique FP patients that died in test split")

# Death table does not provide cause of death.
# Let's try mix it with Condition_Occurrence to see

tmp = (
    death.filter(pl.col("person_id").is_in(patients_FP))
    .join(cond, on="person_id", how="left")
    .with_columns(
        (pl.col("death_date") - pl.col("condition_start_date"))
        .dt.total_days()
        .alias("time_to_death")
    )
    .filter(pl.col("time_to_death") <= 7)
    .group_by("condition_source_value", "condition_source_concept_name")
    .agg(
        pl.col("condition_source_concept_name").count().alias("count"),
        pl.col("condition_source_concept_name").count().alias("count"),
    )
    .sort("count", descending=True)
)
tmp

# %%
# Cause of death of FP
hosp = pl.read_csv(
    "data/raw_bps/Hepatocarcinoma Hospitalizaciones_v2.txt", separator="|"
)
FP_deaths = (
    death.filter(pl.col("person_id").is_in(patients_FP))
    .join(person.select("person_id", "person_source_value"), on="person_id", how="left")
    .join(hosp, left_on="person_source_value", right_on="COD_NUHSA_ENC", how="left")
    .filter(pl.col("COD_TIPO_ALTA") == 5)
    .group_by("COD_CIE", "DESC_CIE_NORMALIZADO")
    .agg(
        pl.col("DESC_CIE_NORMALIZADO").count().alias("count"),
        # pl.col("person_id").n_unique().alias("unique_patients"),
    )
    .sort("count", descending=True)
)

print(f"{len(patients_FP)} unique FP patients that died in test split")
FP_deaths

# %%
# Cause of death of TP
patients_TP = (
    df.filter(
        (pl.col("pred_hcc1") == 1)
        & (pl.col("outcome") == 1)
        & (pl.col("death") == "Yes")
    )
    .select("person_id")
    .unique()
    .get_column("person_id")
    .to_list()
)
print(f"{len(patients_TP)} unique TP patients that died in test split")

TP_deaths = (
    death.filter(pl.col("person_id").is_in(patients_TP))
    .join(person.select("person_id", "person_source_value"), on="person_id", how="left")
    .join(hosp, left_on="person_source_value", right_on="COD_NUHSA_ENC", how="left")
    .filter(pl.col("COD_TIPO_ALTA") == 5)
    .group_by("COD_CIE", "DESC_CIE_NORMALIZADO")
    .agg(
        pl.col("person_id").n_unique().alias("unique_patients"),
    )
    .with_columns((pl.col("unique_patients") / total_patients).alias("proportion"))
    .sort("proportion", descending=True)
)
TP_deaths
# %%
