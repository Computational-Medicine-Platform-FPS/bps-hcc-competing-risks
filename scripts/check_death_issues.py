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

rev = "roman-zips"
rev = "astir-vega"  # Removing all deaths in train
stage = "population_clean"

# Load cv_results
with dvc.api.open("data/train/cv_results.pkl", rev=rev, mode="rb") as f:
    cv_results = joblib.load(f)

# Load features
with dvc.api.open("data/train/X.parquet", rev=rev, mode="rb") as f:
    X = pl.from_pandas(pd.read_parquet(f).reset_index())
with dvc.api.open("data/train/X_original.parquet", rev=rev, mode="rb") as f:
    X_original = pl.from_pandas(pd.read_parquet(f).reset_index())

# Load outcome to classify by case vs control
with dvc.api.open(f"data/{stage}/outcome.parquet", rev=rev, mode="rb") as f:
    outcome = pl.read_parquet(f)

# Load death to classify by death vs no-death
with dvc.api.open(f"data/{stage}/DEATH.parquet", rev=rev, mode="rb") as f:
    death = pl.read_parquet(f)
death = death.select("person_id", "death_date")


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
estimator = cv_results["estimator"][idx_split][-1]
# Optimal threshold line (from cv_results, in probability → log odds)
optimal_threshold_p = cv_results["optimal_threshold"][idx_split]

# Get the list of patients and their data
train_patients = cv_results["indices"]["train"][idx_split]
calib_patients = cv_results["indices"]["calib"][idx_split]
test_patients = cv_results["indices"]["test"][idx_split]

X_train = pl.DataFrame(X[train_patients])
X_calib = pl.DataFrame(X[calib_patients])
X_test = pl.DataFrame(X[test_patients])

# Get all patients that are not in train or calib
patients_used_in_train_calib = list(set(train_patients).union(set(calib_patients)))
patients_used_in_train_calib_test = list(
    set(train_patients).union(set(calib_patients)).union(set(test_patients))
)

# %%
# Check presence of death in train and calib
df_full.join(X, on="person_id", how="right").filter(
    pl.col("person_id").is_in(patients_used_in_train_calib_test)
).group_by("death", "outcome").len()

# %%
# Check predictions on test set
pl.DataFrame(
    estimator.predict_proba(X_test.drop("person_id")),
    schema=["prob_hcc0", "prob_hcc1"],
).with_columns(
    (pl.col("prob_hcc1") >= optimal_threshold_p).alias("pred_hcc1")
).group_by(
    "pred_hcc1"
).len()


# %%
# Now compute probabilities for all patients that are not in train or calib,
# which includes test and all the rest of the population who actually died
X_to_test = pl.DataFrame(X_original).filter(
    ~pl.col("person_id").is_in(patients_used_in_train_calib)
)

df_full.join(X_to_test, on="person_id", how="right").group_by("death", "outcome").len()

# %%
# Get the estimator and their probabilities
proba = pl.DataFrame(
    estimator.predict_proba(X_to_test.drop("person_id")),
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

axes[0].set_title("KDE — Log Odds of Predicted Probability", fontsize=11)
axes[0].set_xlabel("Log Odds")
axes[0].set_ylabel("Density")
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
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(
    "data/analysis/death/hcc_log_odds_distributions.png", dpi=150, bbox_inches="tight"
)
plt.show()
