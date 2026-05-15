"""
Disease Epidemiology Calculator
================================
Computes annual prevalence and incidence for a specific condition
from a Polars DataFrame with repeated diagnosis events per patient.

Expected DataFrame columns (rename as needed in CONFIG):
    - patient_id     : unique patient identifier
    - condition      : diagnosis/condition code or name
    - diagnosis_date : date of diagnosis event
    - birth_date     : date of birth (for age stratification)
    - sex            : patient sex/gender
    - death_date     : date of death (nullable)
"""

# %%
# IMPORTS
import os
from datetime import date

import dvc.api
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import polars as pl
from dotenv import find_dotenv
from matplotlib.backends.backend_pdf import PdfPages

from src.scores.dataprep import fix_measurements
from src.scores.score_computation import calculate_apri_score
from src.utils.tables import add_concept_name_column

# Switch to workspace, just in case
os.chdir(os.path.dirname(os.path.abspath(find_dotenv())))


# %%
# LOAD AND PREPARE DATA
def load_and_prepare_data(rev, stage):

    # -- Load data ----------------------------------------------------
    # CONCEPT
    with dvc.api.open(f"data/{stage}/CONCEPT.parquet", rev=rev, mode="rb") as f:
        concept = pl.read_parquet(f)

    # PERSON
    with dvc.api.open(f"data/{stage}/PERSON.parquet", rev=rev, mode="rb") as f:
        person_raw = pl.read_parquet(f)
        # Add gender concept_name
    person = add_concept_name_column(person_raw, "gender_concept_id", concept, "polars")
    person = person.select("person_id", "gender_concept_name", "birth_datetime").rename(
        {"birth_datetime": "birth_date"}
    )

    # DEATH
    with dvc.api.open(f"data/{stage}/DEATH.parquet", rev=rev, mode="rb") as f:
        death = pl.read_parquet(f)
    death = death.select("person_id", "death_date")

    # OBSERVATION_PERIOD
    with dvc.api.open(
        f"data/{stage}/OBSERVATION_PERIOD.parquet", rev=rev, mode="rb"
    ) as f:
        observation_period = pl.read_parquet(f)

    # outcome
    with dvc.api.open(f"data/{stage}/outcome.parquet", rev=rev, mode="rb") as f:
        outcome = pl.read_parquet(f)

    # MEASUREMENT
    with dvc.api.open(f"data/{stage}/MEASUREMENT.parquet", rev=rev, mode="rb") as f:
        measurement_raw = pl.read_parquet(f)
    # Fix units of some measurements
    measurement = fix_measurements(measurement_raw)
    # Add measurement_concept_name column
    measurement = add_concept_name_column(
        measurement, "measurement_concept_id", concept, "polars"
    )
    # Compute short name
    measurement = measurement.with_columns(
        pl.col("measurement_concept_name")
        .str.split_exact(by="[", n=1)  # Split once into two parts
        .struct.field("field_0")  # Select the first part (before "[")
        .str.strip_chars()
        .alias("measurement_concept_shortname")
        .str.replace("Alpha-1-fetoprotein.tumor marker", "Alpha-1-fetoprotein")
    )
    measurement = measurement.select(
        "person_id",
        "measurement_date",
        "measurement_concept_shortname",
        "value_as_number",
    )
    # -- Compute APRI
    # First we have to pivot the data
    measurement = measurement.pivot(
        on="measurement_concept_shortname",
        values="value_as_number",
        index=[
            "person_id",
            "measurement_date",
        ],
        aggregate_function="mean",
    ).sort(["person_id", "measurement_date"])
    # Compute APRI
    apri_score = (
        calculate_apri_score(measurement)
        .select("person_id", "measurement_date", "APRI_score")
        .filter(pl.col("APRI_score").is_not_null())
        .group_by("person_id")
        .agg(
            # Max APRI score per person
            pl.col("APRI_score")
            .sort_by("APRI_score", descending=True)
            .first()
            .alias("max_APRI"),
            pl.col("measurement_date")
            .sort_by("APRI_score", descending=True)
            .first()
            .alias("max_APRI_date"),
            # First APRI score by earliest date
            pl.col("APRI_score")
            .sort_by("measurement_date")
            .first()
            .alias("first_APRI"),
            pl.col("measurement_date")
            .sort_by("measurement_date")
            .first()
            .alias("first_APRI_date"),
        )
        .drop_nulls()
    )

    # -- Prepare data -------------------------------------------------
    # Get observation periods
    # This will collapse observation periods, would be better to check
    # if every year is within any observation period of each patient.
    obs_periods = (
        observation_period.group_by("person_id")
        .agg(
            [
                pl.col("observation_period_start_date").min().alias("obs_start"),
                pl.col("observation_period_end_date").max().alias("obs_end"),
            ]
        )
        .with_columns(
            [
                pl.col("obs_start").cast(pl.Date),
                pl.col("obs_end").cast(pl.Date),
            ]
        )
    )

    # Join everything together
    df = (
        person.join(death, on="person_id", how="left")
        .join(outcome, on="person_id", how="left")
        .join(obs_periods, on="person_id", how="left")
        .join(apri_score, on="person_id", how="left")
        # Create a dx_date to identify hcc dx date
        .with_columns(
            pl.when(pl.col("outcome") == 1)
            .then(pl.col("index_date"))
            .otherwise(None)
            .alias("dx_date")
        )
    )

    return df


# %%
# PREVALENCE
# ─────────────────────────────────────────────
def compute_annual_prevalence(
    df: pl.DataFrame,
    cfg: dict,
) -> pl.DataFrame:
    """
    Period prevalence per year: patients with a diagnosis on or before
    Dec 31 of each year, among patients with an observation period
    overlapping that year.

    Parameters
    ----------
    df    : one row per patient with obs_start, obs_end, death_date
    cases : one row per case patient with first_dx_date

    Returns
    -------
    DataFrame with columns:
        year, cases, population, prevalence_pct
    """
    years = list(range(cfg["study_start_year"], cfg["study_end_year"] + 1))

    results = []
    for year in years:
        year_start = date(year, 1, 1)
        year_end = date(year, 12, 31)

        # Denominator: patients with an observation period overlapping this year
        # i.e. obs_start <= Dec 31 AND obs_end >= Jan 1
        # AND not dead before the year started
        denom = df.filter(
            (pl.col("obs_start") <= year_end)
            & (pl.col("obs_end") >= year_start)
            & (pl.col("death_date").is_null() | (pl.col("death_date") >= year_start))
        )

        # Numerator: among those, diagnosed on or before Dec 31
        numer = denom.filter(
            pl.col("dx_date").is_not_null() & (pl.col("dx_date") <= year_end)
        )

        n_denom = len(denom)
        n_numer = len(numer)

        results.append(
            {
                "year": year,
                "cases": n_numer,
                "population": n_denom,
                "prevalence_pct": (
                    round(n_numer / n_denom * 100, 2) if n_denom > 0 else None
                ),
            }
        )

    return pl.DataFrame(results)


# %%
# INCIDENCE
# ─────────────────────────────────────────────
def compute_annual_incidence(
    df: pl.DataFrame,
    cfg: dict,
) -> pl.DataFrame:
    """
    Annual incidence: new cases (first diagnosis) in each year,
    among patients at risk (no prior diagnosis) and observable that year.

    Parameters
    ----------
    df    : one row per patient with obs_start, obs_end, death_date

    Returns
    -------
    DataFrame with columns:
        year, new_cases, at_risk_population, incidence_per_1000
    """
    years = list(range(cfg["study_start_year"], cfg["study_end_year"] + 1))

    results = []
    for year in years:
        year_start = date(year, 1, 1)
        year_end = date(year, 12, 31)

        # At-risk denominator:
        #   - observable during this year (obs_start <= Dec 31 AND obs_end >= Jan 1)
        #   - not dead before the year started
        #   - NOT already diagnosed before Jan 1 of this year
        at_risk = df.filter(
            (pl.col("obs_start") <= year_end)
            & (pl.col("obs_end") >= year_start)
            & (pl.col("death_date").is_null() | (pl.col("death_date") >= year_start))
            & (
                pl.col("dx_date").is_null()
                | (pl.col("dx_date") >= year_start)  # not yet diagnosed
            )
        )

        # New cases: first diagnosis falls within this year
        new_cases = at_risk.filter(
            pl.col("dx_date").is_not_null()
            & (pl.col("dx_date") >= year_start)
            & (pl.col("dx_date") <= year_end)
        )

        n_at_risk = len(at_risk)
        n_new = len(new_cases)

        results.append(
            {
                "year": year,
                "new_cases": n_new,
                "at_risk_population": n_at_risk,
                "incidence_per_1000": (
                    round(n_new / n_at_risk * 1000, 2) if n_at_risk > 0 else None
                ),
            }
        )

    return pl.DataFrame(results)


# %%
# PLOTTING
# ─────────────────────────────────────────────
def plot_results(
    prev_df: pl.DataFrame,
    inc_df: pl.DataFrame,
    cfg: dict,
    helper_txt: str | None = None,
) -> plt.figure:

    # Unpack
    years_p = prev_df["year"].to_numpy()
    prev = prev_df["prevalence_pct"].to_numpy()
    prev_cases = prev_df["cases"].to_numpy()
    prev_pop = prev_df["population"].to_numpy()
    years_i = inc_df["year"].to_numpy()
    inc = inc_df["incidence_per_1000"].to_numpy()
    inc_cases = inc_df["new_cases"].to_numpy()
    inc_pop = inc_df["at_risk_population"].to_numpy()

    # Prepare plot
    if helper_txt:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax1 = axes[0, 0]
    ax1_counts = axes[1, 0]
    ax2 = axes[0, 1]
    ax2_counts = axes[1, 1]

    # Prevalence
    ax1.bar(years_p, prev, color="#4C72B0", alpha=0.85, zorder=3)
    ax1.plot(years_p, prev, "o-", color="#1a3a6e", lw=1.8, ms=5, zorder=4)
    ax1.set_title("Period Prevalence")
    ax1.set_ylabel("Prevalence (%)")
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    ax1.set_xticks(years_p)
    ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    for x, y in zip(years_p, prev):
        if y is not None:
            ax1.annotate(
                f"{y:.1f}%",
                (x, y),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=9,
            )
    # Prevalence counts
    ax1_counts.bar(
        years_p - 0.1,
        prev_cases,
        width=0.2,
        color="#325707",
        align="center",
        label="Cases",
    )
    ax1_counts.bar(
        years_p + 0.1,
        prev_pop,
        width=0.2,
        color="#a17b2a",
        align="center",
        label="Population",
    )
    ax1_counts.set_xlabel("Year")
    ax1_counts.legend()

    # Incidence
    ax2.bar(years_i, inc, color="#55A868", alpha=0.85, zorder=3)
    ax2.plot(years_i, inc, "o-", color="#1e5c33", lw=1.8, ms=5, zorder=4)
    ax2.set_title("Annual Incidence")
    ax2.set_ylabel("Incidence (per 1,000 at-risk)")
    ax2.set_xticks(years_i)
    ax2.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    for x, y in zip(years_i, inc):
        if y is not None:
            ax2.annotate(
                f"{y:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=9,
            )
    # Incidence counts
    ax2_counts.bar(
        years_i - 0.1,
        inc_cases,
        width=0.2,
        color="#325707",
        align="center",
        label="New cases",
    )
    ax2_counts.bar(
        years_i + 0.1,
        inc_pop,
        width=0.2,
        color="#a17b2a",
        align="center",
        label="At risk",
    )
    ax2_counts.set_ylabel("Counts")
    ax2_counts.set_xlabel("Year")
    ax2_counts.legend()

    if helper_txt:
        ax3 = axes[0, 2]
        ax3.text(
            -0.1,
            0.8,
            f"{helper_txt}",
            fontsize=14,
            horizontalalignment="left",
            verticalalignment="top",
            transform=ax3.transAxes,
        )

        ax3.axis("off")  # Hides ticks, labels, spines, and grid
        axes[1, 2].axis("off")

    plt.tight_layout()
    if cfg["out_plot"]:
        plt.savefig(cfg["out_plot"], dpi=150, bbox_inches="tight")
        print(f"  Plot saved → {cfg['out_plot']}")
    plt.show()

    return fig


# %%
if __name__ == "__main__":

    revs = [
        "lived-ages",  # Minimal run without any patient removal
        "yolky-goos",  # Minimal run without pregnant
        "taunt-seep",  # Minimal run without pregnant or no-date cirrhotic
        # "rummy-friz",  # without pregnant,no-date cirrhotic, hcc-without_cirrosis
        "hilly-envy",  # as as rummy-friz, but without cancer previos to hcc
        "unlet-gude",  # as as hilly-envy, but without transplant previous to hcc
        "pappy-pech",  # as as unlet-gude, but without less than 3 month monitoring
        "biped-crag",  # as as unlet-gude, but without less than 6 month monitoring
    ]

    # RUN
    with PdfPages("data/analysis/prevalence/epidemiology_plots.pdf") as pdf:
        for i, rev in enumerate(revs):
            # CONFIG
            # ─────────────────────────────────────────────
            CONFIG = {
                # Study window
                "study_start_year": 2019,
                "study_end_year": 2023,
                # Output CSV paths (set to None to skip saving)
                "out_prevalence_csv": f"data/analysis/prevalence/prevalence_results_{rev}.csv",
                "out_incidence_csv": f"data/analysis/prevalence/incidence_results_{rev}.csv",
                "out_plot": f"data/analysis/prevalence/epidemiology_plot_{i}-{rev}.png",
            }

            # MAIN
            # ─────────────────────────────────────────────
            df = load_and_prepare_data(rev, stage="population")
            prev_df = compute_annual_prevalence(df, CONFIG)
            inc_df = compute_annual_incidence(df, CONFIG)

            # print("── Annual Prevalence ──────────────────────────")
            # print(prev_df)

            # print("\n── Annual Incidence ────────────────────────────")
            # print(inc_df)

            # if CONFIG["out_prevalence_csv"]:
            #     prev_df.write_csv(CONFIG["out_prevalence_csv"])
            # if CONFIG["out_incidence_csv"]:
            #     inc_df.write_csv(CONFIG["out_incidence_csv"])

            if rev == "lived-ages":
                initial_patients = df["person_id"].unique().len()
                helper_txt = f"{initial_patients} initial patients"
            elif rev == "yolky-goos":
                pregnant = initial_patients - df["person_id"].unique().len()
                helper_txt = (
                    f"{initial_patients} patients:"
                    + f"\n- {pregnant} pregnant patients removed"
                    + f"\n\n{df['person_id'].unique().len()} final patients"
                )
            elif rev == "taunt-seep":
                non_cirrhosis = (
                    initial_patients - pregnant - df["person_id"].unique().len()
                )
                helper_txt = (
                    f"{initial_patients} patients:"
                    + f"\n- {pregnant} pregnant patients removed"
                    + f"\n- {non_cirrhosis} patients without cirrhosis date removed"
                    + f"\n\n{df['person_id'].unique().len()} final patients"
                )
            elif rev == "rummy-friz":
                unique_patients = df["person_id"].unique().len()
                helper_txt = f"{initial_patients} patients:\n- Pregnant patients removed\n- hcc without cirrosis removed"
            elif rev == "hilly-envy":
                cancer = (
                    initial_patients
                    - pregnant
                    - non_cirrhosis
                    - df["person_id"].unique().len()
                )
                helper_txt = (
                    f"{initial_patients} patients:"
                    + f"\n- {pregnant} pregnant patients removed"
                    + f"\n- {non_cirrhosis} patients without cirrhosis date removed"
                    + f"\n- {cancer} Patients with cancer before index_date removed"
                    + f"\n\n{df['person_id'].unique().len()} final patients"
                )
            elif rev == "unlet-gude":
                transplant = (
                    initial_patients
                    - pregnant
                    - non_cirrhosis
                    - cancer
                    - df["person_id"].unique().len()
                )
                helper_txt = (
                    f"{initial_patients} patients:"
                    + f"\n- {pregnant} pregnant patients removed"
                    + f"\n- {non_cirrhosis} patients without cirrhosis date removed"
                    + f"\n- {cancer} Patients with cancer before index_date removed"
                    + f"\n- {transplant} Patients with transplant before index_date removed"
                    + f"\n\n{df['person_id'].unique().len()} final patients"
                )
            elif rev == "pappy-pech":
                unique_patients = (
                    initial_patients
                    - pregnant
                    - non_cirrhosis
                    - cancer
                    - transplant
                    - df["person_id"].unique().len()
                )
                helper_txt = (
                    f"{initial_patients} patients:"
                    + f"\n- {pregnant} pregnant patients removed"
                    + f"\n- {non_cirrhosis} patients without cirrhosis date removed"
                    + f"\n- {cancer} Patients with cancer before index_date removed"
                    + f"\n- {transplant} Patients with transplant before index_date removed"
                    + f"\n- {unique_patients} Patients monitored less than 90 days removed"
                    + f"\n\n{df['person_id'].unique().len()} final patients"
                )
            elif rev == "biped-crag":
                unique_patients = (
                    initial_patients
                    - pregnant
                    - non_cirrhosis
                    - cancer
                    - transplant
                    - df["person_id"].unique().len()
                )
                helper_txt = (
                    f"{initial_patients} patients:"
                    + f"\n- {pregnant} pregnant patients removed"
                    + f"\n- {non_cirrhosis} patients without cirrhosis date removed"
                    + f"\n- {cancer} Patients with cancer before index_date removed"
                    + f"\n- {transplant} Patients with transplant before index_date removed"
                    + f"\n- {unique_patients} Patients monitored less than 180 days removed"
                    + f"\n\n{df['person_id'].unique().len()} final patients"
                )

            fig = plot_results(prev_df, inc_df, CONFIG, helper_txt)

            pdf.savefig(fig)


# %%
# Check the dx by code vs by APRI
from tableone import TableOne

rev = "lived-ages"
df = load_and_prepare_data(rev, stage="population")

df_2 = (
    df.with_columns(
        pl.when(pl.col("max_APRI") >= 1.5)
        .then(pl.lit("Yes"))
        .when(pl.col("max_APRI") < 1.5)
        .then(pl.lit("No"))
        .otherwise(pl.lit("Missing"))
        .alias("max_APRI >= 1.5"),
        pl.when(pl.col("first_APRI") >= 1.5)
        .then(pl.lit("Yes"))
        .when(pl.col("first_APRI") < 1.5)
        .then(pl.lit("No"))
        .otherwise(pl.lit("Missing"))
        .alias("first_APRI >= 1.5"),
    )
    .rename({"outcome": "hcc"})
    .with_columns(pl.col("hcc").replace_strict({0: "non-hcc", 1: "hcc"}))
)

# Select relevant columns and its type
columns = [
    "hcc",
    "first_APRI",
    "first_APRI >= 1.5",
    "max_APRI",
    "max_APRI >= 1.5",
]
categorical = [
    # "outcome",
    "first_APRI >= 1.5",
    "max_APRI >= 1.5",
]
continuous = [
    "first_APRI",
    "max_APRI",
]

table1 = TableOne(
    df_2.to_pandas(),
    columns=columns,
    categorical=categorical,
    continuous=continuous,
    dip_test=True,
    normal_test=True,
    tukey_test=True,
    # sort=True,
    # show_histograms=True,
    pval=True,
    groupby="hcc",
    # order = {"Albumin group":albumin_labels}
)
table1

# %%
