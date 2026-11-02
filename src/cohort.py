"""
The study cohort: one row per patient with the dates that decide, at any date
t, whether the patient may be predicted at t (eligible_at). The training set
(src/set_population.py, at each index date's prediction date: the index date
minus the set_history horizon) and every landmark of the comparison with the
scores (src/run_score_comparison.py, src/train_final.py) are selected through
it, so both derive from one definition and none uses information from after t.

A patient of the cleaned data (src/initial_clean.py) is eligible at t if:
- t is on or after cohort entry: the later of the end of the monitoring window
  after the first cirrhosis record (initial_clean removed HCC within it) and
  the study start, the first date whose history window lies in the records;
- alive, free of HCC and not transplanted at t, and t before the end date;
- with no cancer (clean_population's codes, HCC aside) and no TIPS before t.
Patients under 18 at the cirrhosis record, or with a complication of a liver
transplant but no transplant date (it cannot be placed in time), are out.
Follow-up runs to the first of HCC, death or transplant, or the end date.
"""

import pandas as pd
import polars as pl

from src.scores.dataprep import retrieve_shunt_patients, retrieve_transp_dates
from src.utils.icd import cirrhosis_dates, translate_icd9

# A previous cancer ends eligibility: malignant, in situ and uncertain-behaviour
# neoplasms (3-character ICD-10-CM; the HCC record itself is the outcome)
CANCER_CODES = (
    [f"C{n:02d}" for n in range(0, 98)]
    + [f"D{n:02d}" for n in range(0, 10)]
    + [f"D{n:02d}" for n in range(37, 49)]
)
TRANSPLANT_COMPLICATION = "T86.4"
DATE = pl.Datetime("us")


def study_start(params):
    """The first prediction date: outcome_start_date (the first index date)
    minus the set_history horizon, so the history window before it lies in the
    records, as it does in training."""
    population = params["set_population_params"]
    window = params["set_history_params"]
    first_index = population.get("outcome_start_date", population["start_date"])
    start = pd.Timestamp(first_index) - pd.Timedelta(days=window["horizon"])
    if start - pd.Timedelta(days=window["history"]) < pd.Timestamp(
        population["start_date"]
    ):
        raise ValueError("the history window at the study start precedes the records")
    return start


def entry_lag_days(params):
    """Days after the first cirrhosis record before cohort entry: initial_clean
    removes a patient whose HCC came within patients_monitored_less_than."""
    return params["initial_clean_params"].get("patients_monitored_less_than") or 0


def cohort_table(clean_dir, params):
    """The cohort's dates per patient (see the module docstring), from the tables
    in clean_dir: cirrhosis_date, entry_date, hcc_date, death_date,
    transplant_date, cancer_date, tips_date, and the follow-up end_date with its
    event (1 HCC, 2 death or transplant, 0 censored; also as outcome)."""
    end = pd.Timestamp(params["set_population_params"]["end_date"])
    target = params["outcome_generation_params"]["positive_outcome_params"]
    concept = pl.read_parquet(clean_dir / "CONCEPT.parquet")
    cond_raw = pl.read_parquet(clean_dir / "CONDITION_OCCURRENCE.parquet")
    # translate_icd9 drops unmappable ICD-9 rows: the outcome, coded by its
    # standard concept, is read from the untranslated table
    cond = translate_icd9(cond_raw, concept)
    proc = {"proc_raw": pl.read_parquet(clean_dir / "PROCEDURE_OCCURRENCE.parquet")}
    is_outcome = pl.col(target["target_column"]).is_in(target["target_concept_ids"])

    def first(df, date_col, name):
        return df.group_by("person_id").agg(
            pl.col(date_col).min().cast(DATE).alias(name)
        )

    def by_end(name):
        # Events after the end date are outside the study: censored there
        return pl.when(pl.col(name) <= end).then(pl.col(name)).alias(name)

    transplant = retrieve_transp_dates(proc)
    complication = cond.filter(
        pl.col("condition_source_value").str.starts_with(TRANSPLANT_COMPLICATION)
    ).select("person_id")
    cohort = (
        pl.read_parquet(clean_dir / "PERSON.parquet")
        .select("person_id", pl.col("birth_datetime").cast(DATE))
        .join(
            cirrhosis_dates(cond_raw, concept).with_columns(
                pl.col("cirrhosis_date").cast(DATE)
            ),
            on="person_id",
        )
        .join(
            first(cond_raw.filter(is_outcome), "condition_start_date", "hcc_date"),
            on="person_id",
            how="left",
        )
        .join(
            first(
                pl.read_parquet(clean_dir / "DEATH.parquet"), "death_date", "death_date"
            ),
            on="person_id",
            how="left",
        )
        .join(
            first(transplant, "transplant_date", "transplant_date"),
            on="person_id",
            how="left",
        )
        .join(
            first(retrieve_shunt_patients(proc), "shunt_date", "tips_date"),
            on="person_id",
            how="left",
        )
        .join(
            first(
                cond.filter(
                    pl.col("condition_source_value").str.slice(0, 3).is_in(CANCER_CODES)
                    & ~is_outcome
                ),
                "condition_start_date",
                "cancer_date",
            ),
            on="person_id",
            how="left",
        )
        .with_columns(
            by_end("hcc_date"), by_end("death_date"), by_end("transplant_date")
        )
    )
    adult = (
        pl.col("cirrhosis_date") - pl.col("birth_datetime")
    ).dt.total_days() / 365.25 >= 18
    undated = pl.col("person_id").is_in(
        complication.join(transplant, on="person_id", how="anti")["person_id"].implode()
    )
    n = cohort.height
    cohort = cohort.filter(adult.fill_null(False) & ~undated)
    print(
        f" Cohort: {cohort.height} of {n} patients (under 18 at the cirrhosis record,"
        " or a transplant complication without a transplant date, out)",
        flush=True,
    )
    end_date = pl.min_horizontal(
        "hcc_date", "death_date", "transplant_date", pl.lit(end).cast(DATE)
    )
    return cohort.with_columns(
        entry_date=pl.max_horizontal(
            pl.col("cirrhosis_date") + pl.duration(days=entry_lag_days(params)),
            pl.lit(study_start(params)).cast(DATE),
        ),
        end_date=end_date,
        event=pl.when(pl.col("hcc_date") == end_date)
        .then(1)
        .when(
            (pl.col("death_date") == end_date) | (pl.col("transplant_date") == end_date)
        )
        .then(2)
        .otherwise(0),
    ).with_columns(outcome=pl.col("event"))


def eligible_at(t: pl.Expr) -> pl.Expr:
    """Whether a row of the cohort table may be predicted at date t: in the
    cohort, at risk, and with no cancer or TIPS before t."""
    t = t.cast(DATE)
    return (
        (t >= pl.col("entry_date"))
        & (t < pl.col("end_date"))
        & (pl.col("cancer_date").is_null() | (pl.col("cancer_date") >= t))
        & (pl.col("tips_date").is_null() | (pl.col("tips_date") >= t))
    )
