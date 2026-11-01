"""
Counts for the paper's flow of patients from the raw extract to the
analytical cohort and its outcomes, every count computed from the pipeline's
data and functions (not typed in):

- the raw extract (data/raw PERSON);
- initial_clean's exclusions, by its own functions, in its order and with its
  parameters, each counting the patients not already excluded (checked against
  data/clean);
- the cohort (src/cohort.py cohort_table: adults with a datable follow-up);
- the analytical cohort (data/population_clean/outcome.parquet): eligible at a
  prediction date in the study period, by outcome, deaths and liver
  transplants without HCC told apart by the event that ended the follow-up.

Writes the counts (Figure1_flow_counts.csv) to data/analysis/paper/; the
figure is drawn from them by scripts/Analysis/Plot_paper_design.py (panel b),
counts under 10 shown as "<10". On the remote:

    pixi run python scripts/Analysis/Plot_flow_diagram.py
"""

# %%
import os
import pathlib

import pandas as pd
import polars as pl
from dotenv import find_dotenv

from src import initial_clean
from src.cohort import cohort_table
from src.utils.files import read_params, read_raw_table

os.chdir(os.path.dirname(find_dotenv()))

OUTDIR = pathlib.Path("data/analysis/paper")


def initial_exclusions(clean_params):
    """initial_clean's exclusions, in its order: (reason, patients removed
    that no earlier step removed), and the patients of the raw extract."""
    steps = []
    if clean_params.get("remove_without_cirrhosis", False):
        steps.append(initial_clean.get_patients_without_cirrhosis())
    if clean_params.get("remove_hcc_without_cirrhosis", False):
        steps.append(initial_clean.get_patients_with_hcc_without_cirrhosis())
    if clean_params.get("remove_without_alpha1", False):
        steps.append(initial_clean.get_patients_without_alpha1_marker())
    if clean_params.get("patients_monitored_less_than", False):
        n_days = clean_params["patients_monitored_less_than"]
        steps.append(initial_clean.get_patients_monitored_less_than(n_days))
    if clean_params.get("remove_with_pregnancy", False):
        steps.append(initial_clean.get_patients_with_pregnancy())

    remaining = set(read_raw_table("PERSON", output_frame="polars")["person_id"])
    n_raw = len(remaining)
    removed = []
    for ids, _col, reason in steps:
        before = len(remaining)
        remaining -= set(ids)
        removed.append((reason, before - len(remaining)))
    return n_raw, removed, remaining


def main():
    params = read_params("./params.yaml")
    data = pathlib.Path(params["general_params"]["repo_data_folder"])
    outcome_start = pd.Timestamp(params["set_population_params"]["outcome_start_date"])

    # -- Raw extract to data/clean --
    n_raw, removed, remaining = initial_exclusions(
        params.get("initial_clean_params") or {}
    )
    clean = set(pl.read_parquet(data / "clean/PERSON.parquet")["person_id"])
    assert remaining == clean, "initial_clean's exclusions do not give data/clean"

    # -- data/clean to the cohort --
    cohort = cohort_table(data / "clean", params)
    n_cohort = cohort.height

    # -- The cohort to the analytical cohort --
    outcome = pl.read_parquet(data / "population_clean/outcome.parquet")
    n_final = outcome.height
    # An event (HCC, death, transplant) before the first index date
    early = cohort.filter(
        (pl.col("event") > 0)
        & (pl.col("end_date") < outcome_start)
        & ~pl.col("person_id").is_in(outcome["person_id"].implode())
    ).height
    not_eligible = n_cohort - n_final - early

    transplanted = cohort.filter(pl.col("transplant_date") == pl.col("end_date"))[
        "person_id"
    ]
    competing = outcome.filter(pl.col("outcome") == 2)
    n_transplant = competing.filter(
        pl.col("person_id").is_in(transplanted.implode())
    ).height
    n_hcc = outcome.filter(pl.col("outcome") == 1).height
    n_competing = competing.height
    n_free = outcome.filter(pl.col("outcome") == 0).height

    labels = {
        "no cirrhosis": "without a cirrhosis record (ICD-10-CM or ICD-9-CM)",
        "hcc without cirrhosis": "with HCC but no cirrhosis record",
        "no alpha-1-fetoprotein marker": "without an AFP measurement",
        "pregnancy-related condition": "with a pregnancy-related record",
    }

    def label(reason):
        if reason.startswith("less than"):
            return "with HCC within 6 months of the cirrhosis record"
        return labels.get(reason, reason)

    counts = pd.DataFrame(
        [("Raw extract", n_raw)]
        + [(f"Excluded: {label(r)}", n) for r, n in removed]
        + [
            (
                "Excluded: under 18 at the cirrhosis record, or undated transplant",
                len(clean) - n_cohort,
            ),
            ("Cohort with cirrhosis", n_cohort),
            ("Excluded: HCC, death or transplant before the study period", early),
            ("Excluded: not eligible at a prediction date", not_eligible),
            ("Analytical cohort", n_final),
            ("HCC", n_hcc),
            ("Death or transplant without HCC", n_competing),
            ("  death", n_competing - n_transplant),
            ("  liver transplant", n_transplant),
            ("Event-free", n_free),
        ],
        columns=["step", "patients"],
    )
    OUTDIR.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUTDIR / "Figure1_flow_counts.csv", index=False)
    print(counts.to_string(index=False))


# %%
if __name__ == "__main__":
    main()
