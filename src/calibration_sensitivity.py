"""
Two checks of the released recalibration (src/train_final.py), scored
cross-fitted by patient as in src/run_score_comparison.py, so no patient is
scored by a fit that saw them:

- Sex. The released mapping has no sex term, and the score landmarks found it
  over-predicting in women. At the stacked lab visits it was fitted on, it is
  refitted without each CV fold with a female indicator added, and the two
  forms are compared by observed/expected overall and by sex. The female
  coefficient of each refit is reported (its exponential is a subdistribution
  hazard ratio; no standard error, as a patient's visits are not independent).
- Time zeros that are not lab visits. It was fitted at lab visits; here it is
  applied on each anniversary of the study start to every patient eligible on
  that date (src/cohort.py), visit or not, with features over the history
  window ending there. Reported: Brier, AUC and calibration as at the visits,
  the released mapping's observed/expected and calibration slope, and
  observed/expected by whether a lab visit fell in the previous
  visit_window_months (recent_lab), landmark year, sex, age, etiology and
  cirrhosis.

Outputs in data/calibration_sensitivity/: sex_*.csv and calendar_*.csv; the
calendar landmarks' predictions (per patient) in calendar/, never pulled.
"""

import argparse
import os
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd
import polars as pl

from src.cohort import eligible_at, study_start
from src.run_score_comparison import (
    T_MONTHS,
    fit_recalibration,
    landmark_features,
    observed_expected,
    over_repeats,
    predict_out_of_fold,
    recalibrate_repeat,
    released_design,
    released_predictor,
    subgroups_at_landmark,
    with_years_since_diagnosis,
)
from src.train_final import lab_visits
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput


def risk_from_fit(fit, X, horizons):
    """F(t|x) = 1 - (1 - F0(t)) ** exp(x . beta) for a fit_recalibration result."""
    beta = np.array([fit[f"coef_{i}"] for i in range(X.shape[1])])
    f0 = np.array([fit[f"baseline_cif_{int(h)}m"] for h in horizons])
    return 1 - (1 - f0) ** np.exp(X @ beta)[:, None]


def sex_repeat(d, released, cfg):
    """For one CV repeat at the lab visits: the released recalibration and the
    same refitted with a female indicator, both cross-fitted by fold, with
    observed/expected overall and by sex."""
    t, e = d["t_months"].to_numpy(), d["event"].to_numpy()
    horizons = np.asarray(cfg["horizons_months"], dtype=float)
    X = released_design(d)
    X_sex = np.column_stack([X, (d["sex"] == "Female").to_numpy(float)])
    folds = d["fold"].to_numpy()
    with_sex = np.full((len(d), len(horizons)), np.nan)
    fits = []
    for k in np.unique(folds):
        train, test = folds != k, folds == k
        fit = fit_recalibration(X_sex[train], t[train], e[train], horizons)
        fits.append({"repeat": d["repeat"].iloc[0], "fold": k, **fit})
        with_sex[test] = risk_from_fit(fit, X_sex[test], horizons)
    lp, f0 = released_predictor(d, X, released, horizons)
    expected = {"released": 1 - (1 - f0) ** np.exp(lp)[:, None], "with_sex": with_sex}
    oe = pd.concat(
        [
            observed_expected(t, e, np.full(len(d), "All"), horizons, expected),
            observed_expected(t, e, d["sex"].to_numpy(), horizons, expected),
        ],
        ignore_index=True,
    )
    coef = pd.DataFrame(fits).loc[:, lambda f: ~f.columns.str.startswith("se_")]
    return {"oe": oe, "coef": coef}


def calendar_landmarks(events, visits, dates, window_months):
    """One landmark per patient eligible on each date, with recent_lab: whether
    a lab visit fell in the window_months up to it."""
    dtype = events.schema["end_date"]
    visits = visits.select("person_id", visit_date=pl.col("index_date").cast(dtype))
    out = []
    for date in dates:
        lm = (
            events.filter(eligible_at(pl.lit(date)))
            .with_columns(index_date=pl.lit(date).cast(dtype))
            .with_columns(T_MONTHS)
        )
        recent = (
            visits.join(lm.select("person_id", "index_date"), on="person_id")
            .filter(
                (pl.col("visit_date") <= pl.col("index_date"))
                & (
                    pl.col("visit_date")
                    > pl.col("index_date").dt.offset_by(f"-{window_months}mo")
                )
            )["person_id"]
            .unique()
        )
        out.append(
            lm.with_columns(
                recent_lab=pl.when(pl.col("person_id").is_in(recent.implode()))
                .then(pl.lit(f"Lab visit in the previous {window_months} months"))
                .otherwise(
                    pl.lit(f"No lab visit in the previous {window_months} months")
                )
            )
        )
    return out


def main(params_file: str = "./params.yaml"):
    params = read_params(params_file)
    train_params = params["train_params"]
    cfg = params["score_comparison_params"]
    data = pathlib.Path(os.path.abspath(params["general_params"]["repo_data_folder"]))
    out_dir = data / "calibration_sensitivity/"
    os.makedirs(out_dir / "calendar", exist_ok=True)

    original_stdout = sys.stdout
    tee = TeeOutput(out_dir / "output.log")
    sys.stdout = tee

    released = {
        "folds": pd.read_csv(data / "final_model/visits_recalibration_folds.csv")
    }
    sex = (
        pl.read_parquet(data / "clean/PERSON.parquet")
        .select(
            "person_id",
            sex=pl.col("gender_concept_id").replace_strict(
                {8507: "Male", 8532: "Female"},
                default="Unknown",
                return_dtype=pl.String,
            ),
        )
        .to_pandas()
    )

    # -- Sex, at the lab visits --
    visits = pd.read_parquet(data / "final_model/visits/predictions.parquet").merge(
        sex, on="person_id", how="left"
    )
    res = over_repeats(visits, lambda d: sex_repeat(d, released, cfg), parallel=True)
    for k, df in res.items():
        df.to_csv(out_dir / f"sex_{k}.csv", index=False)
    print(
        " Lab visits, observed/expected (median over repeats):\n"
        + res["oe"]
        .pivot_table(
            index="level",
            columns="horizon",
            values=["oe_released", "oe_with_sex"],
            aggfunc="median",
        )
        .round(3)
        .to_string(),
        flush=True,
    )
    shr = np.exp(res["coef"]["coef_3"])
    print(
        f" Female sHR in the refits: median {shr.median():.3f}"
        f" (range {shr.min():.3f}-{shr.max():.3f})",
        flush=True,
    )

    # -- Calendar time zeros --
    start = study_start(params)
    end = params["set_population_params"]["end_date"]
    dates = pd.date_range(start, end, freq=pd.DateOffset(years=1))
    events = pl.read_parquet(data / "scores_raw/events.parquet")
    window = cfg["visit_window_months"]
    lms = calendar_landmarks(events, lab_visits(data, params), dates, window)
    print(
        f" Calendar landmarks {[str(d.date()) for d in dates]}: patients"
        f" {[lm.height for lm in lms]}",
        flush=True,
    )
    X_train = pd.read_parquet(data / "train/X.parquet")
    n_models = train_params["n_repeats"] * train_params["n_folds"]
    stacked = []
    for lm in lms:
        if lm.is_empty():
            continue
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            features = landmark_features(lm, data, pathlib.Path(tmp), params)
        lm = with_years_since_diagnosis(lm).join(
            subgroups_at_landmark(lm, data, start), on="person_id"
        )
        stacked.append(
            predict_out_of_fold(
                features, X_train, n_models, data / "train/", train_params["n_folds"]
            ).merge(
                lm.select(
                    "person_id",
                    "index_date",
                    "t_months",
                    "event",
                    "years_since_diagnosis",
                    "recent_lab",
                    "sex",
                    "age",
                    "etiology",
                    "cirrhosis",
                    "landmark_year",
                ).to_pandas(),
                on="person_id",
                how="inner",
            )
        )
    stacked = pd.concat(stacked, ignore_index=True)
    stacked.to_parquet(out_dir / "calendar/predictions.parquet")
    res = over_repeats(
        stacked,
        lambda d: recalibrate_repeat(d, None, cfg, released=released),
        parallel=True,
    )
    for k, df in res.items():
        df.to_csv(out_dir / f"calendar_{k}.csv", index=False)
    print(
        " Calendar landmarks, released recalibration (median over repeats):\n"
        + res["released"]
        .groupby("horizon")[["expected", "observed", "oe", "slope"]]
        .median()
        .round(4)
        .to_string(),
        flush=True,
    )
    print(
        " Observed/expected by subgroup (median over repeats):\n"
        + res["calibration_subgroups"]
        .pivot_table(
            index=["subgroup", "level"],
            columns="horizon",
            values="oe_released",
            aggfunc="median",
        )
        .round(3)
        .to_string(),
        flush=True,
    )
    print("Done!", flush=True)
    sys.stdout = original_stdout
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--parameters_file", type=str, default="./params.yaml")
    args = parser.parse_args()
    main(args.parameters_file)
