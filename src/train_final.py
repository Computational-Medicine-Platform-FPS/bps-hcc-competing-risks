"""
Train the final ternary EBM on the whole cohort and bundle it with the
recalibration that turns its probabilities into absolute risk of HCC.

Cross-validation leaves 100 models and none to deploy, so this fits one more on
every patient, with the same pipeline, parameters and class weights. Its raw
probabilities are not risks (class weights, outcome-anchored design). It ships
with a Fine-Gray recalibration fitted here, with the landmark helpers of
src/run_score_comparison.py, on the CV models' out-of-fold predictions at lab
visits, the model's intended use: per patient, the first date with a result of
any laboratory test the EBM uses in each window of visit_window_months over the
study period at which the patient is eligible in the study cohort
(src/cohort.py, the rule that selected the training set), training patient or
not, each predicted by a CV model that never saw them. The visits are stacked, several per
patient, and one recalibration is fitted on them all: the landmark supermodel
(van Houwelingen, Scand J Stat 2007) applied to the recalibration only, the
EBM itself unchanged. Its standard errors would treat a patient's visits as
independent, so none are reported; the CV folds hold all of a patient's
visits, so the cross-fitted assessment is by patient. Calibrating on
out-of-fold predictions and applying the mapping to the refitted model assumes
the refit keeps the CV models' scale; the stage prints the mean 12-month risk
at the visits from both, which should agree.

Risk of HCC by month t, for EBM probabilities (p_free, p_hcc, p_death) and y
years since the cirrhosis diagnosis (the calibration drifts with it):

    F(t) = 1 - (1 - F0(t)) ** exp(b1 * log(p_hcc / p_free)
                                  + b2 * log(p_death / p_free) + b3 * log(y))

Another health system should refit b1, b2, b3 and F0 in its own population, or at
least F0, which carries the local HCC incidence and competing mortality.

No pickle is written: a fitted interpret object keeps training summaries that
scoring does not need (bin counts and weights, feature bounds). The pipeline is
exported to plain JSON (src/export_ebm.py) and scored by deploy/hcc_ebm.py with
numpy alone, and the stage fails unless that scorer reproduces predict_proba on
every training patient.

Outputs in data/final_model/: hcc_ebm_model.json.gz (preprocessing, EBM terms,
recalibration and metadata), deployment.json (the same without the EBM terms,
small enough to read and to pull) and visits_*.csv: the recalibration fitted
in each CV repeat (recalibration_deploy) and refitted without each fold
(recalibration_folds, which src/run_score_comparison.py uses to score it
cross-fitted), with its cross-fitted Brier score, AUC, calibration, and
observed/expected by landmark year; visits/predictions.parquet holds the
out-of-fold predictions at the visits (per patient, stays on the remote).
"""

import argparse
import gzip
import importlib.util
import json
import os
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import make_scorer, matthews_corrcoef

from src.cohort import eligible_at, entry_lag_days, study_start
from src.export_ebm import export_pipeline
from src.models.models import models
from src.run_score_comparison import (
    T_MONTHS,
    cif_by_group,
    fit_recalibration,
    landmark_features,
    over_repeats,
    predict_out_of_fold,
    recalibrate_repeat,
    released_design,
    with_years_since_diagnosis,
)
from src.train import build_pipeline, combine_features, compute_sample_weights
from src.utils.files import read_params
from src.utils.tables import get_date_columns
from src.utils.TeeOutput import TeeOutput, print_params

# deploy/hcc_ebm.py is the standalone scorer that ships with the model, outside
# the src package on purpose; load it by path so the check uses that exact file.
_SCORER = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "hcc_ebm.py"
_spec = importlib.util.spec_from_file_location("hcc_ebm", _SCORER)
hcc_ebm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hcc_ebm)


def recalibration_from(fits: pd.DataFrame) -> dict:
    """Median over CV repeats of the whole-cohort Fine-Gray fit, with its range."""
    base_cols = [c for c in fits.columns if c.startswith("baseline_cif_")]
    return {
        "coef_log_hcc_vs_free": float(fits["coef_0"].median()),
        "coef_log_death_vs_free": float(fits["coef_1"].median()),
        "coef_log_years_since_diagnosis": float(fits["coef_2"].median()),
        "coef_range_over_repeats": {
            "log_hcc_vs_free": [
                float(fits["coef_0"].min()),
                float(fits["coef_0"].max()),
            ],
            "log_death_vs_free": [
                float(fits["coef_1"].min()),
                float(fits["coef_1"].max()),
            ],
            "log_years_since_diagnosis": [
                float(fits["coef_2"].min()),
                float(fits["coef_2"].max()),
            ],
        },
        "baseline_cif": {
            c.removeprefix("baseline_cif_").removesuffix("m"): float(fits[c].median())
            for c in base_cols
        },
        "n_repeats": len(fits),
        "all_converged": bool(fits["converged"].all()),
    }


def lab_visits(data, params):
    """Per patient, the dates with a result of any laboratory test the EBM uses,
    as its measurements featurizer reads them (value 0 or more)."""
    spec = next(
        f["measurements"]
        for f in params["featurize_params"]["apply_func"]
        if "measurements" in f
    )
    df = pl.read_parquet(data / f"clean/{spec['omop_measure']}.parquet")
    date_col, _ = get_date_columns(df)
    return (
        df.filter(
            pl.col(spec["col_analy_name"]).is_in(spec["included_concept_id"])
            & (pl.col(spec["col_analy_value"]) >= 0)
        )
        .select("person_id", index_date=pl.col(date_col))
        .unique()
    )


def visit_landmarks(visits, events, window_starts, window_months):
    """One landmark per patient and window: the first lab visit in it at which
    the patient is eligible in the cohort (src/cohort.py). Returns one frame per
    window."""
    lm = visits.with_columns(pl.col("index_date").cast(events.schema["end_date"])).join(
        events, on="person_id", how="inner"
    )
    lm = lm.filter(eligible_at(pl.col("index_date")))
    out = []
    for start in window_starts:
        end = start + pd.DateOffset(months=window_months)
        out.append(
            lm.filter((pl.col("index_date") >= start) & (pl.col("index_date") < end))
            .group_by("person_id")
            .agg(pl.all().sort_by("index_date").first())
            .with_columns(
                T_MONTHS, landmark_year=pl.col("index_date").dt.year().cast(pl.String)
            )
            .sort("person_id")  # group_by keeps no order
        )
    return out


def fold_recalibrations(d, cfg):
    """For one CV repeat, the released recalibration refitted without each fold's
    patients (all their visits): src/run_score_comparison.py scores the released
    mapping with them, so no patient is scored by a fit that saw them."""
    t, e = d["t_months"].to_numpy(), d["event"].to_numpy()
    X = released_design(d)
    horizons = np.asarray(cfg["horizons_months"], dtype=float)
    folds = d["fold"].to_numpy()
    return pd.DataFrame(
        [
            {
                "repeat": d["repeat"].iloc[0],
                "fold": k,
                **fit_recalibration(
                    X[folds != k], t[folds != k], e[folds != k], horizons
                ),
            }
            for k in np.unique(folds)
        ]
    )


def visits_repeat(d, cfg):
    """Recalibration at the stacked lab visits for one CV repeat: the whole-cohort
    fit to ship, its refits without each fold, and the cross-fitted assessment
    of both forms (recalibrate_repeat)."""
    folds = fold_recalibrations(d, cfg)
    out = recalibrate_repeat(d, None, cfg, released={"folds": folds})
    out["recalibration_folds"] = folds
    horizons = np.asarray(cfg["horizons_months"], dtype=float)
    out["recalibration_deploy"] = pd.DataFrame(
        [
            fit_recalibration(
                released_design(d),
                d["t_months"].to_numpy(),
                d["event"].to_numpy(),
                horizons,
            )
        ]
    )
    return out


def main(params_file: str = "./params.yaml"):
    params = read_params(params_file)
    gen_params = params["general_params"]
    train_params = params["train_params"]
    cfg = params["score_comparison_params"]

    data = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    save_dir = data / "final_model/"
    os.makedirs(save_dir, exist_ok=True)

    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    print("Params used:", flush=True)
    for pname, pvalue in train_params.items():
        print_params(pname, pvalue)

    # The same X and y the cross-validation used, so nothing about the data
    # differs between the paper's models and this one.
    X = pd.read_parquet(data / "train/X.parquet")
    y = pd.read_parquet(data / "train/y.parquet").squeeze("columns")
    _, transformers = combine_features(data / "features/", train_params)
    print(f" Training on {len(X)} patients, {X.shape[1]} features", flush=True)
    print(f" Class counts: {y.value_counts().sort_index().to_dict()}", flush=True)

    # Only consulted when a model parameter names a scorer (not the EBM's case).
    scoring = {"matthews_score": make_scorer(matthews_corrcoef)}
    clf = build_pipeline(train_params, gen_params, models, scoring, transformers)
    fit_params = {}
    if train_params.get("train_with_class_weight", False):
        fit_params["classifier__sample_weight"] = compute_sample_weights(y)
    clf.fit(X, y, **fit_params)

    start_date = study_start(params)
    events = pl.read_parquet(data / "scores_raw/events.parquet")
    n_models = train_params["n_repeats"] * train_params["n_folds"]
    n_folds = train_params["n_folds"]

    # The recalibration to ship: fitted in each CV repeat on the out-of-fold
    # predictions at the stacked lab visits, and assessed there cross-fitted.
    window = cfg["visit_window_months"]
    window_starts = pd.date_range(
        start_date,
        params["set_population_params"]["end_date"],
        # From the study start itself, which need not be a month start
        freq=pd.DateOffset(months=window),
    )
    visit_lms = visit_landmarks(lab_visits(data, params), events, window_starts, window)
    print(
        f" Lab visits: one per patient in each {window}-month window from"
        f" {start_date.date()}, landmarks per window"
        f" {[v.height for v in visit_lms]}, {sum(v.height for v in visit_lms)} on"
        f" {pl.concat([v.select('person_id') for v in visit_lms]).n_unique()}"
        " patients",
        flush=True,
    )
    visits, visit_features = [], []
    for k, v in enumerate(visit_lms):
        if v.is_empty():
            continue
        # The features are only needed in memory: built in a temporary directory.
        with tempfile.TemporaryDirectory(dir=save_dir) as tmp:
            features = landmark_features(v, data, pathlib.Path(tmp), params)
        v = with_years_since_diagnosis(v)
        visit_features.append((features, v))
        visits.append(
            predict_out_of_fold(features, X, n_models, data / "train/", n_folds)
            .merge(
                v.select(
                    "person_id",
                    "t_months",
                    "event",
                    "years_since_diagnosis",
                    "landmark_year",
                ).to_pandas(),
                on="person_id",
                how="inner",
            )
            .assign(window=k)
        )
    visits = pd.concat(visits, ignore_index=True)
    # Per patient, so in a subdirectory, which sync.sh never pulls;
    # src/calibration_sensitivity.py refits the recalibration on it.
    (save_dir / "visits").mkdir(exist_ok=True)
    visits.to_parquet(save_dir / "visits/predictions.parquet")
    recal = over_repeats(visits, lambda d: visits_repeat(d, cfg), parallel=True)
    # Standard errors would treat a patient's visits as independent.
    for k in ("recalibration_deploy", "recalibration_folds"):
        recal[k] = recal[k].loc[:, ~recal[k].columns.str.startswith("se_")]
    for k, df in recal.items():
        df.to_csv(save_dir / f"visits_{k}.csv", index=False)
    print(" EBM at the lab visits (median over repeats):", flush=True)
    print(
        recal["brier"]
        .pivot_table(
            index="times", columns="model", values=["AUC", "IPA"], aggfunc="median"
        )
        .round(4)
        .to_string(),
        flush=True,
    )
    print(
        " Released recalibration, cross-fitted by patient (median over repeats):\n"
        + recal["released"]
        .groupby("horizon")[["expected", "observed", "oe", "slope"]]
        .median()
        .round(4)
        .to_string(),
        flush=True,
    )
    by_year = recal["calibration_subgroups"]
    print(
        " Observed/expected by landmark year (median over repeats):\n"
        + by_year.pivot_table(
            index="level",
            columns="horizon",
            values=["oe_recalibrated", "oe_released"],
            aggfunc="median",
        )
        .round(3)
        .to_string(),
        flush=True,
    )

    thresholds = pd.read_csv(data / "validate/optimal_thresholds.csv")
    recalibration = {
        "landmark": (
            "a lab visit (a result of any laboratory test the model uses) at "
            f"least {entry_lag_days(params)} days after the first cirrhosis record, "
            f"on or after {start_date.date()}, with no cancer, TIPS or liver "
            "transplant before it: fitted on the first such visit per patient in "
            f"each {window}-month window to "
            f"{params['set_population_params']['end_date']}, stacked"
        ),
        **recalibration_from(recal["recalibration_deploy"]),
        # Before cohort entry: outside the model's use.
        "min_years_since_diagnosis": entry_lag_days(params) / 365.25,
    }
    bundle = {
        **export_pipeline(clf),
        "model_file": "hcc_ebm_model.json.gz",
        "scorer": "deploy/hcc_ebm.py (numpy only)",
        "feature_window": {
            "history_days": params["set_history_params"]["history"],
            "horizon_days": cfg["landmark_horizon"],  # days before the prediction date
        },
        "trained_on": {
            "n_patients": len(X),
            "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
            "class_weights": bool(train_params.get("train_with_class_weight", False)),
        },
        "hcc_threshold_fpr_target": {
            "fpr_target": params["validate_params"]["fpr_target"],
            "median_over_cv": float(thresholds["optimal_threshold"].median()),
            "note": "a threshold on the raw probability, from the outcome-anchored "
            "validation splits; for absolute risk use the recalibration",
        },
        "recalibration": recalibration,
        "formula": "F(t) = 1 - (1 - F0(t)) ** exp(b1 * log(p_hcc / p_free) "
        "+ b2 * log(p_death / p_free) + b3 * log(years since cirrhosis diagnosis)); "
        "F0 = baseline_cif[t], b1 = coef_log_hcc_vs_free, "
        "b2 = coef_log_death_vs_free, b3 = coef_log_years_since_diagnosis",
        "transport": "refit b1, b2, b3 and F0 (at least F0) in the target population",
    }
    model_path = save_dir / "hcc_ebm_model.json.gz"
    # mtime=0: gzip.open stamps the time of writing in the header, so the same
    # model gave a different file in every run
    model_path.write_bytes(gzip.compress(json.dumps(bundle).encode("utf-8"), mtime=0))
    (save_dir / "deployment.json").write_text(
        json.dumps({k: v for k, v in bundle.items() if k != "terms"}, indent=2)
    )

    # The export must score exactly as the fitted pipeline, on every patient.
    model = hcc_ebm.load(model_path)
    proba_json = hcc_ebm.predict_proba(model, {c: X[c].to_numpy() for c in X.columns})
    proba = clf.predict_proba(X)
    max_diff = float(np.abs(proba_json - proba).max())
    print(
        f" JSON export vs pipeline, max |diff| in probability: {max_diff:.2e}",
        flush=True,
    )
    if max_diff > 1e-9:
        raise RuntimeError(
            f"JSON export does not reproduce the pipeline ({max_diff:.2e})"
        )
    print(f" {model_path.name}: {model_path.stat().st_size / 1e6:.1f} MB", flush=True)

    # The scale check: at the lab visits, the final model's mean 12-month risk
    # against that of the out-of-fold predictions the recalibration was fitted
    # on, and the observed incidence over the stacked visits. The final model
    # was trained on these patients (at other dates), so a plausibility check
    # only.
    if "12" in recalibration["baseline_cif"]:
        final = np.concatenate(
            [
                hcc_ebm.hcc_risk(
                    model,
                    hcc_ebm.predict_proba(
                        model, {c: f[c].to_numpy() for c in f.columns}
                    ),
                    12,
                    v.to_pandas()
                    .set_index("person_id")["years_since_diagnosis"]
                    .loc[f.index],
                )
                for f, v in visit_features
            ]
        )
        oof = visits[["p_free", "p_hcc", "p_death"]].to_numpy()
        stacked = pl.concat([v.select("t_months", "event") for _, v in visit_features])
        observed = cif_by_group(
            stacked["t_months"].to_numpy(),
            stacked["event"].to_numpy(),
            np.zeros(stacked.height),
            [12.0],
        )[0][0][0]
        print(
            " Mean 12-month HCC risk at the lab visits: final model "
            f"{final.mean():.4f}, out-of-fold "
            f"{hcc_ebm.hcc_risk(model, oof, 12, visits['years_since_diagnosis']).mean():.4f}"
            f", observed {observed:.4f}",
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
