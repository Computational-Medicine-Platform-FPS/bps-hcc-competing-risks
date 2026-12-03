"""
Decision curves of the EBM against each score at the score's landmark, under
competing risks (Vickers and Elkin, Med Decis Making 2006): the net benefit of
flagging, for intensified surveillance, the patients whose risk of HCC by a
horizon reaches a threshold.

Reads the out-of-fold predictions src/run_score_comparison.py stores per score
(score_comparison/{score}/predictions.parquet): no model is retrained and no
feature rebuilt.

- Risk: the EBM and the score are each recalibrated to the cumulative incidence
  of HCC by a Fine-Gray model fitted on the other CV folds, as in
  recalibrate_repeat, so both are absolute risks with the same treatment. The
  released recalibration (src/train_final.py, cross-fitted by fold) is scored
  too, as ebm_released.
- Net benefit at threshold pt and horizon h, per patient:
  NB = TP - FP * pt / (1 - pt), with TP = q * CIF_flagged(h) the HCC by h
  among the flagged (Aalen-Johansen) and FP = q - TP, q the fraction flagged.
  A death or transplant before HCC is a false positive: that patient gains
  nothing from surveillance.
- treat_all flags every patient, surveillance for all as recommended in
  cirrhosis: NB = CIF_all(h) - (1 - CIF_all(h)) * pt / (1 - pt).
- avoided = (NB - NB_treat_all) / (pt / (1 - pt)): the net fraction of
  patients spared intensified surveillance, against flagging everyone, with no
  HCC missed.
- Who is flagged, per patient of the cohort: frac_flagged = q, hcc_flagged =
  q * CIF_flagged(h) and death_flagged = q * the flagged's cumulative incidence
  of death or transplant by h, so a marker that flags more patients who die
  first shows it.

Repeated after each washout of src/run_score_comparison.py, the recalibration
refitted on the washed-out cohort; the released recalibration without washout
only, as its baseline incidence runs from the visit.

Outputs in data/decision_curve/{score}_decision_curve.csv, one row per repeat,
washout, horizon, threshold and marker; no patient counts.
"""

import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from comprisk import FineGrayRegression

from src.run_score_comparison import (
    _design,
    cif_by_group,
    over_repeats,
    released_design,
    released_predictor,
)
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput

# Horizon of the printed summary, the one the paper leads with.
SUMMARY_HORIZON = 12.0


def recalibrated_risk(d, score, horizons, released):
    """Risk of HCC by each horizon (rows x horizons) per marker: the EBM and
    the score, each recalibrated by a Fine-Gray model fitted on the other CV
    folds, and the released recalibration unless `released` is None."""
    t, e = d["t_months"].to_numpy(), d["event"].to_numpy()
    folds = d["fold"].to_numpy()
    design = _design(d, score)
    risk = {k: np.full((len(d), len(horizons)), np.nan) for k in design}
    for k in np.unique(folds):
        train, test = folds != k, folds == k
        for name, X in design.items():
            fg = FineGrayRegression(max_iter=50).fit(
                X[train], time=t[train], event=e[train]
            )
            if not fg.converged_:
                print(f"  {name} recalibration did not converge in fold {k}")
            risk[name][test] = fg.predict_cumulative_incidence(X[test], times=horizons)
    if released is not None:
        # F(t|x) = 1 - (1 - F0(t)) ** exp(x . beta), with F0 at x = 0
        lp, f0 = released_predictor(d, released_design(d), released, horizons)
        risk["ebm_released"] = 1 - (1 - f0) ** np.exp(lp)[:, None]
    return risk


def flagged_outcomes(t, e, flag, h):
    """HCC and death or transplant by h among the patients in `flag`
    (Aalen-Johansen), per patient of the cohort."""
    q = flag.mean()
    if q == 0:
        return 0.0, 0.0
    hcc, death = cif_by_group(t[flag], e[flag], np.zeros(flag.sum()), np.array([h]))[0]
    return q * hcc[0], q * death[0]


def net_benefit(t, e, flag, h, odds):
    """Net benefit at horizon h of flagging the patients in `flag`: HCC by h
    among them minus the others flagged, weighted by the threshold odds, both
    per patient of the cohort."""
    return flagged_outcomes(t, e, flag, h)[0] * (1 + odds) - flag.mean() * odds


def decision_curve_repeat(d, score, cfg, thresholds, washout, released):
    """Net benefit of each marker and of treat_all at every horizon and
    threshold, for one CV repeat, after dropping patients whose follow-up ends
    within `washout` months and restarting the clock there (as in
    compare_repeat)."""
    d = d[d["t_months"] > washout].sort_values("person_id").copy()
    d["t_months"] -= washout
    t, e = d["t_months"].to_numpy(), d["event"].to_numpy()
    horizons = np.asarray(cfg["horizons_months"], dtype=float)
    risk = recalibrated_risk(d, score, horizons, released if washout == 0 else None)
    cif_all, death_all = cif_by_group(t, e, np.zeros(len(t)), horizons)[0]

    rows = []
    for j, h in enumerate(horizons):
        for pt in thresholds:
            odds = pt / (1 - pt)
            nb_all = cif_all[j] - (1 - cif_all[j]) * odds
            row = {"horizon": h, "threshold": pt}
            rows.append(
                {
                    **row,
                    "marker": "treat_all",
                    "frac_flagged": 1.0,
                    "hcc_flagged": cif_all[j],
                    "death_flagged": death_all[j],
                    "net_benefit": nb_all,
                    "avoided": 0.0,
                }
            )
            for name, r in risk.items():
                flag = r[:, j] >= pt
                hcc, death = flagged_outcomes(t, e, flag, h)
                # NB = TP - FP * odds, with FP = q - TP
                nb = hcc - (flag.mean() - hcc) * odds
                rows.append(
                    {
                        **row,
                        "marker": name,
                        "frac_flagged": flag.mean(),
                        "hcc_flagged": hcc,
                        "death_flagged": death,
                        "net_benefit": nb,
                        "avoided": (nb - nb_all) / odds,
                    }
                )
    return {"decision_curve": pd.DataFrame(rows)}


def main(params_file="./params.yaml"):
    params = read_params(params_file)
    cfg = params["score_comparison_params"]
    thresholds = params["decision_curve_params"]["thresholds"]
    data = pathlib.Path(os.path.abspath(params["general_params"]["repo_data_folder"]))
    out_dir = data / "decision_curve/"
    os.makedirs(out_dir, exist_ok=True)

    original_stdout = sys.stdout
    tee = TeeOutput(out_dir / "output.log")
    sys.stdout = tee
    print(f"Thresholds: {thresholds}", flush=True)

    # The released recalibration with its refits without each CV fold, so it is
    # scored on patients its fit never saw (as in src/run_score_comparison.py).
    released = {
        **json.loads((data / "final_model/deployment.json").read_text())[
            "recalibration"
        ],
        "folds": pd.read_csv(data / "final_model/visits_recalibration_folds.csv"),
    }

    for score in cfg["scores_to_compare"]:
        print(f"\n== {score} ==", flush=True)
        both = pd.read_parquet(
            data / "score_comparison" / score / "predictions.parquet"
        )
        out = pd.concat(
            [
                over_repeats(
                    both,
                    lambda d, w=w: decision_curve_repeat(
                        d, score, cfg, thresholds, w, released
                    ),
                    parallel=True,
                    washout=w,
                )["decision_curve"]
                for w in cfg["washout_months"]
            ],
            ignore_index=True,
        )
        out.to_csv(out_dir / f"{score}_decision_curve.csv", index=False)

        summary = (
            out[out["horizon"] == SUMMARY_HORIZON]
            .groupby(["washout", "threshold", "marker"])[
                ["net_benefit", "frac_flagged"]
            ]
            .median()
            .unstack("marker")
        )
        print(
            f" At {SUMMARY_HORIZON:g} months, median over repeats: net benefit per"
            " 1,000 patients, and fraction flagged",
            flush=True,
        )
        print((summary["net_benefit"] * 1000).round(1).to_string(), flush=True)
        print(summary["frac_flagged"].round(3).to_string(), flush=True)

    print("Done!", flush=True)
    sys.stdout = original_stdout
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--parameters_file", type=str, default="./params.yaml")
    args = parser.parse_args()
    main(args.parameters_file)
