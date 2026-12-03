"""
Compare the ternary EBM against literature scores at a common landmark, under
competing risks (HCC = 1, death/transplant = 2, censored = 0).

For each score the landmark is the first date on which THAT score is computable,
so every score is evaluated on the population where it could actually be used.
The EBM features are rebuilt at that landmark (history window ending at it) and
each fold's trained estimator predicts its own test patients (a patient outside
the training set, a fold drawn at random). The 5 test folds of a repeat are
pooled, giving one out-of-fold prediction per patient per repeat.

Comparisons, all paired on the same patients within each repeat:
- Cause-specific time-dependent AUC (IPCW; death counts as a negative) of the
  continuous score vs the EBM HCC probability, with a paired bootstrap CI of
  the difference, and the paired difference in cause-specific concordance with
  its CI (comprisk).
- Cumulative incidence (Aalen-Johansen) by score group, and by EBM groups built
  with EXACTLY the score's group sizes (ranked by HCC probability), so group
  separation is not confounded by group size.
- Sensitivity and cumulative incidence among the top q% flagged by each marker.
- Cumulative incidence by the EBM's own predicted class, and Gray's test of
  every stratification for HCC and for death/transplant.
- Calibration: each marker is recalibrated to the cumulative incidence of HCC
  with a cross-fitted Fine-Gray model, then scored by Brier and decile
  calibration against Aalen-Johansen. Brier scores are also reported as the
  index of prediction accuracy, IPA = 1 - Brier / Brier of the null model (the
  Aalen-Johansen incidence of HCC without covariates, cross-fitted likewise).
  The recalibration released with the final model (src/train_final.py, fitted
  at lab visits) is also scored, refitted without each CV fold's patients so
  that no patient is scored by a fit that saw them: observed/expected and
  calibration slope.

All but the calibration is repeated after a washout (events in the first months
after the landmark dropped, clock restarted), since a first measurement may be
part of an HCC work-up.

Without washout, the AUCs, the concordance difference and the calibration of
the recalibrated EBM are also reported within subgroups at the landmark (sex,
age, etiology, prevalent or incident cirrhosis, landmark year, and whether the
key labs were all measured: see KEY_LABS).

The same comparisons pit the ternary EBM against a binary one (HCC against
the rest, src/train.py --binary) trained on the same patients and folds, its
HCC log-odds in the place of the score, with groups of the score's sizes: what
modelling death as its own class changes.

Every landmark is chosen among the dates at which the patient is eligible in
the study cohort (src/cohort.py), the rule that selected the training set at
its prediction dates: the comparison covers the whole cohort, training
patients or not, each predicted by a CV model that never saw them.
src/train_final.py reuses these helpers to fit the released recalibration at
lab visits.
"""

import argparse
import json
import os
import pathlib
import shutil
import sys
import tempfile
from collections import defaultdict

import numpy as np
import pandas as pd
import polars as pl
from comprisk import (
    CumulativeIncidence,
    FineGrayRegression,
    concordance_index_delta_ci,
    gray_test,
    score_cr,
)
from joblib import Parallel, delayed
from joblib import load as joblib_load

from src.cohort import eligible_at, study_start
from src.featurize import generate_features
from src.scores.dataprep import CHRONIC_TYPE_CONCEPT, THRI_ETIOLOGY_CODES
from src.scores.score_computation import set_segmentation
from src.set_history import filter_history
from src.train import combine_features
from src.utils.files import read_params
from src.utils.icd import translate_icd9
from src.utils.tables import get_date_columns
from src.utils.TeeOutput import TeeOutput, print_params

MONTH_DAYS = 30.4375
IGNORED_TABLES = [
    "PERSON",
    "PROVIDER",
    "CONCEPT",
    "CONCEPT_RELATIONSHIP",
    "VOCABULARY",
    "COHORT_DEFINITION",
    "COHORT",
    "CDM_SOURCE",
    "OBSERVATION_PERIOD",
    "output",
    "LOCATION",
]
# Follow-up from the landmark (index_date) to HCC, death/transplant or censoring.
T_MONTHS = (
    (pl.col("end_date") - pl.col("index_date")).dt.total_days() / MONTH_DAYS
).alias("t_months")
# Subgroups of the robustness analysis, columns of the landmark cohort; those a
# cohort lacks are skipped (complete_labs exists at the score landmarks only,
# recent_lab at src/calibration_sensitivity.py's calendar landmarks only).
SUBGROUPS = [
    "sex",
    "age",
    "etiology",
    "cirrhosis",
    "landmark_year",
    "complete_labs",
    "recent_lab",
]
# Etiology for the subgroups: the first group recorded by the landmark, viral
# hepatitis first as in THRI, with THRI's steatohepatitis split by cause.
ETIOLOGY_GROUPS = {
    "Viral hepatitis": THRI_ETIOLOGY_CODES["HCV"] + THRI_ETIOLOGY_CODES["HBV"],
    "Alcohol": ["K70"],
    "MASLD": ["K75.81", "K76.0"],
    "Other": THRI_ETIOLOGY_CODES["Autoimmune"] + THRI_ETIOLOGY_CODES["Other"],
}
# HCC cases below which a subgroup's AUC or concordance is not computed.
MIN_CASES = 10
# Testing is clinician-driven, so a missing lab carries information. The
# sensitivity subgroup complete_labs holds the patients with all of these
# measured in the history window: the three of aMAP and AFP, the lab of the
# EBM's strongest cancer signal, so no key value of theirs is imputed.
KEY_LABS = {
    "3039783": "AFP",
    "3024929": "platelets",
    "3024561": "albumin",
    "3006140": "bilirubin",
}


# -- Landmark -----------------------------------------------------------
def build_landmark(scores, events, score):
    """First measurement of `score` per patient at which the patient is eligible
    in the cohort (src/cohort.py): in it, at risk, no cancer or TIPS before."""
    s = scores.select("person_id", "measurement_date", score).drop_nulls()
    lm = s.join(events, on="person_id", how="inner")
    n0 = lm["person_id"].n_unique()

    lm = lm.filter(eligible_at(pl.col("measurement_date")))
    n1 = lm["person_id"].n_unique()

    lm = (
        lm.group_by("person_id")
        .agg(pl.all().sort_by("measurement_date").first())
        .rename({"measurement_date": "index_date"})
        .with_columns(T_MONTHS)
        # group_by returns the patients in no fixed order; every frame built
        # on the landmark follows it
        .sort("person_id")
    )
    attrition = {
        "score": score,
        "with_score_and_events": n0,
        "removed_never_eligible_when_measured": n0 - n1,
        "landmark_patients": n1,
    }
    return lm, attrition


def with_years_since_diagnosis(lm):
    """Add the years from the cirrhosis diagnosis to the landmark, a covariate of
    the released recalibration."""
    diagnosis = pl.col("cirrhosis_date").cast(lm.schema["index_date"])
    return lm.with_columns(
        years_since_diagnosis=(pl.col("index_date") - diagnosis).dt.total_days()
        / 365.25
    )


def subgroups_at_landmark(lm, data, start):
    """Per patient, the subgroups at the landmark: sex, age, etiology (see
    ETIOLOGY_GROUPS; from the chronic-pathology records THRI's etiology uses,
    ICD-9-CM translated), prevalent or incident cirrhosis (first recorded before
    or after `start`), and the calendar year of the landmark. A value that
    cannot be determined is "Unknown"."""
    index = lm.select("person_id", "index_date", "cirrhosis_date")
    dtype = index.schema["index_date"]
    person = pl.read_parquet(data / "clean/PERSON.parquet")
    concept = pl.read_parquet(data / "clean/CONCEPT.parquet")
    icd = concept.filter(pl.col("vocabulary_id").is_in(["ICD10CM", "ICD9CM"]))[
        "concept_id"
    ]
    chronic = pl.read_parquet(data / "clean/CONDITION_OCCURRENCE.parquet").filter(
        pl.col("condition_type_concept_id") == CHRONIC_TYPE_CONCEPT
    )
    recorded = (
        translate_icd9(chronic, concept)
        .filter(pl.col("condition_source_concept_id").is_in(icd.implode()))
        .join(index, on="person_id")
        .filter(pl.col("condition_start_date").cast(dtype) <= pl.col("index_date"))
        .group_by("person_id")
        .agg(
            pl.any_horizontal(
                pl.col("condition_source_value").str.starts_with(p) for p in prefixes
            )
            .any()
            .alias(name)
            for name, prefixes in ETIOLOGY_GROUPS.items()
        )
    )
    age = (
        pl.col("index_date") - pl.col("birth_datetime").cast(dtype)
    ).dt.total_days() / 365.25
    return (
        index.join(
            person.select("person_id", "gender_concept_id", "birth_datetime"),
            on="person_id",
            how="left",
        )
        .join(recorded, on="person_id", how="left")
        .select(
            "person_id",
            sex=pl.col("gender_concept_id").replace_strict(
                {8507: "Male", 8532: "Female"}, default=None, return_dtype=pl.String
            ),
            age=pl.when(age < 60)
            .then(pl.lit("<60"))
            .when(age < 70)
            .then(pl.lit("60–69"))
            .when(age >= 70)
            .then(pl.lit("≥70")),
            etiology=pl.coalesce(
                *(pl.when(pl.col(name)).then(pl.lit(name)) for name in ETIOLOGY_GROUPS),
                pl.lit("None recorded"),
            ),
            cirrhosis=pl.when(pl.col("cirrhosis_date") >= start)
            .then(pl.lit("Incident"))
            .otherwise(pl.lit("Prevalent")),
            landmark_year=pl.col("index_date").dt.year().cast(pl.String),
        )
        .fill_null("Unknown")
    )


def landmark_features(lm, data, work_dir, params):
    """Rebuild the training features with the history window ending at the landmark."""
    input_dir = data / "clean/"
    feat_dir = work_dir / "features"
    os.makedirs(feat_dir, exist_ok=True)
    horizon = params["score_comparison_params"]["landmark_horizon"]
    history = params["set_history_params"]["history"]
    static_ids = params["set_population_params"]["static_type_concept_ids"]
    index = lm.select("person_id", "index_date")

    # The restricted tables are only the featurizers' input: a temporary
    # directory keeps them out of the stage's DVC output.
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        hist_dir = pathlib.Path(tmp)
        # The featurizers read index_date from outcome.parquet (age is computed at
        # it), so it must be the landmark and not the training index date.
        lm.select("person_id", "index_date", "outcome").write_parquet(
            hist_dir / "outcome.parquet"
        )
        for f in sorted(os.listdir(input_dir)):
            if not f.endswith(".parquet") or f == "outcome.parquet":
                continue
            table_name = f.split(".")[0]
            if table_name in IGNORED_TABLES:
                shutil.copyfile(input_dir / f, hist_dir / f)
                continue
            df = pl.read_parquet(input_dir / f).drop("__index_level_0__", strict=False)
            start_date_col, _ = get_date_columns(df)
            # In the clean table's row order, as in set_history
            df = df.join(
                index, on="person_id", how="inner", maintain_order="left"
            ).with_columns(
                days_to_index=(
                    pl.col("index_date") - pl.col(start_date_col)
                ).dt.total_days()
            )
            df = filter_history(df, horizon, history, static_ids).drop("index_date")
            df.write_parquet(hist_dir / f)
        features = generate_features(hist_dir, params["featurize_params"])

    for name, df in features.items():
        if params["train_params"]["features_to_use"].get(name) == "condition_flag":
            # A condition no landmark patient has is absent from the pivot. In
            # training it was 0 for patients with other chronic records; missing,
            # the EBM's missing bin, meant no chronic record at all.
            columns = pl.read_parquet_schema(data / "features" / f"{name}.parquet")
            df = df.reindex(columns=list(columns), fill_value=0)
        df.to_parquet(feat_dir / f"{name}.parquet")
    feature_df, _ = combine_features(feat_dir, params["train_params"])
    return feature_df.loc[feature_df.index.isin(lm["person_id"].to_list())]


def complete_labs(feature_df, person_ids):
    """Per patient, whether every one of KEY_LABS was measured in the history
    window (any statistic of a lab is missing exactly when it was not)."""
    measured = pd.concat(
        [feature_df[f"{c}_mean"].notna() for c in KEY_LABS], axis=1
    ).all(axis=1)
    measured = measured.reindex(person_ids, fill_value=False)
    return pl.DataFrame(
        {
            "person_id": measured.index.to_numpy(),
            "complete_labs": np.where(measured, "All measured", "Some missing"),
        }
    )


def unseen_fold(person_ids, repeat, n_folds):
    """The fold of patients outside the training set in a repeat: a hash of
    the patient and the repeat, so it is the same at every landmark and lab
    visit window. The cross-fitting by fold then holds for them as for the
    training patients: a refit without a fold has seen none of its patients'
    visits."""
    key = pd.DataFrame({"person_id": np.asarray(person_ids), "repeat": repeat})
    return pd.util.hash_pandas_object(key, index=False).to_numpy() % n_folds


def predict_out_of_fold(feature_df, X_train, n_models, train_dir, n_folds):
    """One row per (repeat, patient): each fold's estimator on its own test patients.

    The folds of a repeat partition the training set, so every training patient
    is predicted exactly once per repeat, by a model that never saw them. A
    cohort patient outside the training set was seen by no model: each repeat
    assigns them a fold at random, whose model predicts them, drawn from the
    patient and the repeat alone (unseen_fold). A binary model (HCC against
    the rest) gives p_hcc only."""
    unseen = feature_df.index.difference(X_train.index).sort_values()
    rows = []
    for idx in range(n_models):
        cv = joblib_load(train_dir / f"models/cv_results_{idx}.pkl")
        test_ids = X_train.index[cv["indices"]["test"]]
        assigned = unseen_fold(unseen, cv["repeat"], n_folds)
        ids = feature_df.index.intersection(test_ids).append(
            unseen[assigned == cv["fold"]]
        )
        if len(ids) == 0:
            continue
        proba = cv["estimator"].predict_proba(feature_df.loc[ids])
        classes = (
            ["p_free", "p_hcc", "p_death"] if proba.shape[1] == 3 else [None, "p_hcc"]
        )
        rows.append(
            pd.DataFrame(
                {
                    "repeat": cv["repeat"],
                    "fold": cv["fold"],
                    "person_id": ids,
                    **{c: proba[:, i] for i, c in enumerate(classes) if c},
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def over_repeats(both, fn, parallel=False, **tags):
    """fn(d) on the rows d of every CV repeat; each of its outputs concatenated
    over the repeats and tagged with the repeat and `tags`. With `parallel`, the
    repeats run in parallel processes (for an fn that runs sequentially)."""
    groups = list(both.groupby("repeat"))
    results = Parallel(n_jobs=-1 if parallel else 1)(delayed(fn)(d) for _, d in groups)
    out = defaultdict(list)
    for (rep, _), res in zip(groups, results, strict=True):
        for key, df in res.items():
            out[key].append(df.assign(repeat=rep, **tags))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


# -- Competing-risks comparison (comprisk) --------------------------------
def cif_by_group(t, e, group, times):
    """Aalen-Johansen CIF of HCC (1) and death/transplant (2) per group at `times`."""
    ci = CumulativeIncidence(cause_codes=[1, 2]).fit(t, e, group=group)

    def at(lab, cause):
        curve = ci.curves_.get((lab, cause))
        return np.zeros(len(times)) if curve is None else curve.evaluate(times)[0]

    return {lab: (at(lab, 1), at(lab, 2)) for lab in np.unique(group)}


def auc_by_horizon(markers, t, e, horizons):
    """AUC(t) per marker, Blanche cumulative/dynamic: a death without HCC is a
    control. Only the ranking matters, so each marker is repeated across the
    horizons. Rows are horizons, columns markers."""
    res = score_cr(
        {k: np.repeat(v[:, None], len(horizons), axis=1) for k, v in markers.items()},
        t,
        e,
        horizons,
        cause=1,
        metrics=("auc",),
        n_jobs=1,
    )
    return res.auc.pivot(index="times", columns="model", values="AUC")


def delta_auc_ci(markers, t, e, horizons, n_bootstrap):
    """Paired bootstrap 95% CI of AUC(EBM) - AUC(score) at each horizon. The
    same resamples (by seed, on patients sorted by id) serve every repeat."""

    def one(seed):
        idx = np.random.default_rng(seed).integers(0, len(t), len(t))
        auc = auc_by_horizon(
            {k: v[idx] for k, v in markers.items()}, t[idx], e[idx], horizons
        )
        return (auc["ebm"] - auc["score"]).to_numpy()

    deltas = Parallel(n_jobs=-1)(delayed(one)(seed) for seed in range(n_bootstrap))
    return np.nanpercentile(np.array(deltas), [2.5, 97.5], axis=0)


def matched_groups(p, ref_groups, labels):
    """EBM groups with exactly the score's group sizes, ordered by HCC probability."""
    order = np.argsort(p, kind="stable")
    out = np.empty(len(p), dtype=object)
    start = 0
    for lab in labels:
        n = int((ref_groups == lab).sum())
        out[order[start : start + n]] = lab
        start += n
    return out


# -- Per repeat -----------------------------------------------------------
def compare_repeat(d, score, labels, cfg, washout):
    """All comparisons for one CV repeat, after dropping patients whose follow-up
    ends within `washout` months and restarting the clock there."""
    # Sorted by patient, so the tie-breaking below is the same in every repeat.
    d = d[d["t_months"] > washout].sort_values("person_id")
    d["t_months"] -= washout
    t, e = d["t_months"].to_numpy(), d["event"].to_numpy()
    horizons = np.asarray(cfg["horizons_months"], dtype=float)
    grid = np.arange(0, horizons.max() + 1, 1.0)
    markers = {"score": d[score].to_numpy(), "ebm": d["p_hcc"].to_numpy()}

    strata = {
        "score": d[f"{score}_group"].to_numpy().astype(str),
        "ebm_matched": matched_groups(
            markers["ebm"], d[f"{score}_group"].to_numpy(), labels
        ).astype(str),
        # The EBM's own three-class output: the class with the highest probability.
        "ebm_class": np.array(["Event-free", "HCC", "Death"])[
            d[["p_free", "p_hcc", "p_death"]].to_numpy().argmax(axis=1)
        ],
    }
    cif, groups = [], []
    for strat, g in strata.items():
        for lab, (c1, c2) in cif_by_group(t, e, g, grid).items():
            m = g == lab
            groups.append(
                {
                    "stratification": strat,
                    "group": lab,
                    "n": int(m.sum()),
                    "n_hcc": int((e[m] == 1).sum()),
                    "n_death": int((e[m] == 2).sum()),
                }
            )
            cif.append(
                pd.DataFrame(
                    {
                        "stratification": strat,
                        "group": lab,
                        "month": grid,
                        "cif_hcc": c1,
                        "cif_death": c2,
                    }
                )
            )

    ci_low, ci_high = delta_auc_ci(markers, t, e, horizons, cfg["n_bootstrap"])
    auc = (
        auc_by_horizon(markers, t, e, horizons)
        .add_prefix("auc_")
        .rename_axis("horizon")
        .reset_index()
        .assign(delta_ci_low=ci_low, delta_ci_high=ci_high)
    )

    # Paired difference in cause-specific concordance up to the last horizon,
    # with its influence-function CI (same patients and IPCW weights for both).
    # Follow-up is censored there instead of passing comprisk's tau, which drops
    # every patient followed beyond tau from the controls, event-free ones too.
    tau = horizons.max()
    dc = concordance_index_delta_ci(
        np.where(t > tau, 0, e),
        np.minimum(t, tau),
        markers["ebm"],
        markers["score"],
        cause=1,
    )
    concordance = pd.DataFrame(
        [
            {
                "delta_c": dc.estimate,
                "ci_low": dc.ci_low,
                "ci_high": dc.ci_high,
                "pvalue": dc.pvalue,
                "n": dc.n,
            }
        ]
    )

    # Same follow-up load: each marker flags its top q, the same number of
    # patients. Ties are broken at random, identically in every repeat, or a
    # score with few distinct values (THRI is a sum of points) would flag more
    # or fewer than q. Sensitivity at h is
    # P(flagged | HCC by h) = q * CIF_flagged(h) / CIF_all(h).
    cif_all = cif_by_group(t, e, np.zeros(len(t)), horizons)[0][0]
    tiebreak = np.random.default_rng(0).random(len(d))
    load = []
    for name, x in markers.items():
        order = np.lexsort((tiebreak, x))  # ascending marker, ties in random order
        for q in cfg["flag_fracs"]:
            flag = np.zeros(len(x), dtype=bool)
            flag[order[len(x) - round(q * len(x)) :]] = True
            cif_flag = cif_by_group(t[flag], e[flag], np.zeros(flag.sum()), horizons)[
                0
            ][0]
            load.append(
                pd.DataFrame(
                    {
                        "marker": name,
                        "frac_flagged": q,
                        "horizon": horizons,
                        "sens": flag.mean() * cif_flag / cif_all,
                        "cif_flagged": cif_flag,
                    }
                )
            )

    # Gray's test of equal cumulative incidence across the groups of each
    # stratification, for HCC (cause 1) and for death/transplant (cause 2).
    gray = []
    for strat, g in strata.items():
        if len(np.unique(g)) < 2:
            continue
        for cause in (1, 2):
            res = gray_test(time=t, event=e, group=g, cause=cause)
            gray.append(
                {
                    "stratification": strat,
                    "cause": cause,
                    "stat": res.stat,
                    "df": res.df,
                    "pvalue": res.pvalue,
                }
            )

    return {
        "cif": pd.concat(cif, ignore_index=True),
        "groups": pd.DataFrame(groups),
        "auc": auc,
        "concordance": concordance,
        "load": pd.concat(load, ignore_index=True),
        "gray": pd.DataFrame(gray),
    }


def subgroup_repeat(d, score, cfg, subgroups=SUBGROUPS):
    """Discrimination within each level of each subgroup, for one CV repeat and
    without washout: AUC(t) of the score and the EBM, and the concordance
    difference to the last horizon with its CI (as in compare_repeat). A
    horizon is skipped where the level has fewer than MIN_CASES HCC by it or no
    one followed beyond it (late landmark years)."""
    horizons = np.asarray(cfg["horizons_months"], dtype=float)
    tau = horizons.max()
    rows = []
    for sub in [c for c in subgroups if c in d.columns and d[c].nunique() > 1]:
        for level, g in d.groupby(sub):
            t, e = g["t_months"].to_numpy(), g["event"].to_numpy()
            markers = {"score": g[score].to_numpy(), "ebm": g["p_hcc"].to_numpy()}
            cases = np.array([((e == 1) & (t <= h)).sum() for h in horizons])
            ok = (cases >= MIN_CASES) & np.array([(t > h).any() for h in horizons])
            auc = pd.DataFrame(index=horizons, columns=["score", "ebm"], dtype=float)
            if ok.any():
                found = auc_by_horizon(markers, t, e, horizons[ok])
                auc.loc[horizons[ok]] = found.loc[horizons[ok], ["score", "ebm"]]
            dc = {"delta_c": np.nan, "ci_low": np.nan, "ci_high": np.nan}
            e_tau = np.where(t > tau, 0, e)
            if (e_tau == 1).sum() >= MIN_CASES:
                res = concordance_index_delta_ci(
                    e_tau, np.minimum(t, tau), markers["ebm"], markers["score"], cause=1
                )
                dc = {
                    "delta_c": res.estimate,
                    "ci_low": res.ci_low,
                    "ci_high": res.ci_high,
                }
            rows.append(
                pd.DataFrame(
                    {
                        "subgroup": sub,
                        "level": level,
                        "n": len(g),
                        "n_hcc": int((e == 1).sum()),
                        "n_death": int((e == 2).sum()),
                        "horizon": horizons,
                        "hcc_by_horizon": cases,
                        "auc_score": auc["score"].to_numpy(),
                        "auc_ebm": auc["ebm"].to_numpy(),
                        **dc,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


# -- Recalibration --------------------------------------------------------
def observed_expected(t, e, labels, horizons, expected):
    """Calibration in the large per level of `labels`: the Aalen-Johansen
    incidence of HCC against the mean of each prediction in `expected` (name
    -> rows x horizons). Observed is NaN past everyone's follow-up in a level
    (late landmark years)."""
    frames = []
    for level, (observed, _) in cif_by_group(t, e, labels, horizons).items():
        m = labels == level
        observed = np.where([(t[m] > h).any() for h in horizons], observed, np.nan)
        frame = pd.DataFrame(
            {"level": level, "horizon": horizons, "observed": observed}
        )
        for name, pred in expected.items():
            frame[f"expected_{name}"] = pred[m].mean(axis=0)
            frame[f"oe_{name}"] = observed / frame[f"expected_{name}"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _design(d, score):
    """Recalibration covariates per marker: the EBM's two log-odds against
    event-free, and the score standardised (only so the solver converges).
    With score=None only the EBM is recalibrated."""
    # Floor the probabilities so a saturated class cannot give log(0).
    eps = 1e-9
    p = d[["p_free", "p_hcc", "p_death"]].clip(lower=eps).to_numpy()
    design = {
        "ebm": np.column_stack([np.log(p[:, 1] / p[:, 0]), np.log(p[:, 2] / p[:, 0])])
    }
    if score is not None:
        z = d[score].to_numpy()
        design["score"] = ((z - z.mean()) / z.std())[:, None]
    return design


def released_design(d):
    """The released recalibration's covariates: the EBM's two log-odds and the
    log of the years since the cirrhosis diagnosis, along which its calibration
    drifts."""
    return np.column_stack(
        [_design(d, None)["ebm"], np.log(d["years_since_diagnosis"].to_numpy())]
    )


def fit_recalibration(X, t, e, horizons):
    """Fine-Gray fit of HCC on the released covariates X. Risk of HCC by t for x
    is F(t|x) = 1 - (1 - F0(t)) ** exp(x . beta), with F0 the cumulative
    incidence at x = 0: p_HCC = p_death = p_free, one year after diagnosis. A
    covariate constant in the cohort cannot be estimated: its coefficient is
    NaN, and F0 is at its constant value instead (a guard: at the lab visits
    every covariate varies)."""
    varies = np.ptp(X, axis=0) > 0
    fg = FineGrayRegression(max_iter=50).fit(X[:, varies], time=t, event=e)
    f0 = fg.predict_cumulative_incidence(np.zeros((1, varies.sum())), times=horizons)[0]
    coef, se = np.full(varies.size, np.nan), np.full(varies.size, np.nan)
    coef[varies], se[varies] = fg.coef_, fg.se_
    return {
        "converged": bool(fg.converged_),
        **{f"coef_{i}": c for i, c in enumerate(coef)},
        **{f"se_{i}": v for i, v in enumerate(se)},
        **{f"baseline_cif_{int(h)}m": f for h, f in zip(horizons, f0, strict=True)},
    }


def released_predictor(d, X, released, horizons):
    """Linear predictor and baseline incidence (rows x horizons) of the released
    recalibration for the rows d (covariates X). With released["folds"], the fits
    of src/train_final.py that left each CV fold's patients out, every row gets
    its own fold's: the released mapping is then scored cross-fitted by patient.
    Otherwise every row gets the coefficients as shipped."""
    if "folds" in released:
        f = d[["repeat", "fold"]].merge(
            released["folds"], on=["repeat", "fold"], how="left"
        )
        beta = f[["coef_0", "coef_1", "coef_2"]].to_numpy()
        f0 = f[[f"baseline_cif_{int(h)}m" for h in horizons]].to_numpy()
        assert not np.isnan(beta).any(), "a fold without its recalibration"
        return (X * beta).sum(axis=1), f0
    beta = np.array(
        [
            released["coef_log_hcc_vs_free"],
            released["coef_log_death_vs_free"],
            released["coef_log_years_since_diagnosis"],
        ]
    )
    f0 = np.array([released["baseline_cif"][str(int(h))] for h in horizons])
    return X @ beta, np.tile(f0, (len(X), 1))


def recalibrate_repeat(d, score, cfg, released=None):
    """Cross-fitted Fine-Gray recalibration of each marker to the cumulative
    incidence of HCC, then Brier score, AUC and calibration of the result.

    The EBM was trained with class weights on an outcome-anchored design, so its
    p_HCC is a ranking, not an absolute risk at a landmark. The mapping from
    marker to risk is fitted on the patients of the other CV folds and applied
    to the held-out fold, so calibration is judged on patients it never saw.
    The score gets the identical treatment, which makes the Brier comparison fair.

    `released`, the recalibration in deployment.json, is scored (model
    ebm_released; cross-fitted by patient if it carries its per-fold fits, see
    released_predictor): observed/expected and calibration slope, the
    coefficient of its linear predictor in a Fine-Gray model (1 is perfect).
    """
    t, e = d["t_months"].to_numpy(), d["event"].to_numpy()
    horizons = np.asarray(cfg["horizons_months"], dtype=float)
    design = _design(d, score)
    folds = d["fold"].to_numpy()
    pred = {k: np.full((len(d), len(horizons)), np.nan) for k in design}
    # The null model of the IPA: one cumulative incidence for everyone.
    null = np.full((len(d), len(horizons)), np.nan)
    for k in np.unique(folds):
        train, test = folds != k, folds == k
        null[test] = cif_by_group(t[train], e[train], np.zeros(train.sum()), horizons)[
            0
        ][0]
        for name, X in design.items():
            fg = FineGrayRegression(max_iter=50).fit(
                X[train], time=t[train], event=e[train]
            )
            if not fg.converged_:
                print(
                    f"  {name} recalibration did not converge in fold {k}", flush=True
                )
            pred[name][test] = fg.predict_cumulative_incidence(X[test], times=horizons)

    predictions = {
        "ebm_raw": np.repeat(d["p_hcc"].to_numpy()[:, None], len(horizons), axis=1),
        **{f"{name}_recalibrated": v for name, v in pred.items()},
        "null_model": null,  # not "null": read_csv parses that as NaN
    }
    if released is not None:
        # F(t|x) = 1 - (1 - F0(t)) ** exp(x . beta), with F0 at x = 0
        lp, f0 = released_predictor(d, released_design(d), released, horizons)
        predictions["ebm_released"] = 1 - (1 - f0) ** np.exp(lp)[:, None]
    calibration_at = [h for h in cfg["calibration_months"] if h in horizons]
    res = score_cr(
        predictions,
        t,
        e,
        horizons,
        cause=1,
        metrics=("auc", "brier"),
        n_jobs=1,
        calibration_at=calibration_at,
        calibration_n_bins=10,
    )
    brier = (
        res.brier.merge(res.auc[["model", "times", "AUC"]], on=["model", "times"])
        .merge(
            res.brier.loc[
                res.brier["model"] == "null_model", ["times", "Brier"]
            ].rename(columns={"Brier": "Brier_null"}),
            on="times",
        )
        .assign(IPA=lambda b: 1 - b["Brier"] / b["Brier_null"])
    )

    out = {"brier": brier, "ibs": res.ibs, "calibration": res.calibration}
    # Calibration in the large within subgroups: is the mapping fitted on the
    # whole cohort right for each subgroup?
    expected = {
        model: predictions[f"ebm_{model}"]
        for model in ("recalibrated", "released")
        if f"ebm_{model}" in predictions
    }
    calibration_subgroups = [
        observed_expected(t, e, d[sub].to_numpy(), horizons, expected).assign(
            subgroup=sub
        )
        for sub in SUBGROUPS
        if sub in d.columns and d[sub].nunique() > 1
    ]
    if calibration_subgroups:
        out["calibration_subgroups"] = pd.concat(
            calibration_subgroups, ignore_index=True
        )
    if released is not None:
        observed = cif_by_group(t, e, np.zeros(len(t)), horizons)[0][0]
        expected = predictions["ebm_released"].mean(axis=0)
        slope = FineGrayRegression(max_iter=50).fit(lp[:, None], time=t, event=e)
        out["released"] = pd.DataFrame(
            {
                "horizon": horizons,
                "expected": expected,
                "observed": observed,
                "oe": observed / expected,
                "slope": slope.coef_[0],
            }
        )
    return out


def paired(pred, lm, score, segmentation, cfg):
    """Out-of-fold predictions joined with the score, its category and the
    follow-up of the landmark cohort `lm`. A score variant (e.g. THRI with HCV as
    cured) uses its parent's categories. Returns the frame and the category
    labels, from low to high risk."""
    seg = {score: segmentation[cfg.get("segmentation_of", {}).get(score, score)]}
    surv = (
        set_segmentation(with_years_since_diagnosis(lm), seg)
        .select(
            "person_id",
            score,
            f"{score}_group",
            "t_months",
            "event",
            "years_since_diagnosis",
            *(c for c in SUBGROUPS if c in lm.columns),
        )
        .to_pandas()
    )
    both = pred.merge(surv, on="person_id", how="inner")
    assert both[f"{score}_group"].notna().all(), "score values outside the segmentation"
    sizes = both.groupby("repeat").size()
    print(
        f"  {both['person_id'].nunique()} patients, {sizes.min()}-{sizes.max()} per repeat"
    )
    return both, list(seg[score])


def with_binary(both, pred_binary, score, labels):
    """The landmark frame with the binary EBM's HCC log-odds as column
    ebm_binary, grouped (ebm_binary_group) in each repeat with exactly the
    score's group sizes, so its groups and the ternary EBM's matched groups
    are the same sizes."""
    eps = 1e-9
    p = pred_binary["p_hcc"].clip(eps, 1 - eps)
    both = both.merge(
        pred_binary[["repeat", "person_id"]].assign(ebm_binary=np.log(p / (1 - p))),
        on=["repeat", "person_id"],
        how="inner",
    )
    both["ebm_binary_group"] = None
    for _, d in both.groupby("repeat"):
        both.loc[d.index, "ebm_binary_group"] = matched_groups(
            d["ebm_binary"].to_numpy(), d[f"{score}_group"].to_numpy(), labels
        )
    return both


def evaluate(both, score, labels, cfg, released, name, output_dir):
    """Every comparison for one landmark cohort and score, written to
    {name}_{output}.csv, with the summary printed."""
    runs = [
        over_repeats(
            both, lambda d: compare_repeat(d, score, labels, cfg, w), washout=w
        )
        for w in cfg["washout_months"]
    ]
    out = {k: pd.concat([run[k] for run in runs], ignore_index=True) for k in runs[0]}
    # Recalibration and calibration, without washout only.
    out.update(
        over_repeats(
            both, lambda d: recalibrate_repeat(d, score, cfg, released), parallel=True
        )
    )
    out["auc"]["delta_auc"] = out["auc"]["auc_ebm"] - out["auc"]["auc_score"]
    # Subgroups, without washout: discrimination, and the calibration above.
    if "calibration_subgroups" in out:
        out["subgroups"] = over_repeats(
            both,
            lambda d: {"subgroups": subgroup_repeat(d, score, cfg)},
            parallel=True,
        )["subgroups"].merge(
            out.pop("calibration_subgroups"),
            on=["subgroup", "level", "horizon", "repeat"],
            how="left",
        )
    for k, df in out.items():
        df.to_csv(output_dir / f"{name}_{k}.csv", index=False)

    summary = (
        out["auc"]
        .groupby(["washout", "horizon"])
        .agg(
            auc_score=("auc_score", "median"),
            auc_ebm=("auc_ebm", "median"),
            delta_median=("delta_auc", "median"),
            delta_ci_low=("delta_ci_low", "median"),
            delta_ci_high=("delta_ci_high", "median"),
            ebm_better=("delta_auc", lambda s: int((s > 0).sum())),
            repeats=("delta_auc", "count"),
        )
    )
    print(summary.round(3).to_string(), flush=True)
    dc = out["concordance"].groupby("washout")[["delta_c", "ci_low", "ci_high"]]
    print(" Concordance difference to the last horizon (median over repeats):")
    print(dc.median().round(3).to_string(), flush=True)
    if "released" in out:
        oe = out["released"].groupby("horizon")["oe"].median().round(3)
        print(f" Released recalibration O/E by horizon: {oe.to_dict()}", flush=True)


def main(params_file="./params.yaml", params_segment_file="./params_segmentation.yaml"):
    params = read_params(params_file)
    segmentation = read_params(params_segment_file)["score_segmentation"]
    cfg = params["score_comparison_params"]
    train_params = params["train_params"]

    data = pathlib.Path(os.path.abspath(params["general_params"]["repo_data_folder"]))
    train_dir = data / "train/"
    output_dir = data / "score_comparison/"
    os.makedirs(output_dir, exist_ok=True)

    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    print("Params used:", flush=True)
    for pname, pvalue in cfg.items():
        print_params(pname, pvalue)

    scores = pl.read_parquet(data / "scores_raw/scores.parquet")
    events = pl.read_parquet(data / "scores_raw/events.parquet")
    X_train = pd.read_parquet(train_dir / "X.parquet")
    n_models = train_params["n_repeats"] * train_params["n_folds"]
    n_folds = train_params["n_folds"]
    start_date = study_start(params)
    # The released recalibration with its refits without each CV fold, so it is
    # scored on patients its fit never saw.
    released = {
        **json.loads((data / "final_model/deployment.json").read_text())[
            "recalibration"
        ],
        "folds": pd.read_csv(data / "final_model/visits_recalibration_folds.csv"),
    }

    attrition = []
    previous = None  # landmark of the previous score
    for score in cfg["scores_to_compare"]:
        print(f"\n== {score} ==", flush=True)
        work_dir = output_dir / score
        os.makedirs(work_dir, exist_ok=True)

        lm, att = build_landmark(scores, events, score)
        att["in_training_set"] = lm.filter(
            pl.col("person_id").is_in(X_train.index.to_list())
        ).height
        attrition.append(att)
        print(" ", att, flush=True)
        lm = lm.join(subgroups_at_landmark(lm, data, start_date), on="person_id")

        # A variant computable wherever its parent is (THRI with HCV as cured)
        # has the parent's landmark, hence the same EBM predictions; it is not
        # compared with the binary EBM again.
        landmark = lm.select("person_id", "index_date").sort("person_id")
        variant = previous is not None and previous.equals(landmark)
        if variant:
            print(" Same landmark as the previous score: same predictions", flush=True)
        else:
            print(" Rebuilding features at the landmark...", flush=True)
            feature_df = landmark_features(lm, data, work_dir, params)
            labs = complete_labs(feature_df, lm["person_id"].to_list())
            print(" Predicting each fold's test patients...", flush=True)
            pred = predict_out_of_fold(
                feature_df, X_train, n_models, train_dir, n_folds
            )
            pred_binary = predict_out_of_fold(
                feature_df, X_train, n_models, data / "train_binary/", n_folds
            )
            previous = landmark
        lm = lm.join(labs, on="person_id")
        both, labels = paired(pred, lm, score, segmentation, cfg)
        both.to_parquet(work_dir / "predictions.parquet")
        evaluate(both, score, labels, cfg, released, score, output_dir)
        if not variant:
            print(f"\n== {score} landmark: ternary vs binary EBM ==", flush=True)
            evaluate(
                with_binary(both, pred_binary, score, labels),
                "ebm_binary",
                labels,
                cfg,
                None,
                f"{score}_binary",
                output_dir,
            )
    pd.DataFrame(attrition).to_csv(output_dir / "landmark_attrition.csv", index=False)

    print("Done!", flush=True)
    sys.stdout = original_stdout
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EBM vs literature scores at a landmark"
    )
    parser.add_argument("--parameters_file", type=str, default="./params.yaml")
    parser.add_argument(
        "--parameters_file_segmentation", type=str, default="./params_segmentation.yaml"
    )
    args = parser.parse_args()
    main(args.parameters_file, args.parameters_file_segmentation)
