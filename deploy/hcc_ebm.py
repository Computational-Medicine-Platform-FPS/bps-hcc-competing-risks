"""
Score the HCC ternary EBM from its JSON export: no interpret, no scikit-learn,
no pickle. Requires only numpy and the Python standard library.

    import hcc_ebm
    model = hcc_ebm.load("hcc_ebm_model.json.gz")
    proba = hcc_ebm.predict_proba(model, features)          # (n, 3)
    risk = hcc_ebm.hcc_risk(model, proba, 12, years)        # absolute risk of HCC
    parts = hcc_ebm.contributions(model, features)          # (n, terms, 3)

`features` maps each feature name (model["features"][i]["name"]) to a 1-D array
of raw values, in the units of the feature extraction (age in days, laboratory
summaries in their delivered units, condition flags 0/1). A feature absent from
the mapping, or NaN, is treated as missing, exactly as in training; the
critical features (model["critical_features"]) must be present. In training a
condition flag was missing only for a patient with no chronic-condition record
at all, and missing scores differently from 0: for a patient with any record,
pass every flag as 0 or 1.

The file reproduces the fitted scikit-learn pipeline: each feature's affine
scaling and median imputation, then the EBM's additive terms (one shape function
per feature; the format also takes pairwise interactions, which this model has
none of), summed with the intercept and passed through a softmax
over the three classes (event-free, HCC, death or liver transplant without HCC).
"""

import gzip
import json

import numpy as np

FORMAT = "hcc-ebm-json/1"


def load(path):
    """Read a model file (.json or .json.gz); raises on an unknown format version."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        model = json.load(fh)
    if model.get("format") != FORMAT:
        raise ValueError(
            f"unsupported format {model.get('format')!r}, expected {FORMAT!r}"
        )
    for term in model["terms"]:
        term["scores"] = np.asarray(term["scores"], dtype=float)
        term["cuts"] = [np.asarray(c, dtype=float) for c in term["cuts"]]
    return model


def _model_space(model, features):
    """Raw feature values -> the values the EBM was trained on, column by column."""
    missing = [f for f in model["critical_features"] if f not in features]
    if missing:
        raise ValueError(f"critical features missing: {missing}")
    n = len(next(iter(features.values())))
    cols = []
    for spec in model["features"]:
        x = np.asarray(features.get(spec["name"], np.full(n, np.nan)), dtype=float)
        for step in spec["steps"]:
            if step["op"] == "affine":  # x = (x - shift) / scale, as scikit-learn does
                x = (x - step["shift"]) / step["scale"]
            elif step["op"] == "impute":
                x = np.where(np.isnan(x), step["value"], x)
            else:
                raise ValueError(f"unknown step {step['op']!r}")
        cols.append(x)
    return np.column_stack(cols)


def contributions(model, features):
    """Each term's scores, shape (n, n_terms, 3), terms in model["terms"] order
    and classes in model["classes"] order. With model["intercept"] they sum to
    the logits of predict_proba, so every prediction decomposes exactly into one
    contribution per feature and class; only differences between classes
    matter (log-odds against event-free: column k minus column 0)."""
    X = _model_space(model, features)
    out = np.empty((len(X), len(model["terms"]), len(model["intercept"])))
    for t, term in enumerate(model["terms"]):
        idx = []
        for f, cuts in zip(term["features"], term["cuts"], strict=True):
            x = X[:, f]
            # Bin 0 is missing; a value equal to a cut belongs to the bin above it.
            idx.append(
                np.where(np.isnan(x), 0, np.searchsorted(cuts, x, side="right") + 1)
            )
        out[:, t] = term["scores"][tuple(idx)]
    return out


def predict_proba(model, features):
    """Class probabilities, columns in model["classes"] order: event-free, HCC,
    death or liver transplant without HCC. Raw EBM output: a ranking, not an
    absolute risk."""
    logit = np.asarray(model["intercept"], dtype=float) + contributions(
        model, features
    ).sum(axis=1)
    e = np.exp(logit - logit.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def hcc_risk(model, proba, months, years_since_diagnosis):
    """Absolute risk of HCC within `months`, from predict_proba's output and the
    years from the cirrhosis diagnosis to the prediction date (the calibration
    drifts with it, so it is a covariate of the recalibration). The
    recalibration was fitted at visits with laboratory results
    (model["recalibration"]["landmark"]): the prediction date is such a visit.

    Patients entered the development cohort
    model["recalibration"]["min_years_since_diagnosis"] after the diagnosis, so
    earlier predictions are outside the model's use and raise ValueError.
    `months` must be one of the horizons in model["recalibration"]["baseline_cif"]
    (6, 12 or 24); anything else raises KeyError.
    """
    recal = model["recalibration"]
    years = np.asarray(years_since_diagnosis, dtype=float)
    if np.any(years < recal["min_years_since_diagnosis"]):
        raise ValueError(
            "years_since_diagnosis below "
            f"{recal['min_years_since_diagnosis']:.2f}: outside the model's use"
        )
    p = np.clip(np.asarray(proba, dtype=float), 1e-9, None)
    lp = (
        recal["coef_log_hcc_vs_free"] * np.log(p[:, 1] / p[:, 0])
        + recal["coef_log_death_vs_free"] * np.log(p[:, 2] / p[:, 0])
        + recal["coef_log_years_since_diagnosis"] * np.log(years)
    )
    f0 = recal["baseline_cif"][str(months)]
    return 1 - (1 - f0) ** np.exp(lp)
