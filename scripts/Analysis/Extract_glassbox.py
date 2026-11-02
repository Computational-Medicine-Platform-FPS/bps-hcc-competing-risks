"""
Aggregates for the paper's glass-box figures, from the stored CV models of the
reference (data/train) and binary (data/train_binary) EBMs and from the
released model file (data/final_model): no training. Every output is a curve
on a display grid, a mean over patients, a count of at least 10, or a
hypothetical patient: no patient-level row leaves the remote.

The shape functions of a three-class EBM are defined only up to a shift shared
by the three classes (the softmax ignores it), so they are reported as
contrasts against event-free, g_k = f_k - f_event-free: the change in the
log-odds of HCC (k = hcc) or of death or transplant (k = death) against staying
event-free. Every curve is centred to mean zero over the model's training
patients.

Writes to data/analysis/paper/glassbox/:
- curves.csv: model (ternary, binary, released), variable, statistic, contrast,
  x (display units), mean and sd over the CV models (the released model is one
  model: sd 0). The released model's contrast "shr" is its log subdistribution
  hazard ratio for HCC, s = b1 g_hcc + b2 g_death (deploy/hcc_ebm.py).
  Binary variables (sex, diagnosis flags) at x = 0 and 1.
- density.csv: patients per bin of each displayed variable (bins under 10
  left empty).
- importance.csv: per feature group (a laboratory test: its five statistics
  summed) and contrast, the mean absolute contribution over each CV model's
  training patients: mean and sd over models.
- binary_relation.csv: per laboratory test and age, the binary model's curve
  and its first-order prediction from the ternary contrasts,
  h' = g_hcc' - q g_death', q = P(death) / [P(event-free) + P(death)] after
  removing the class-weight shift, with q constant (its mean) or local (its
  mean at each value).
- vignettes.csv: two hypothetical patients with the same aMAP score:
  contributions by feature group, class probabilities, recalibrated 12-month
  HCC risk, aMAP and THRI.
- model_size.csv: the released model's number of scores.

    pixi run python scripts/Analysis/Extract_glassbox.py
"""

# %%
import argparse
import os
import pathlib
import re
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import polars as pl
import yaml
from dotenv import find_dotenv

from src.scores.score_computation import calculate_amap_score, calculate_toronto_score

# Laboratory tests: short name -> (text identifying the concept name, factor to
# display units, display window). AST and ALT are stored in µkat/L.
LABS = {
    "AFP": ("fetoprotein", 1, (0, 40)),
    "Platelets": ("Platelets [#/volume]", 1, (0, 500)),
    "MPV": ("Platelet mean volume", 1, (7, 15)),
    "Albumin": ("Albumin", 1, (10, 60)),
    "PT": ("Prothrombin time", 1, (6, 40)),
    "Bilirubin": ("Bilirubin.total", 1, (0, 100)),
    "AST": ("Aspartate aminotransferase", 1 / 0.0167, (0, 150)),
    "ALT": ("Alanine aminotransferase", 1 / 0.0167, (0, 100)),
}
AGE = ("age_at_index_days", 1 / 365.25, (20, 100))
STATS = ("mean", "median", "std", "max", "min")
N_GRID = 400
N_BINS = 40  # density bins per window
MIN_CELL = 10

# Hypothetical patients for the worked example: same age, sex and diagnoses,
# the same aMAP score (68.2, high risk), opposite laboratory profiles. Each
# test's mean, median, min and max take the value; its SD and every test not
# listed are missing, i.e. the training median.
VIGNETTE_BASE = {"age_years": 65, "male": 1, "chronic": {"K74": 1}, "years_dx": 3.0}
VIGNETTES = {
    "Cancer profile": {
        "AFP": 15,
        "Platelets": 90,
        "Albumin": 40,
        "Bilirubin": 20,
        "PT": 13,
    },
    "Liver-failure profile": {
        "AFP": 3,
        "Platelets": 156,
        "Albumin": 28,
        "Bilirubin": 70,
        "PT": 17,
    },
}


def raw(name):
    """A preprocessor output name ("<preprocessor>_<table>__<column>") without
    its prefix: the feature's column in X."""
    return name.split("__", 1)[1]


def is_lab(name):
    """A laboratory summary: "<concept id>_<statistic>"."""
    return re.fullmatch(r"\d+_(" + "|".join(STATS) + ")", raw(name)) is not None


def lab_concepts(names, concept):
    """Short lab name -> concept id, from the model's feature names."""
    ids = {raw(n).split("_")[0] for n in names if is_lab(n)}
    concept_names = dict(
        concept.filter(pl.col("concept_id").cast(pl.String).is_in(list(ids)))
        .select(pl.col("concept_id").cast(pl.String), "concept_name")
        .iter_rows()
    )
    found = {}
    for lab, (text, _, _) in LABS.items():
        hits = [cid for cid, name in concept_names.items() if text in name]
        if lab == "Platelets":  # "Platelets [#/volume]" never matches the MPV
            hits = [c for c in hits if "mean volume" not in concept_names[c]]
        assert len(hits) == 1, f"{lab}: {hits} among {concept_names}"
        found[lab] = hits[0]
    return found, concept_names


def variables(names, labs):
    """The displayed variables: (variable, statistic) -> feature index in the
    preprocessor output (= the EBM term), with its display factor and window,
    and the binary variables: sex and each diagnosis flag."""
    index = {raw(n): i for i, n in enumerate(names)}
    numeric = {("Age", "value"): (index[AGE[0]], AGE[1], AGE[2])}
    for lab, cid in labs.items():
        for stat in STATS:
            numeric[(lab, stat)] = (index[f"{cid}_{stat}"], LABS[lab][1], LABS[lab][2])
    binary = {
        raw(n).removeprefix("chronic_"): i
        for i, n in enumerate(names)
        if raw(n).startswith("chronic_")
    }
    binary["Male"] = index["Male"]
    return numeric, binary


def groups_of(names, labs):
    """Feature group of each EBM term: a lab's five statistics are one group."""
    lab_of = {cid: lab for lab, cid in labs.items()}
    out = []
    for n in names:
        if is_lab(n):
            out.append(lab_of[raw(n).split("_")[0]])
        elif raw(n) == AGE[0]:
            out.append("Age")
        elif raw(n) == "Male":
            out.append("Sex")
        else:
            out.append(raw(n).removeprefix("chronic_"))
    assert len(set(out) & set(LABS)) == len(LABS)
    return np.array(out)


def scaler_of(pipe, name):
    """The scaler of a feature's preprocessor and the feature's index in it."""
    prep, col = name.split("__", 1)
    sub = pipe.named_steps["preprocessor"].named_transformers_[prep]
    steps = getattr(sub, "named_steps", {})
    if "scaler" not in steps:
        return None, None
    scaler = steps["scaler"]
    return scaler, int(np.where(scaler.feature_names_in_ == col)[0][0])


def inverse_transform_column(xt, scaler, j):
    """Undo a fitted scaler for its column j alone: the scaler wants all its
    columns, so the others are filled with zeros and discarded."""
    full = np.zeros((len(xt), len(scaler.feature_names_in_)))
    full[:, j] = xt
    return scaler.inverse_transform(full)[:, j]


def display_values(pipe, name, xt, factor):
    """Model-space values (scaled) back to display units."""
    scaler, j = scaler_of(pipe, name)
    x = xt if scaler is None else inverse_transform_column(xt, scaler, j)
    return np.asarray(x, dtype=float) * factor


def term_curve(pipe, names, i, factor):
    """Bin edges (display units) and bin scores of term i (no missing bin)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        data = pipe.named_steps["classifier"].explain_global().data(key=i)
    scores = np.asarray(data["scores"], dtype=float)
    labels = np.asarray(data["names"], dtype=float)
    if len(labels) == len(scores):  # a nominal feature: one score per value
        return ("nominal", labels), scores
    edges = display_values(pipe, names[i], labels, factor)
    assert len(edges) == len(scores) + 1, (names[i], len(edges), len(scores))
    return edges, scores


def at(edges, scores, x):
    """The step function at x: a value on a cut belongs to the bin above it. A
    nominal feature's score at each of its values."""
    if isinstance(edges, tuple):
        values = edges[1]
        return scores[[int(np.flatnonzero(values == v)[0]) for v in x]]
    i = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(scores) - 1)
    return scores[i]


def contrast(scores, ternary):
    """(hcc, death) contrasts against event-free, or the binary logit."""
    if ternary:
        return {
            "hcc": scores[..., 1] - scores[..., 0],
            "death": scores[..., 2] - scores[..., 0],
        }
    return {"hcc": scores}


def split_outputs(
    pipe, X_train, y_train, names, numeric, binary, groups, grids, ternary
):
    """One CV model: its centred curves on the grids, the binary variables at 0
    and 1, the group importances, and for the ternary model q at each
    training patient with each numeric variable's display value."""
    xt = pipe[:-1].transform(X_train)
    ebm = pipe.named_steps["classifier"]
    assert ebm.n_features_in_ == len(names) == xt.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        terms = ebm.eval_terms(xt)
    assert terms.ndim == (3 if ternary else 2), terms.shape
    parts = contrast(terms, ternary)  # each (n, n_terms)
    centre = {k: v.mean(axis=0) for k, v in parts.items()}

    curves = {}
    for key, (i, factor, _) in numeric.items():
        edges, scores = term_curve(pipe, names, i, factor)
        for k, s in contrast(scores, ternary).items():
            curves[(*key, k)] = at(edges, s, grids[key]) - centre[k][i]
    for var, i in binary.items():
        edges, scores = term_curve(pipe, names, i, 1)
        for k, s in contrast(scores, ternary).items():
            curves[(var, "value", k)] = (
                at(edges, s, np.array([0.0, 1.0])) - centre[k][i]
            )

    importance = {}
    for k, v in parts.items():
        v = v - centre[k]
        for g in np.unique(groups):
            importance[(g, k)] = np.abs(v[:, groups == g].sum(axis=1)).mean()

    extra = {}
    if ternary:
        p = pipe.predict_proba(X_train)
        # Balanced class weights shift log(P_death / P_event-free) by
        # log(w_death / w_event-free) = log(n_event-free / n_death).
        n = np.bincount(np.asarray(y_train, dtype=int), minlength=3)
        log_d = np.log(p[:, 2] / p[:, 0]) - np.log(n[0] / n[2])
        extra["q"] = 1 / (1 + np.exp(-log_d))
        extra["x"] = {
            key: display_values(pipe, names[i], xt[:, i], factor)
            for key, (i, factor, _) in numeric.items()
            if key[1] in ("median", "value")
        }
    return curves, importance, extra


def summarise(per_split):
    """Mean and sd over CV models of each curve or number."""
    keys = per_split[0].keys()
    return {
        k: (
            np.mean([s[k] for s in per_split], axis=0),
            np.std([s[k] for s in per_split], axis=0),
        )
        for k in keys
    }


def binary_relation(tern_curves, bin_curves, extras, grids):
    """h ~ g_hcc - q g_death to first order: the binary curve predicted from the
    ternary contrasts, with q constant or local (its mean among patients near
    each value), each centred over the training patients like the curves."""
    rows = []
    for key, grid in grids.items():
        if key[1] not in ("median", "value"):
            continue
        gh, gd = tern_curves[(*key, "hcc")][0], tern_curves[(*key, "death")][0]
        h = bin_curves[(*key, "hcc")][0]
        q_all, q_local, xs = [], [], []
        for e in extras:
            x, q = e["x"][key], e["q"]
            # mean q in 20 groups of equal size along the variable
            order = np.argsort(x)
            chunks = np.array_split(order, 20)
            xs.append([np.median(x[c]) for c in chunks])
            q_local.append([q[c].mean() for c in chunks])
            q_all.append(q.mean())
        q_bar = float(np.mean(q_all))
        q_grid = np.interp(grid, np.mean(xs, axis=0), np.mean(q_local, axis=0))
        pred_const = gh - q_bar * gd
        steps = np.diff(gh) - 0.5 * (q_grid[1:] + q_grid[:-1]) * np.diff(gd)
        pred_local = np.concatenate([[0.0], np.cumsum(steps)])
        # centre each prediction over the patients (their values pooled over models)
        x_all = np.concatenate([e["x"][key] for e in extras])
        pred_const = pred_const - np.interp(x_all, grid, pred_const).mean()
        pred_local = pred_local - np.interp(x_all, grid, pred_local).mean()
        for j, x in enumerate(grid):
            rows.append(
                {
                    "variable": key[0],
                    "statistic": key[1],
                    "x": x,
                    "binary": h[j],
                    "g_hcc": gh[j],
                    "g_death": gd[j],
                    "q_local": q_grid[j],
                    "q_mean": q_bar,
                    "pred_const": pred_const[j],
                    "pred_local": pred_local[j],
                }
            )
    return pd.DataFrame(rows)


def released_outputs(model_path, X, labs, grids, out):
    """The released model: its log sHR curves s = b1 g_hcc + b2 g_death, its
    size, and the worked example."""
    sys.path.insert(0, str(pathlib.Path("deploy").resolve()))
    import hcc_ebm

    model = hcc_ebm.load(model_path)
    rec = model["recalibration"]
    b1, b2 = rec["coef_log_hcc_vs_free"], rec["coef_log_death_vs_free"]
    names = [f["name"] for f in model["features"]]
    term_of = {tuple(t["features"]): k for k, t in enumerate(model["terms"])}

    def shr(parts):
        return b1 * (parts[..., 1] - parts[..., 0]) + b2 * (
            parts[..., 2] - parts[..., 0]
        )

    cohort = {n: X[n].to_numpy(dtype=float) for n in names if n in X.columns}
    centre = shr(hcc_ebm.contributions(model, cohort)).mean(axis=0)
    rows = []
    for (var, stat), grid in grids.items():
        raw = AGE[0] if var == "Age" else f"{labs[var]}_{stat}"
        factor = AGE[1] if var == "Age" else LABS[var][1]
        k = term_of[(names.index(raw),)]
        feats = {AGE[0]: np.full(len(grid), 65 * 365.25), raw: grid / factor}
        s = shr(hcc_ebm.contributions(model, feats))[:, k] - centre[k]
        rows += [
            {
                "model": "released",
                "variable": var,
                "statistic": stat,
                "contrast": "shr",
                "x": x,
                "mean": v,
                "sd": 0.0,
            }
            for x, v in zip(grid, s, strict=True)
        ]

    size = {
        "terms": len(model["terms"]),
        "features": len(names),
        "bin_scores": int(sum(t["scores"].size for t in model["terms"])),
        "intercepts": len(model["intercept"]),
        "recalibration_coefficients": 3,
        "baseline_cif_values": len(rec["baseline_cif"]),
    }
    pd.Series(size, name="value").rename_axis("item").to_csv(out / "model_size.csv")

    # Worked example
    group = []
    for t in model["terms"]:
        n = names[t["features"][0]]
        cid = n.split("_")[0]
        lab = next((lab for lab, c in labs.items() if c == cid), None)
        group.append(
            lab or ("Age" if n == AGE[0] else "Sex" if n == "Male" else "Diagnoses")
        )
    group = np.array(group)
    feats = {}
    for n in names:
        if n.startswith("chronic_"):
            feats[n] = np.zeros(len(VIGNETTES))
    for code, v in VIGNETTE_BASE["chronic"].items():
        feats[f"chronic_{code}"][:] = v
    feats[AGE[0]] = np.full(len(VIGNETTES), VIGNETTE_BASE["age_years"] * 365.25)
    feats["Male"] = np.full(len(VIGNETTES), float(VIGNETTE_BASE["male"]))
    for lab, cid in labs.items():
        for stat in ("mean", "median", "min", "max"):
            feats[f"{cid}_{stat}"] = np.array(
                [p.get(lab, np.nan) / LABS[lab][1] for p in VIGNETTES.values()]
            )
    parts = hcc_ebm.contributions(model, feats)
    proba = hcc_ebm.predict_proba(model, feats)
    logit = np.asarray(model["intercept"]) + parts.sum(axis=1)
    soft = np.exp(logit - logit.max(axis=1, keepdims=True))
    assert np.allclose(soft / soft.sum(axis=1, keepdims=True), proba, atol=1e-12)
    years = np.full(len(VIGNETTES), VIGNETTE_BASE["years_dx"])
    risk = hcc_ebm.hcc_risk(model, proba, 12, years)
    labs_df = pl.DataFrame(
        {
            "age_years": [float(VIGNETTE_BASE["age_years"])] * len(VIGNETTES),
            "gender_concept_name": ["MALE" if VIGNETTE_BASE["male"] else "FEMALE"]
            * len(VIGNETTES),
            "Bilirubin.total": [float(p["Bilirubin"]) for p in VIGNETTES.values()],
            "Albumin": [float(p["Albumin"]) for p in VIGNETTES.values()],
            "Platelets": [float(p["Platelets"]) for p in VIGNETTES.values()],
            "toronto_etiology": pl.Series([None] * len(VIGNETTES), dtype=pl.String),
            "toronto_etiology_hcv_cured": pl.Series(
                [None] * len(VIGNETTES), dtype=pl.String
            ),
        }
    )
    amap = calculate_amap_score(labs_df)["aMAP_risk_score"].to_numpy()
    thri = calculate_toronto_score(labs_df)["toronto_score"].to_numpy()
    vrows = []
    for v, name in enumerate(VIGNETTES):
        gh = parts[v, :, 1] - parts[v, :, 0]
        gd = parts[v, :, 2] - parts[v, :, 0]
        for g in dict.fromkeys(group):
            vrows.append(
                {
                    "vignette": name,
                    "item": g,
                    "hcc": gh[group == g].sum(),
                    "death": gd[group == g].sum(),
                }
            )
        icpt = np.asarray(model["intercept"])
        vrows += [
            {
                "vignette": name,
                "item": "Intercept",
                "hcc": icpt[1] - icpt[0],
                "death": icpt[2] - icpt[0],
            },
            {
                "vignette": name,
                "item": "Total log-odds",
                "hcc": gh.sum() + icpt[1] - icpt[0],
                "death": gd.sum() + icpt[2] - icpt[0],
            },
            {
                "vignette": name,
                "item": "P(event-free)",
                "hcc": proba[v, 0],
                "death": np.nan,
            },
            {"vignette": name, "item": "P(HCC)", "hcc": proba[v, 1], "death": np.nan},
            {
                "vignette": name,
                "item": "P(death or transplant)",
                "hcc": proba[v, 2],
                "death": np.nan,
            },
            {
                "vignette": name,
                "item": "12-month HCC risk (recalibrated)",
                "hcc": risk[v],
                "death": np.nan,
            },
            {"vignette": name, "item": "aMAP", "hcc": amap[v], "death": np.nan},
            {"vignette": name, "item": "THRI", "hcc": thri[v], "death": np.nan},
        ]
        for lab, value in VIGNETTES[name].items():
            vrows.append(
                {
                    "vignette": name,
                    "item": f"input {lab}",
                    "hcc": value,
                    "death": np.nan,
                }
            )
    pd.DataFrame(vrows).to_csv(out / "vignettes.csv", index=False)
    print(pd.DataFrame(vrows).to_string())
    return pd.DataFrame(rows)


def density(X, raw, factor, window, n_bins=N_BINS):
    x = X[raw].to_numpy(dtype=float) * factor
    counts, edges = np.histogram(x[~np.isnan(x)], bins=np.linspace(*window, n_bins + 1))
    return pd.DataFrame(
        {
            "left": edges[:-1],
            "right": edges[1:],
            "n": np.where(counts < MIN_CELL, 0, counts),
        }
    )


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    params = yaml.safe_load(open("params.yaml"))["train_params"]
    n_models = params["n_repeats"] * params["n_folds"]
    concept = pl.read_parquet(
        "data/raw/CONCEPT.parquet", columns=["concept_id", "concept_name"]
    )
    X = pd.read_parquet("data/train/X.parquet")
    y = pd.read_parquet("data/train/y.parquet").iloc[:, 0].to_numpy()

    results = {}
    ref_names = None
    for model_name, train_dir, ternary in (
        ("ternary", "data/train", True),
        ("binary", "data/train_binary", False),
    ):
        Xm = pd.read_parquet(f"{train_dir}/X.parquet")
        pd.testing.assert_frame_equal(Xm, X)  # same patients, same order
        curves, importances, extras = [], [], []
        for i in range(n_models):
            cv = joblib.load(f"{train_dir}/models/cv_results_{i}.pkl")
            pipe = cv["estimator"]
            if i == 0:
                names = list(pipe.named_steps["preprocessor"].get_feature_names_out())
                if model_name == "ternary":
                    ref_names = names
                    labs, concept_names = lab_concepts(names, concept)
                    print({lab: concept_names[c] for lab, c in labs.items()})
                    numeric, binary = variables(names, labs)
                    groups = groups_of(names, labs)
                    grids = {
                        key: np.linspace(*w, N_GRID)
                        for key, (_, _, w) in numeric.items()
                    }
                else:
                    assert names == ref_names, (
                        "binary and ternary models differ in features"
                    )
            train = cv["indices"]["train"]
            c, imp, extra = split_outputs(
                pipe,
                X.iloc[train],
                y[train],
                names,
                numeric,
                binary,
                groups,
                grids,
                ternary,
            )
            curves.append(c)
            importances.append(imp)
            extras.append(extra)
            print(f"{model_name} model {i + 1}/{n_models}", flush=True)
        results[model_name] = (summarise(curves), summarise(importances), extras)

    rows = []
    for model_name, (curves, _, _) in results.items():
        for (var, stat, k), (mean, sd) in curves.items():
            x = grids.get((var, stat), np.array([0.0, 1.0]))
            rows += [
                {
                    "model": model_name,
                    "variable": var,
                    "statistic": stat,
                    "contrast": k,
                    "x": xi,
                    "mean": m,
                    "sd": s,
                }
                for xi, m, s in zip(x, mean, sd, strict=True)
            ]
    model_path = pathlib.Path("data/final_model/hcc_ebm_model.json.gz")
    released = released_outputs(
        model_path,
        X,
        labs,
        {k: g for k, g in grids.items() if k[1] in ("median", "value")},
        out,
    )
    curves = pd.concat([pd.DataFrame(rows), released], ignore_index=True)
    curves.to_csv(out / "curves.csv", index=False)

    imp = [
        {"model": model_name, "group": g, "contrast": k, "mean": m, "sd": s}
        for model_name, (_, importance, _) in results.items()
        for (g, k), (m, s) in importance.items()
    ]
    pd.DataFrame(imp).to_csv(out / "importance.csv", index=False)

    binary_relation(
        results["ternary"][0], results["binary"][0], results["ternary"][2], grids
    ).to_csv(out / "binary_relation.csv", index=False)

    dens = []
    for (var, stat), (i, factor, window) in numeric.items():
        if stat not in ("median", "value"):
            continue
        d = density(X, raw(names[i]), factor, window)
        dens.append(d.assign(variable=var, statistic=stat))
    pd.concat(dens).to_csv(out / "density.csv", index=False)

    # Nothing patient-level: no identifier column in any output.
    for f in out.glob("*.csv"):
        assert "person_id" not in pd.read_csv(f, nrows=0).columns, f
    print(f"written to {out}")


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=None,
        help="project root (default: the .env folder)",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("data/analysis/paper/glassbox"),
    )
    args = parser.parse_args()
    os.chdir(args.root or os.path.dirname(find_dotenv()))
    main(args.output)
