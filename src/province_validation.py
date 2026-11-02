"""
Internal-external validation by province (Steyerberg and Harrell, J Clin
Epidemiol 2016): the EBM is refitted once per Andalusian province on the
training patients of the other seven, with the pipeline, parameters and class
weights of src/train_final.py, and scored on the held-out province only. A
patient's province is that of their primary-care health district
(LOCATION.location_source_value).

- Development design (outcome-anchored, train/X.parquet): AUROC and AUPRC for
  HCC and AUROC for death or transplant in each held-out province, against the
  random-split CV models' out-of-fold predictions for the same patients
  (median over repeats). A drop from CV to the held-out province is what a
  new region costs. The CV models were fitted on 64% of the patients (a
  validation split inside each fold), each province's on the other seven
  provinces' patients: the comparison slightly favours the held-out models.
- Score landmarks (src/run_score_comparison.py, whose landmark features this
  reuses): per province, AUC(t) of the held-out-province EBM and of the score
  and the concordance difference to the last horizon with its CI, against the
  same from the CV predictions; the province differences are pooled by a
  DerSimonian-Laird random-effects model, with tau² and I².

Outputs in data/province_validation/, counts under 10 blanked.
"""

import argparse
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models.models import models
from src.run_score_comparison import over_repeats, predict_out_of_fold, subgroup_repeat
from src.train import build_pipeline, combine_features, compute_sample_weights
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput

# The 34 primary-care health districts (distritos sanitarios) of the Andalusian
# Health Service, as LOCATION spells them, by province.
PROVINCE_DISTRICTS = {
    "Almería": ["Almería", "Poniente de Almería", "Levante-Alto Almanzora"],
    "Cádiz": [
        "Bahía de Cádiz-La Janda",
        "Jerez-Costa Noroeste",
        "Sierra de Cádiz",
        "Campo de Gibraltar Oeste",
        "Campo de Gibraltar Este",
    ],
    "Córdoba": ["Córdoba", "Córdoba Sur", "Córdoba Norte", "Guadalquivir"],
    "Granada": [
        "Metropolitano de Granada",
        "Granada",
        "Granada Sur",
        "Granada Nordeste",
    ],
    "Huelva": ["Huelva-Costa", "Condado-Campiña", "Sierra de Huelva-Andévalo Central"],
    "Jaén": ["Jaén", "Jaén Norte", "Jaen Nordeste", "Jaén Sur"],
    "Málaga": [
        "Málaga",
        "Costa del Sol",
        "Axarquía",
        "Valle del Guadalhorce",
        "La Vega",
        "Serranía",
    ],
    "Sevilla": ["Sevilla", "Sevilla Sur", "Aljarafe", "Sevilla Norte", "Sevilla Este"],
}
DISTRICT_PROVINCE = {
    f"DI_{district}": province
    for province, districts in PROVINCE_DISTRICTS.items()
    for district in districts
}
# Count columns blanked under 10 patients.
COUNTS = ["n", "n_hcc", "n_death", "hcc_by_horizon"]


def provinces(data):
    """Province per patient; fails on a district missing from DISTRICT_PROVINCE."""
    location = pl.read_parquet(data / "clean/LOCATION.parquet")
    return (
        pl.read_parquet(data / "clean/PERSON.parquet")
        .select("person_id", "location_id")
        .join(location.select("location_id", "location_source_value"), on="location_id")
        .select(
            "person_id",
            province=pl.col("location_source_value").replace_strict(DISTRICT_PROVINCE),
        )
        .to_pandas()
        .set_index("person_id")["province"]
    )


def random_effects(estimate, se):
    """DerSimonian-Laird pooled estimate with its 95% CI, tau² and I²."""
    w = 1 / se**2
    fixed = (w * estimate).sum() / w.sum()
    q = (w * (estimate - fixed) ** 2).sum()
    df = len(estimate) - 1
    tau2 = max(0.0, (q - df) / (w.sum() - (w**2).sum() / w.sum()))
    w = 1 / (se**2 + tau2)
    pooled = (w * estimate).sum() / w.sum()
    half = 1.96 * np.sqrt(1 / w.sum())
    return {
        "estimate": pooled,
        "ci_low": pooled - half,
        "ci_high": pooled + half,
        "tau2": tau2,
        "i2": max(0.0, (q - df) / q) if q > 0 else 0.0,
        "provinces": len(estimate),
    }


def design_metrics(y, p):
    """Discrimination on the development design; p holds the three class
    probabilities (event-free, HCC, death or transplant)."""
    return {
        "auroc_hcc": roc_auc_score(y == 1, p[:, 1]),
        "auprc_hcc": average_precision_score(y == 1, p[:, 1]),
        "auroc_death": roc_auc_score(y == 2, p[:, 2]),
    }


def blank_small(df):
    """Counts under 10 blanked, for disclosure."""
    for c in [c for c in COUNTS if c in df.columns]:
        df[c] = df[c].where(df[c] >= 10)
    return df


def main(params_file: str = "./params.yaml"):
    params = read_params(params_file)
    gen_params = params["general_params"]
    train_params = params["train_params"]
    cfg = params["score_comparison_params"]
    data = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    out_dir = data / "province_validation/"
    os.makedirs(out_dir, exist_ok=True)

    original_stdout = sys.stdout
    tee = TeeOutput(out_dir / "output.log")
    sys.stdout = tee

    X = pd.read_parquet(data / "train/X.parquet")
    y = pd.read_parquet(data / "train/y.parquet").squeeze("columns")
    _, transformers = combine_features(data / "features/", train_params)
    province = provinces(data)
    train_province = province.loc[X.index].to_numpy()

    # One model per held-out province, as src/train_final.py fits the final one.
    fitted, held_out = {}, []
    for p in sorted(PROVINCE_DISTRICTS):
        test = train_province == p
        clf = build_pipeline(train_params, gen_params, models, {}, transformers)
        fit_params = {}
        if train_params.get("train_with_class_weight", False):
            fit_params["classifier__sample_weight"] = compute_sample_weights(y[~test])
        clf.fit(X[~test], y[~test], **fit_params)
        fitted[p] = clf
        proba = clf.predict_proba(X[test])
        held_out.append(
            pd.DataFrame(
                {"person_id": X.index[test], "province": p, "y": y[test].to_numpy()}
            ).assign(p_free=proba[:, 0], p_hcc=proba[:, 1], p_death=proba[:, 2])
        )
        print(f" {p}: trained on {(~test).sum()}, held out {test.sum()}", flush=True)
    held_out = pd.concat(held_out, ignore_index=True)

    # -- Development design --
    n_models = train_params["n_repeats"] * train_params["n_folds"]
    cv = predict_out_of_fold(X, X, n_models, data / "train/", train_params["n_folds"])
    cv = cv.assign(
        province=province.loc[cv["person_id"]].to_numpy(),
        y=y.loc[cv["person_id"]].to_numpy(),
    )
    classes = ["p_free", "p_hcc", "p_death"]
    rows = []
    for p in [*sorted(PROVINCE_DISTRICTS), "All"]:
        h = held_out if p == "All" else held_out[held_out["province"] == p]
        c = cv if p == "All" else cv[cv["province"] == p]
        by_repeat = pd.DataFrame(
            [
                design_metrics(g["y"].to_numpy(), g[classes].to_numpy())
                for _, g in c.groupby("repeat")
            ]
        )
        rows.append(
            {
                "province": p,
                "n": len(h),
                "n_hcc": int((h["y"] == 1).sum()),
                "n_death": int((h["y"] == 2).sum()),
                **{
                    f"{k}_held_out": v
                    for k, v in design_metrics(
                        h["y"].to_numpy(), h[classes].to_numpy()
                    ).items()
                },
                **{f"{k}_cv": v for k, v in by_repeat.median().items()},
            }
        )
    development = blank_small(pd.DataFrame(rows))
    development.to_csv(out_dir / "province_development.csv", index=False)
    print(development.round(3).to_string(index=False), flush=True)

    # -- Score landmarks --
    horizons = np.asarray(cfg["horizons_months"], dtype=float)
    pooled = []
    for score in cfg["scores_to_compare"]:
        work_dir = data / "score_comparison" / score
        # A score variant shares its parent's landmark and built no features.
        if not (work_dir / "features").exists():
            continue
        features, _ = combine_features(work_dir / "features", train_params)
        both = pd.read_parquet(work_dir / "predictions.parquet")
        both["province"] = province.loc[both["person_id"]].to_numpy()
        lm = both.drop_duplicates("person_id").drop(
            columns=["repeat", "fold", *classes]
        )
        lm["p_hcc"] = np.nan
        for p, clf in fitted.items():
            m = (lm["province"] == p).to_numpy()
            lm.loc[m, "p_hcc"] = clf.predict_proba(
                features.loc[lm.loc[m, "person_id"]]
            )[:, 1]
        held = subgroup_repeat(lm, score, cfg, subgroups=["province"]).assign(
            source="held_out_province"
        )
        cv_rows = over_repeats(
            both,
            lambda d: {"s": subgroup_repeat(d, score, cfg, subgroups=["province"])},
            parallel=True,
        )["s"]
        cv_rows = (
            cv_rows.groupby(["level", "horizon"], as_index=False)
            .median(numeric_only=True)
            .drop(columns="repeat")
            .assign(subgroup="province", source="cv_median")
        )
        table = blank_small(pd.concat([held, cv_rows], ignore_index=True))
        table.to_csv(out_dir / f"province_{score}.csv", index=False)

        # One concordance difference per province (it is repeated over horizons).
        dc = held[held["horizon"] == horizons.max()].dropna(subset=["delta_c"])
        se = (dc["ci_high"] - dc["ci_low"]).to_numpy() / (2 * 1.96)
        pooled.append({"score": score, **random_effects(dc["delta_c"].to_numpy(), se)})
        print(f"\n== {score} ==", flush=True)
        print(
            table[table["horizon"] == 12]
            .pivot_table(
                index="level",
                columns="source",
                values=["auc_ebm", "auc_score", "delta_c"],
            )
            .round(3)
            .to_string(),
            flush=True,
        )
        print(f" Pooled concordance difference: {pooled[-1]}", flush=True)
    pd.DataFrame(pooled).to_csv(out_dir / "province_pooled.csv", index=False)

    print("Done!", flush=True)
    sys.stdout = original_stdout
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--parameters_file", type=str, default="./params.yaml")
    args = parser.parse_args()
    main(args.parameters_file)
