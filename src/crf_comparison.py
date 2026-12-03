"""
A black-box competing-risks model against the ternary EBM and a literature
score at that score's landmark (src/run_score_comparison.py): comprisk's
CompetingRiskForest, a random survival forest for competing risks.

The EBM classifies the next 12 months, is trained on outcome-anchored
prediction dates and is only applied at the landmark. The forest is trained
as time to event on the landmark cohort itself: follow-up from the landmark to
HCC (1), death or transplant (2) or censoring (0). The model class and the
training design change together, and the forest learns from the population it
is evaluated on, which the EBM does not: the comparison favours the forest.

Cross-fitting uses the folds of the score comparison. In each CV repeat the
forest is fitted on the landmark patients of four folds and predicts the
fifth, as the cross-fitted Fine-Gray recalibration of run_score_comparison
does, so no patient is predicted by a forest that saw them. Its input is the
EBM fold model's own preprocessing of the landmark features (fitted on
development patients outside the fold), so both models see the same values.
A value that preprocessing leaves missing (no chronic-condition record at
all) is set below the column's range in the forest's training rows: a bin of
its own, as in the EBM.

The forest ranks patients by its cumulative incidence of HCC by
marker_horizon months. Two runs of run_score_comparison.evaluate follow:
- forest vs EBM ({score}_crf_vs_ebm_*.csv): the forest in the score's place
  ("score" columns), grouped with the score's group sizes, as the binary EBM
  is; delta_auc is AUC(EBM) - AUC(forest);
- forest vs score ({score}_crf_vs_score_*.csv): the forest in the EBM's place
  ("ebm" columns), its cumulative incidences of HCC and of death by the
  horizon as p_hcc and p_death; delta_auc is AUC(forest) - AUC(score).

A sensitivity analysis (--variant NAME) replaces some of the forest's
settings with those of crf_comparison_params.variants[NAME] and adds the name
to every output (output_NAME.log, {score}_crf_NAME_vs_*.csv), so it never
overwrites the main run. --all runs the main run and then every variant, which
is what the DVC stage crf_comparison does: its output directory holds them all.

It reads the outputs of the train and run_score_comparison stages and writes
to {repo_data_folder}/crf_comparison/: the aggregates at the top level, the
forest's per-patient predictions in {score}/, which sync.sh pull (top-level
files only) never copies.
"""

import argparse
import os
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
from comprisk import CompetingRiskForest
from joblib import load as joblib_load

from src.run_score_comparison import evaluate, matched_groups
from src.train import combine_features
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params

# Floor of the forest's incidences when they stand for the EBM's probabilities:
# a leaf without HCC gives 0, whose log-odds would put an extreme covariate in
# the Fine-Gray recalibration. Only ties among the lowest risks change.
CIF_FLOOR = 1e-4


def preprocess(pipeline, X, train):
    """The CV fold pipeline's preprocessing (every step but the classifier) of
    X, with each value it leaves missing set to one below the column's minimum
    over the `train` rows (0 for a column missing in all of them)."""
    Z = np.asarray(pipeline[:-1].transform(X), dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
        low = np.nanmin(Z[train], axis=0)
    fill = np.where(np.isnan(low), 0.0, low - 1.0)
    return np.where(np.isnan(Z), fill, Z)


def forest_out_of_fold(both, feature_df, train_dir, n_models, horizons, forest, seed):
    """One row per (repeat, patient) of `both` (the score comparison's
    predictions.parquet, restricted to the repeats to run): the cumulative
    incidence of HCC and of death or transplant at each horizon, from the
    forest fitted on the patients of the repeat's other folds."""
    repeats = set(both["repeat"].unique())
    rows = []
    for idx in range(n_models):
        cv = joblib_load(train_dir / f"models/cv_results_{idx}.pkl")
        rep, fold = cv["repeat"], cv["fold"]
        if rep not in repeats:
            continue
        d = both[both["repeat"] == rep]
        train = (d["fold"] != fold).to_numpy()
        if train.all():
            continue
        X = preprocess(cv["estimator"], feature_df.loc[d["person_id"]], train)
        t, e = d["t_months"].to_numpy(), d["event"].to_numpy()
        start = time.time()
        model = CompetingRiskForest(**forest, random_state=seed + idx)
        model.fit(X[train], t[train], e[train])
        cif = model.predict_cif(X[~train], times=np.asarray(horizons, dtype=float))
        print(
            f"  repeat {rep} fold {fold}: {train.sum()} train, {(~train).sum()} "
            f"test, {time.time() - start:.0f} s",
            flush=True,
        )
        rows.append(
            pd.DataFrame(
                {
                    "repeat": rep,
                    "fold": fold,
                    "person_id": d["person_id"].to_numpy()[~train],
                    # cause index 0 is event 1 (HCC), 1 is event 2 (death)
                    **{f"cif_hcc_{h}m": cif[:, 0, j] for j, h in enumerate(horizons)},
                    **{f"cif_death_{h}m": cif[:, 1, j] for j, h in enumerate(horizons)},
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    # Every patient of every repeat, once: the folds of a repeat partition it.
    assert not out.duplicated(["repeat", "person_id"]).any(), "a patient twice"
    assert len(out) == len(both), "a patient without a prediction"
    return out


def forest_as_score(both, crf, column, score, labels):
    """The landmark frame with the forest's marker as column crf, grouped
    (crf_group) in each repeat with exactly the score's group sizes."""
    out = both.merge(
        crf[["repeat", "person_id", column]].rename(columns={column: "crf"}),
        on=["repeat", "person_id"],
        how="inner",
    )
    out["crf_group"] = None
    for _, d in out.groupby("repeat"):
        out.loc[d.index, "crf_group"] = matched_groups(
            d["crf"].to_numpy(), d[f"{score}_group"].to_numpy(), labels
        )
    return out


def forest_as_model(both, crf, horizon):
    """The landmark frame with the forest's cumulative incidences of HCC and of
    death or transplant by `horizon` months in place of the EBM's p_hcc and
    p_death, and the rest as p_free (all floored at CIF_FLOOR)."""
    out = both.drop(columns=["p_free", "p_hcc", "p_death"]).merge(
        crf[["repeat", "person_id", f"cif_hcc_{horizon}m", f"cif_death_{horizon}m"]],
        on=["repeat", "person_id"],
        how="inner",
    )
    out["p_hcc"] = out.pop(f"cif_hcc_{horizon}m").clip(lower=CIF_FLOOR)
    out["p_death"] = out.pop(f"cif_death_{horizon}m").clip(lower=CIF_FLOOR)
    out["p_free"] = (1 - out["p_hcc"] - out["p_death"]).clip(lower=CIF_FLOOR)
    return out


def forest_settings(ccfg, variant=None):
    """The forest's settings, with those of the variant (a sensitivity
    analysis in ccfg["variants"]) replacing them, and the tag ("" or
    "_{variant}") that names the outputs."""
    forest = dict(ccfg["forest"])
    if variant is None:
        return forest, ""
    variants = ccfg.get("variants", {})
    if variant not in variants:
        raise SystemExit(
            f"--variant {variant}: not in crf_comparison_params.variants "
            f"{list(variants)}"
        )
    return {**forest, **variants[variant]}, f"_{variant}"


def runs(ccfg):
    """The runs of --all, in order: the main run (None), then every variant."""
    return [None, *ccfg.get("variants", {})]


def main(params_file, params_segment_file, n_repeats=None, variant=None):
    params = read_params(params_file)
    segmentation = read_params(params_segment_file)["score_segmentation"]
    cfg = params["score_comparison_params"]
    ccfg = params["crf_comparison_params"]
    train_params = params["train_params"]
    forest, tag = forest_settings(ccfg, variant)

    data = pathlib.Path(os.path.abspath(params["general_params"]["repo_data_folder"]))
    output_dir = data / "crf_comparison/"
    os.makedirs(output_dir, exist_ok=True)

    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / f"output{tag}.log")
    sys.stdout = tee
    print("Params used:", flush=True)
    print_params("score", ccfg["score"])
    print_params("marker_horizon", ccfg["marker_horizon"])
    print_params("variant", variant or "none (main run)")
    print_params("forest", forest)

    score = ccfg["score"]
    work_dir = data / "score_comparison" / score
    both = pd.read_parquet(work_dir / "predictions.parquet")
    repeats = sorted(both["repeat"].unique())[:n_repeats]
    both = both[both["repeat"].isin(repeats)].reset_index(drop=True)
    labels = list(segmentation[cfg.get("segmentation_of", {}).get(score, score)])
    feature_df, _ = combine_features(work_dir / "features", train_params)
    print(
        f"\n== {score} landmark: {both['person_id'].nunique()} patients, "
        f"{len(repeats)} repeats, {feature_df.shape[1]} features ==",
        flush=True,
    )

    crf = forest_out_of_fold(
        both,
        feature_df,
        data / "train/",
        train_params["n_repeats"] * train_params["n_folds"],
        cfg["horizons_months"],
        {**forest, "n_jobs": -1},
        params["general_params"]["random_state"],
    )
    os.makedirs(output_dir / score, exist_ok=True)
    crf.to_parquet(output_dir / score / f"predictions{tag}.parquet")

    h = ccfg["marker_horizon"]
    print("\n== Forest (score columns) vs EBM (ebm columns) ==", flush=True)
    evaluate(
        forest_as_score(both, crf, f"cif_hcc_{h}m", score, labels),
        "crf",
        labels,
        cfg,
        None,
        f"{score}_crf{tag}_vs_ebm",
        output_dir,
    )
    print(f"\n== Forest (ebm columns) vs {score} (score columns) ==", flush=True)
    evaluate(
        forest_as_model(both, crf, h),
        score,
        labels,
        cfg,
        None,
        f"{score}_crf{tag}_vs_score",
        output_dir,
    )

    print("Done!", flush=True)
    sys.stdout = original_stdout
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Competing-risks random forest vs the EBM and a score"
    )
    parser.add_argument("--parameters_file", type=str, default="./params.yaml")
    parser.add_argument(
        "--parameters_file_segmentation", type=str, default="./params_segmentation.yaml"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="run only the first N CV repeats (default: all)",
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument(
        "--variant",
        type=str,
        default=None,
        help="a sensitivity analysis from crf_comparison_params.variants "
        "(default: the main run)",
    )
    which.add_argument(
        "--all",
        action="store_true",
        help="the main run, then every variant (the DVC stage)",
    )
    args = parser.parse_args()
    if args.all:
        variants = runs(read_params(args.parameters_file)["crf_comparison_params"])
    else:
        variants = [args.variant]
    for variant in variants:
        main(
            args.parameters_file,
            args.parameters_file_segmentation,
            args.repeats,
            variant,
        )
