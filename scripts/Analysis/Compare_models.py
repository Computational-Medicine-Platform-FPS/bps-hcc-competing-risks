"""
HCC discrimination of the model variants on the test folds of their
cross-validation: the model comparison table and figure of the paper.

Each variant is a dvc experiment of this pipeline, named
{task}_{horizon}-{history}_{features}-features[-nopairs] and run by

    bash exprun_helper_scripts/exprun_model_variants.sh

Its per-fold test metrics for HCC (data/evaluate/metrics.parquet: HCC against
the rest, for the ternary and the binary model alike) are read through dvc.api.

Each variant shares the reference's patients and folds (same cohort, index
dates and seeds) and changes one thing (COMPARISONS): the task (binary: HCC
against the rest), the pair interactions (the reference has none, so its
shape functions are the whole model; the variant adds interpret's default) or
the feature set (full: the whole record). It is compared with its reference, fold by
fold, by the Nadeau-Bengio corrected paired t-test (Bonferroni over the
comparisons) and the Bayesian correlated t-test of Benavoli et al. (2017):
the probabilities that the variant is better, practically equivalent (within
ROPE) or worse.

Training horizons other than the reference's are not compared: near the
diagnosis the features hold its work-up (detection, not prediction), and the
horizon moves the study start (src/cohort.py), so each would train on another
cohort. The landmark comparison (src/run_score_comparison.py) scores the
reference at 6, 12, 24 and 36 months instead.

Adapted from the preliminary notebook compare_models.ipynb. Writes aggregate
tables and a figure to data/analysis/model_comparison/; on the remote:

    ./sync.sh py scripts/Analysis/Compare_models.py
"""

# %%
import pathlib
import re

import dvc.api
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import t

REFERENCE = "ternary_365-365_main-features-nopairs"
# (variant, its reference): one change each
COMPARISONS = [
    ("binary_365-365_main-features-nopairs", REFERENCE),
    ("ternary_365-365_main-features", REFERENCE),
    ("ternary_365-365_full-features-nopairs", REFERENCE),
]
MODELS = [REFERENCE] + [variant for variant, _ in COMPARISONS]
METRICS = {"auroc": "AUROC", "auprc": "AUPRC"}
ROPE = 0.01
OUTDIR = pathlib.Path("data/analysis/model_comparison")


def parse_name(name):
    task, horizon, history, features, nopairs = re.fullmatch(
        r"(binary|ternary)_([0-9]+)-([0-9]+)_(main|full)-features(-nopairs)?", name
    ).groups()
    return {
        "task": task,
        "horizon": int(horizon),
        "history": int(history),
        "features": features,
        "pairs": nopairs is None,
    }


def corrected_std(differences, test_train_ratio):
    """Nadeau-Bengio: the variance of the k-fold differences inflated by
    n_test / n_train, for the overlap of the training sets."""
    kr = len(differences)
    return float(np.sqrt(np.var(differences, ddof=1) * (1 / kr + test_train_ratio)))


def corrected_ttest(differences, test_train_ratio):
    std = corrected_std(differences, test_train_ratio)
    if std == 0:
        return np.nan, 1.0
    t_stat = float(np.mean(differences) / std)
    # two-sided
    return t_stat, float(2 * t.sf(abs(t_stat), len(differences) - 1))


def bayes_probs(differences, test_train_ratio, rope=ROPE):
    """Posterior P(worse), P(within the ROPE), P(better) of the variant."""
    loc = float(np.mean(differences))
    scale = corrected_std(differences, test_train_ratio)
    if scale == 0:
        return float(loc < -rope), float(abs(loc) <= rope), float(loc > rope)
    post = t(len(differences) - 1, loc=loc, scale=scale)
    return (
        float(post.cdf(-rope)),
        float(post.cdf(rope) - post.cdf(-rope)),
        float(1 - post.cdf(rope)),
    )


def load(name):
    """Per (repeat, fold) test values of each metric for HCC, the patients of
    the training set and the CV settings of the experiment."""
    with dvc.api.open("data/evaluate/metrics.parquet", rev=name, mode="rb") as f:
        m = pd.read_parquet(f)
    test = m[m["split"] == "test"]
    m = test[test["class"] == "HCC"]
    values = m.pivot_table(
        index=["repeat", "fold"], columns="metric", values="value"
    ).sort_index()
    with dvc.api.open("data/train/y.parquet", rev=name, mode="rb") as f:
        patients = pd.read_parquet(f).index
    with dvc.api.open("params.yaml", rev=name) as f:
        train = yaml.safe_load(f)["train_params"]
    # Each fold's model is fitted on the train part of the other folds, less
    # the validation split: n_train / n = (1 - 1/k)(1 - validate_size).
    k = train["n_folds"]
    ratio = (1 / k) / ((1 - 1 / k) * (1 - train["validate_size"]))
    return {
        "values": values,
        "test": test,
        "patients": patients,
        "test_train_ratio": ratio,
    }


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    runs = {name: load(name) for name in MODELS}
    # The reference's ROC and PR curves over the test folds (src/evaluate.py)
    with dvc.api.open("data/evaluate/auc_curves.png", rev=REFERENCE, mode="rb") as f:
        (OUTDIR / "reference_auc_curves.png").write_bytes(f.read())

    summary = pd.DataFrame(
        [
            {
                "model": name,
                **parse_name(name),
                "metric": metric,
                "mean": run["values"][metric].mean(),
                "std": run["values"][metric].std(ddof=1),
                "n_folds": len(run["values"]),
                "n_patients": len(run["patients"]),
            }
            for name, run in runs.items()
            for metric in METRICS
        ]
    )
    summary.to_csv(OUTDIR / "model_comparison_summary.csv", index=False)

    # Every test metric of every class: mean, SD, min and max over the folds
    # (the performance table of each model)
    profile = (
        pd.concat([run["test"].assign(model=name) for name, run in runs.items()])
        .groupby(["model", "class", "metric"], sort=False)["value"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    profile.to_csv(OUTDIR / "model_metrics.csv", index=False)

    rows = []
    reference_of = dict(COMPARISONS)
    for name in MODELS:
        row = {"Model": name, **parse_name(name), "Reference": reference_of.get(name)}
        for metric, label in METRICS.items():
            v = runs[name]["values"][metric]
            row[f"{label}, mean ± SD"] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
            if name not in reference_of:
                continue
            ref = reference_of[name]
            r = runs[ref]["values"][metric]
            # Same patients and folds: pair by (repeat, fold); a variant with
            # fewer repeats meets its reference's first ones.
            a, b = runs[name]["patients"], runs[ref]["patients"]
            assert a.equals(b), (
                f"{name} vs {ref}: {len(a)} and {len(b)} patients, "
                f"{len(a.intersection(b))} shared"
            )
            d = (v - r.loc[v.index]).to_numpy()
            ratio = runs[name]["test_train_ratio"]
            _, p = corrected_ttest(d, ratio)
            worse, rope, better = bayes_probs(d, ratio)
            row[f"Δ{label}"] = f"{d.mean():+.3f}"
            row[f"Δ{label} test"] = (
                f"p adj. {min(1.0, p * len(COMPARISONS)):.2g}; "
                f"P(better/equivalent/worse) {better:.2f}/{rope:.2f}/{worse:.2f}"
            )
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUTDIR / "model_comparison_table.csv", index=False)
    (OUTDIR / "model_comparison_table.md").write_text(table.to_markdown(index=False))
    print(table.T.to_string())

    # Figure: per metric, each model's test-fold mean ± SD, the reference's
    # mean as a line.
    fig, axes = plt.subplots(1, len(METRICS), figsize=(183 / 25.4, 3), sharey=True)
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        s = summary[summary["metric"] == metric].set_index("model").loc[MODELS]
        y = np.arange(len(s))[::-1]
        ax.errorbar(s["mean"], y, xerr=s["std"], fmt="o", color="#c2401c")
        ax.axvline(s.loc[REFERENCE, "mean"], color="#5b5b5b", ls=":", lw=1)
        ax.set_xlabel(f"Test {label} for HCC (mean ± SD over folds)")
        ax.set_yticks(y, s.index)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUTDIR / f"model_comparison.{ext}", dpi=300)


# %%
if __name__ == "__main__":
    main()
